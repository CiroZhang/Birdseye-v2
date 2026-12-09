"""Rally decoding: from every peak of the video hit model's per-frame hit probability (HV_DIR, low threshold), choose
the sequence of hits and hitters that best explains the evidence while the hitting side alternates across the net.

Per peak and tracked player a hitter probability (src/teacher/hit_pick.py player features; model trained on every
answer-key rally). Side of a player = side of the net his feet are on at the peak; the side of a peak comes from the
side camera's shuttle (else the video model's near/far head). Score of a chosen hit = log-odds of the hit probability
against PRIOR + log of its side's probability; a peak left out scores 0; consecutive chosen hits must be at least
MIN_GAP frames apart and on opposite sides (else SAME_SIDE).
usage: python src/teacher/hit_decode.py --label <answer key json> <out json> uid ..."""
import json, os, sys

import numpy as np
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
import hit_pick as HP  # noqa: E402

MIN_GAP = 5
PRIOR = 0.5
SAME_SIDE = -2.0   # log-penalty for two hits in a row on one side (soft rule)
NET_Y = HP.NET_Y


def decode(peaks, ph, players, pside):
    """peaks: frames; ph: hit probs; players: per peak list of (player, side, prob); pside: per peak P(near).
    -> list of (frame, player)"""
    n = len(peaks)
    opts = []                       # per peak: best (score, player) for each side
    for i in range(n):
        lo = np.log(ph[i] / (1 - ph[i])) - np.log(PRIOR / (1 - PRIOR))   # include a peak when it beats PRIOR
        best = {}
        sp = {"near": pside[i], "far": 1 - pside[i]}
        top = max(sp.values())
        for p, side, q in players[i]:
            # inclusion is decided by the hit evidence; the side costs only when it is not the likelier side
            sc = lo + np.log(max(sp[side], 1e-3) / max(top, 1e-3))
            if side not in best or q > best[side][2]:
                best[side] = (sc, p, q)
        best = {k: (v[0], v[1]) for k, v in best.items()}
        opts.append(best)
    # DP over (peak, side): best total ending with a hit at this peak on this side
    D = {}; back = {}
    for i in range(n):
        for side, (sc, p) in opts[i].items():
            best, arg = sc, None
            for j in range(i):
                if peaks[i] - peaks[j] < MIN_GAP:
                    continue
                for s2 in opts[j]:
                    v = D.get((j, s2), -1e9) + sc + (SAME_SIDE if s2 == side else 0.0)
                    if v > best:
                        best, arg = v, (j, s2)
            D[(i, side)] = best; back[(i, side)] = arg
    if not D:
        return []
    end = max(D, key=D.get)
    if D[end] <= 0:
        return []
    out = []
    while end is not None:
        i, side = end; out.append((peaks[i], opts[i][side][1])); end = back[end]
    return out[::-1]


def side_info(u):
    """the side camera's shuttle track (TV frames) and where the net and the near side are in its image"""
    import body_mv as BM, cctv_tri as CT
    sd, sh = CT.side_camera(u); cam = BM.static_cam(sd)
    rr = json.load(open(os.path.join(ROOT, "outputs", "cctv_side", "refined", u + ".json")))
    tr = {int(f) - sh: np.array(p, float) for f, p in zip(rr["frames"], rr["px"]) if p is not None}
    netx = BM.project(cam, np.array([[3.05, NET_Y, z] for z in (0.5, 1.0, 1.5, 2.0)]))[0][:, 0].mean()
    nearx = BM.project(cam, np.array([[3.05, 2.0, 1.0]]))[0][0, 0]
    return tr, netx, nearx


def label_all(key_path, uids, out_path):
    """Teacher hits for any rallies: peaks of the video model's per-frame hit probability (HV_DIR), hitters from a
    hitter model trained on every answer-key rally, decoded with the side rule (HD_PRIOR, HD_SAME). Writes
    {uid: [[frame, track, hit prob, hitter prob], ...]} (tracks as in src/detection/mv_track.py with HP_TRACK=mv)."""
    GT = json.load(open(key_path)); M = HP.models()
    PX, PY = [], []
    for u in GT:
        r = HP.Rally(u, M)
        for f, who in GT[u]:
            pt = int(who.split()[-1]) - 1
            for p in range(4):
                if np.isfinite(r.foot[min(f, len(r.foot) - 1), p]).all():
                    PX.append(r.player_feats(f, p)); PY.append(int(p == pt))
    pc = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0).fit(np.array(PX, float), np.array(PY))
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for n_, u in enumerate(uids):
        if u in out:
            continue
        try:
            r = HP.Rally(u, M)
            p = np.convolve(r.vid["hit"], [0.25, 0.5, 0.25], "same")
            pk = [int(i) - 1 for i in find_peaks(np.r_[0.0, p, 0.0], height=0.05, distance=3)[0]]; ph = np.clip(p[pk], 1e-3, 1 - 1e-3)
            players = []
            for f in pk:
                rows, ids = [], []
                for q in range(4):
                    ft = r.foot[min(f, len(r.foot) - 1), q]
                    if np.isfinite(ft).all():
                        rows.append(r.player_feats(f, q)); ids.append((q, "near" if ft[1] < NET_Y else "far"))
                pq = pc.predict_proba(np.array(rows, float))[:, 1] if rows else []
                pq = pq / max(pq.sum(), 1e-9) if len(rows) else pq
                players.append([(q, sd, float(w)) for (q, sd), w in zip(ids, pq)])
            tr, netx, nearx = side_info(u); ps = []
            for f in pk:
                ks = [k for k in range(f - 3, f + 4) if k in tr]
                if not ks:
                    ps.append(float(np.clip(1 - r.vid["far"][min(f, len(r.vid["far"]) - 1)], 0.05, 0.95)))
                else:
                    x = tr[min(ks, key=lambda k: abs(k - f))][0]; ps.append(0.95 if (x < netx) == (nearx < netx) else 0.05)
            dec = decode(pk, ph, players, ps)
            hp = dict(zip(pk, ph)); pp = {f: {q: w for q, _, w in pl} for f, pl in zip(pk, players)}
            out[u] = [[int(f), int(q), round(float(hp[f]), 3), round(float(pp[f].get(q, 0.0)), 3)] for f, q in dec]
        except Exception as e:
            print(u, "FAILED", repr(e), flush=True)
        if n_ % 25 == 0:
            json.dump(out, open(out_path, "w")); print(n_, len(uids), u, len(out.get(u, [])), "hits", flush=True)
    json.dump(out, open(out_path, "w"))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--label":
    label_all(sys.argv[2], sys.argv[4:], sys.argv[3])
