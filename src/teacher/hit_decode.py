"""Teacher hits: hit candidates -> learned per-frame hit scores and hitter scores -> decoded hit sequence per rally.

Features and models (Rally, player_feats, frame_feats): every frame scored by a learned hit / not-hit model against the
hand answer key. Per frame f features: sound / sound+vision / vision-only hit probabilities (max over f+-2 frames),
teacher hit within 3 frames, shuttle seen and turning in TV and side, teacher shuttle height / distance to the net / to
the nearest player's feet, per camera (TV, side, player cam 1, player cam 2) the strongest swing of any player (wrist
speed relative to body height and wrist raised above the shoulder, over f-3..f+1), the distance to each candidate cue's
nearest candidate (sound, sound+vision, teacher hits, shuttle turns; ~99% recall) and the video hit model's
probabilities (HV_DIR). Per (hit, tracked player) features for the hitter: the same swing features for the person each
camera shows at that player's feet (feet projected into the camera), the player's distance to the teacher's shuttle,
same side of the net as the shuttle, that player's TV-ray wrist speed and its 3D wrists' distance to the shuttle rays
(src/teacher/wrists.py). Players are the multi-camera tracks (src/detection/multiview_people.py); the teacher's
shuttle is HP_TEACH.

pick: leave-one-rally-out per-frame hit model on the answer-key rallies (every score is on a rally the model never
saw); hits = peaks of the per-frame probability; prints found / extra / exact / within-1 per threshold.

label (rally decoding): from every peak of the video hit model's per-frame hit probability (HV_DIR, low threshold),
choose the sequence of hits and hitters that best explains the evidence while the hitting side alternates across the
net. Per peak and tracked player a hitter probability (hitter model trained on every answer-key rally). Side of a
player = side of the net his feet are on at the peak; the side of a peak comes from the side camera's shuttle (else
the video model's near/far head). Score of a chosen hit = log-odds of the hit probability against PRIOR + log of its
side's probability; a peak left out scores 0; consecutive chosen hits must be at least MIN_GAP frames apart and on
opposite sides (else SAME_SIDE).

usage: python src/teacher/hit_decode.py label <answer key json> <out json> uid ...
       -> <out json> {uid: [[frame, track, hit prob, hitter prob], ...]}
       python src/teacher/hit_decode.py pick <answer key json> <candidates json>
       -> outputs/cctv/<HP_EVAL> (default hit_dense_eval.npz: X, Y, G, F, prob)
"""
import json, os, sys
import importlib.util
import numpy as np
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
import teacher.bodies as BM  # noqa: E402
from teacher.base_teacher import PCAM_SYNC  # noqa: E402


# ---- Hit and hitter features (per rally) ---------------------------------------------------------------------
NET_Y = 6.7
WIN = (-3, 1)


def bridge_feet(F, max_gap=50):
    """fill short tracking dropouts of each player's feet (same person before and after) by linear interpolation"""
    F = F.copy()
    for p in range(F.shape[1]):
        ok = np.flatnonzero(np.isfinite(F[:, p, 0]))
        for a, b in zip(ok[:-1], ok[1:]):
            if 1 < b - a <= max_gap:
                t = (np.arange(a + 1, b) - a) / (b - a)
                F[a + 1:b, p] = (1 - t)[:, None] * F[a, p] + t[:, None] * F[b, p]
    return F


def load_kp(p):
    if not os.path.exists(p):
        return None
    z = np.load(p); c = np.r_[0, np.cumsum(z["counts"])]
    return [z["kp"][c[i]:c[i + 1]] for i in range(len(z["counts"]))]


def models():
    out = {}
    for mode in ("audio", "av", "vision"):
        os.environ["AH_MODE"] = mode
        spec = importlib.util.spec_from_file_location("ah_" + mode, os.path.join(ROOT, "src", "teacher", "hit_audio.py"))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        import torch
        net = m.Net().to(m.DEV); net.load_state_dict(torch.load(os.path.join(m.OUT, "model.pt"))); net.eval()
        out[mode] = (m, net)
    return out


def person_feats(P0, P1):
    """per person in P0 (n,17,3): (wrist speed / height, wrist raise / height, ankle point, height) using P1 for speed"""
    res = []
    for p in P0:
        g = p[:, 2] > 0.3
        if g.sum() < 6:
            continue
        hgt = np.ptp(p[g, 1]) + 1
        hip = p[[11, 12], :2].mean(0); ank = p[[15, 16], :2].mean(0) if (p[[15, 16], 2] > 0.3).any() else p[g, :2][np.argmax(p[g, 1])]
        sp = 0.0
        if P1 is not None and len(P1):
            d = [np.linalg.norm(q[[11, 12], :2].mean(0) - hip) for q in P1]
            j = int(np.argmin(d))
            if d[j] < 0.3 * hgt:
                q = P1[j]
                for w in (9, 10):
                    if p[w, 2] > 0.3 and q[w, 2] > 0.3:
                        sp = max(sp, np.linalg.norm(q[w, :2] - p[w, :2]) / hgt)
        rz = max([(p[s, 1] - p[w, 1]) / hgt for s, w in ((5, 9), (6, 10)) if p[s, 2] > 0.3 and p[w, 2] > 0.3] or [0.0])
        res.append((sp, rz, ank, hgt))
    return res


def mv_tracks(uid, T):
    """multi-camera tracks as (foot (T,4,2), TV keypoint rays (T,4,17,3), their confidences (T,4,17)) in slot layout"""
    import detection.multiview_people as MP
    from detection.court import Camera
    m = np.load(f"{ROOT}/outputs/cctv/mv_track/{uid}.npz"); K = int(m["K"]); n = min(T, len(m["foot"]))
    foot = np.full((T, 4, 2), np.nan); foot[:n, :K] = m["foot"][:n]
    kd = np.zeros((T, 4, 17, 3)); kc = np.zeros((T, 4, 17))
    cam = BM.static_cam(Camera.from_dict(json.load(open(f"{ROOT}/outputs/cctv/calib_bc/{uid}.json"))["cam"]))
    K_tv = BM.load_kp(f"{ROOT}/outputs/cctv/pose1280/{uid}.npz")
    for t in range(n):
        for k in range(K):
            i = int(m["tv_idx"][t, k])
            if i >= 0 and t < len(K_tv) and i < len(K_tv[t]):
                kp = K_tv[t][i]; kd[t, k] = MP.rays(cam, kp[:, :2]); kc[t, k] = kp[:, 2]
    return bridge_feet(foot), kd, kc


class Rally:
    def __init__(s, uid, M):
        s.uid = uid
        s.cams = {c[0]: c for c in BM.cameras(uid)}
        tri = json.load(open(os.path.join(ROOT, "outputs", "cctv", "tri", uid + ".json")))
        s.k_of = {"tv": lambda t: t, "side": lambda t, sh=tri["shift"]: t + sh,
                  "p1": lambda t: int(round(t + PCAM_SYNC["p1"])), "p2": lambda t: int(round(t + PCAM_SYNC["p2"]))}
        s.K = {"tv": load_kp(f"{ROOT}/outputs/cctv/pose1280/{uid}.npz"), "side": load_kp(f"{ROOT}/outputs/cctv_side/pose1280/{uid}.npz"),
               "p1": load_kp(f"{ROOT}/outputs/cctv_p1/pose/{uid}.npz"), "p2": load_kp(f"{ROOT}/outputs/cctv_p2/pose/{uid}.npz")}
        ob = np.load(f"{ROOT}/outputs/rally_obs/cctv/{uid}.npz")  # its length; players: multi-camera tracks
        s.foot, s.kd, s.kc = mv_tracks(uid, ob["kp_dir"].shape[0])
        import teacher.wrists as mv_wrist
        s.wr = mv_wrist.Wrists(uid); s.wr_cache = {}
        o = json.load(open(os.path.join(ROOT, "outputs", "cctv", os.environ.get("HP_TEACH", "teach"), uid + ".json")))
        s.tfr = np.array(o["frames"], float); s.tP = np.array(o["P"], float); s.thits = np.array(o["hits"], float)
        s.prob = {}
        for mode, (m, net) in M.items():
            os.environ["AH_MODE"] = mode
            s.prob[mode] = m.prob(net, m.feats(uid))
            if mode == "av":
                s.vis = m.vis(uid, s.prob[mode].shape[0])
        s.pf = {}
        vp = os.path.join(ROOT, "outputs", "cctv", os.environ.get("HV_DIR", "hitvid_local"), "key_probs", uid + ".npz")
        s.vid = np.load(vp) if os.path.exists(vp) else None     # video hit model: per-frame hit and far-side probability

    def cam_dict(s, v, k):
        if v not in s.cams:
            return None
        return s.cams[v][1](k)

    def persons(s, v, k):
        key = (v, k)
        if key not in s.pf:
            K = s.K[v]
            s.pf[key] = person_feats(K[k], K[k + 1] if k + 1 < len(K) else None) if K is not None and 0 <= k < len(K) else []
        return s.pf[key]

    def P(s, f):
        if not len(s.tfr):
            return None
        return np.array([np.interp(f, s.tfr, s.tP[:, a]) for a in range(3)])

    def cand_feats(s, f, prevgap, nextgap, src):
        x = []
        for mode in ("audio", "av", "vision"):
            p = s.prob[mode]; a, b = max(0, (f - 2) * 8), min(len(p), (f + 3) * 8)
            x.append(float(p[a:b].max()) if b > a else 0.0)
        v = s.vis; a, b = max(0, (f - 2) * 8), min(v.shape[1], (f + 3) * 8)
        w = v[:, a:b] if b > a else np.zeros((v.shape[0], 1))
        x += [w[0].max(), w[3].max(), w[4].max(), w[7].max(), w[8].max(), w[10].min()]
        x += [float(np.min(np.abs(s.thits - f))) if len(s.thits) else 99.0]
        x += [min(prevgap, 60), min(nextgap, 60)] + [float(c in src) for c in "SFTU"]
        P = s.P(f)
        if P is None:
            x += [0, 0, 9]
        else:
            ft = s.foot[min(f, len(s.foot) - 1)]
            d = np.linalg.norm(ft - P[:2], axis=1); d = d[np.isfinite(d)]
            x += [P[2], abs(P[1] - NET_Y), float(d.min()) if len(d) else 9.0]
        for v in ("tv", "side", "p1", "p2"):
            sp = rz = 0.0
            for t in range(f + WIN[0], f + WIN[1] + 1):
                for q in s.persons(v, s.k_of[v](t)):
                    sp, rz = max(sp, q[0]), max(rz, q[1])
            x += [sp, rz]
        return x

    def player_feats(s, f, p):
        """features of tracked player p as the hitter of a hit at TV frame f"""
        x = []
        ft = s.foot[min(f, len(s.foot) - 1), p]
        ok = np.isfinite(ft).all()
        for v in ("tv", "side", "p1", "p2"):
            sp = rz = 0.0; seen = 0.0
            if ok:
                for t in range(f + WIN[0], f + WIN[1] + 1):
                    k = s.k_of[v](t); cam = s.cam_dict(v, k)
                    if cam is None:
                        continue
                    uv, dep = BM.project(cam, np.r_[ft, 0.0][None])
                    if dep[0] <= 0.3:
                        continue
                    best = None
                    for q in s.persons(v, k):
                        dd = np.linalg.norm(q[2] - uv[0]) / q[3]
                        if dd < 0.5 and (best is None or dd < best[0]):
                            best = (dd, q)
                    if best is not None:
                        seen = 1.0; sp, rz = max(sp, best[1][0]), max(rz, best[1][1])
            x += [sp, rz, seen]
        P = s.P(f)
        if P is None or not ok:
            x += [9.0, 0.5]
        else:
            x += [float(np.linalg.norm(ft - P[:2])), float((ft[1] < NET_Y) == (P[1] < NET_Y))]
        # TV-ray wrist speed of this player (degrees per frame)
        sp = 0.0
        for t in range(max(1, f - 3), min(len(s.kd) - 1, f + 2)):
            for w in (9, 10):
                if s.kc[t, p, w] > 0.3 and s.kc[t - 1, p, w] > 0.3:
                    sp = max(sp, float(np.degrees(np.arccos(np.clip(s.kd[t, p, w] @ s.kd[t - 1, p, w], -1, 1)))))
        x += [sp, float(ok)]
        # 3D wrists vs the shuttle's camera rays (src/teacher/wrists.py)
        if f not in s.wr_cache:
            s.wr_cache[f] = s.wr.reach_all(f)
        r = s.wr_cache[f]
        r = r[p] if p < len(r) else np.full(2, np.inf)
        mn = s.wr_cache[f].min(0)
        x += [min(r[0], 9.0), min(r[1], 9.0), min(r[0] - mn[0], 9.0) if np.isfinite(r[0]) else 9.0,
              min(r[1] - mn[1], 9.0) if np.isfinite(r[1]) else 9.0]
        return x


def frame_feats(r, f, peaks, n):
    """per-frame features: the candidate features without merging, distances to each cue's nearest peak, place in rally"""
    base = r.cand_feats(f, 0, 0, "")
    base = base[:10] + base[16:]                       # drop gaps and source flags (rebuilt below)
    for s in ("sound", "fused", "teacher", "turn"):
        pk = peaks.get(s, [])
        base.append(min([abs(f - q) for q in pk] or [30]))
    t0, t1 = (r.tfr[0], r.tfr[-1]) if len(r.tfr) else (0, n)
    base += [f - t0, t1 - f, f / max(n, 1)]
    if r.vid is not None:
        h = r.vid["hit"]; a, b = max(0, f - 1), min(len(h), f + 2)
        base += [float(h[f]) if f < len(h) else 0.0, float(h[a:b].max()) if b > a else 0.0,
                 float(r.vid["far"][min(f, len(h) - 1)])]
    return base


def dense(key_path, cand_path):
    """every frame scored (leave-one-rally-out), hits = peaks of the per-frame probability"""
    GT = json.load(open(key_path)); C = json.load(open(cand_path))
    M = models(); X, Y, G, F = [], [], [], []
    for gi, (uid, hits) in enumerate(GT.items()):
        r = Rally(uid, M)
        peaks = {}
        for c in C[uid]["cands"]:
            for s in c["src"]:
                peaks.setdefault(s, []).append(c["f"])
        n = len(r.foot); gf = np.array([h[0] for h in hits])
        for f in range(n):
            X.append(frame_feats(r, f, peaks, n)); Y.append(int(len(gf) > 0 and np.abs(gf - f).min() <= 1)); G.append(gi); F.append(f)
        print(uid, n, "frames", flush=True)
    X, Y, G, F = np.array(X, float), np.array(Y), np.array(G), np.array(F)
    prob = np.zeros(len(Y))
    for g in np.unique(G):
        tr = G != g
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=20, l2_regularization=1.0,
                                             class_weight={0: 1, 1: 3}).fit(X[tr], Y[tr])
        prob[G == g] = clf.predict_proba(X[G == g])[:, 1]
    np.savez(os.path.join(ROOT, "outputs", "cctv", os.environ.get("HP_EVAL", "hit_dense_eval.npz")), X=X, Y=Y, G=G, F=F, prob=prob)
    uids = list(GT)
    print("threshold  found          extra  exact  within-1")
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6):
        tp = fp = fn = ex = w1 = 0
        for gi, uid in enumerate(uids):
            p = prob[G == gi]; p = np.convolve(p, [0.25, 0.5, 0.25], "same")
            pred = list(find_peaks(p, height=thr, distance=5)[0]); gf = [h[0] for h in GT[uid]]
            mm = match(pred, gf); tp += len(mm); fp += len(pred) - len(mm); fn += len(gf) - len(mm)
            ex += sum(pred[i] == gf[j] for i, j in mm); w1 += sum(abs(pred[i] - gf[j]) <= 1 for i, j in mm)
        n = tp + fn
        print(f"  {thr:.1f}     {tp}/{n} ({tp / n:.1%})  {fp:4d}   {ex / max(tp, 1):.0%}   {w1 / max(tp, 1):.0%}")


def match(pred, gt, tol=3):
    """one-to-one greedy matching by time: list of (pred index, gt index)"""
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol)
    ui, uj, out = set(), set(), []
    for d, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j); out.append((i, j))
    return out


# ---- Rally decoding: hits and hitters with the alternating-side rule ------------------------------------------
MIN_GAP = 5
PRIOR = 0.5
SAME_SIDE = -2.0   # log-penalty for two hits in a row on one side (soft rule)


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
    import teacher.triangulation as CT
    sd, sh = CT.side_camera(u); cam = BM.static_cam(sd)
    rr = json.load(open(os.path.join(ROOT, "outputs", "cctv_side", "refined", u + ".json")))
    tr = {int(f) - sh: np.array(p, float) for f, p in zip(rr["frames"], rr["px"]) if p is not None}
    netx = BM.project(cam, np.array([[3.05, NET_Y, z] for z in (0.5, 1.0, 1.5, 2.0)]))[0][:, 0].mean()
    nearx = BM.project(cam, np.array([[3.05, 2.0, 1.0]]))[0][0, 0]
    return tr, netx, nearx


def label_all(key_path, uids, out_path):
    """Teacher hits for any rallies: peaks of the video model's per-frame hit probability (HV_DIR), hitters from a
    hitter model trained on every answer-key rally, decoded with the side rule (HD_PRIOR, HD_SAME). Writes
    {uid: [[frame, track, hit prob, hitter prob], ...]} (tracks as in src/detection/multiview_people.py with HP_TRACK=mv)."""
    GT = json.load(open(key_path)); M = models()
    PX, PY = [], []
    for u in GT:
        r = Rally(u, M)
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
            r = Rally(u, M)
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


if __name__ == "__main__":
    cmd, args = sys.argv[1:2], sys.argv[2:]
    if cmd == ["label"] and len(args) >= 2:
        label_all(args[0], args[2:], args[1])
    elif cmd == ["pick"] and len(args) >= 2:
        dense(args[0], args[1])
    else:
        sys.exit(__doc__)
