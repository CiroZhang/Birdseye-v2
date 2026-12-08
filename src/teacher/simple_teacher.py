"""Simple teacher, step 1: players from the two fixed cameras.

Rules (one per case, nothing learned):
  - seen by broadcast AND side: triangulate each body keypoint from the two cameras' rays (the closest point between
    the rays, kept when they pass within MAX_GAP);
  - seen by the broadcast only: the feet are on the floor (the broadcast ankle ray cut at ankle height);
  - the body's shape (24 SMPL joints) is VIMO's pose from the broadcast view, turned about the vertical and moved so
    it sits on the triangulated keypoints (or, feet-only, so its ankles stand on that floor point).
Both cameras are the BirdsCourt-calibrated ones (broadcast per clip, side once per session); player identities are
the broadcast tracks (rally_obs slots); a side person is matched to a slot by where their feet are on the court.

Output outputs/cctv/<ST_DIR or simple_teacher>/<uid>.npz:
  J24 (T,P,24,3) court-frame joints (NaN: player not present), mode (T,P) 2 = triangulated, 1 = feet only, 0 = none,
  tri12 (T,P,12,3) the triangulated COCO body keypoints themselves (NaN where not triangulated), gap (T,P,12) ray gaps.
usage: python src/teacher/simple_teacher.py players uid ...   |   python src/teacher/simple_teacher.py compare uid ...
"""
import json, os, sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
pass  # paths set with ROOT
from birdseye_v2.players import load_pose, foot_point, ANKLE_H  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "cctv", os.environ.get("ST_DIR", "simple_teacher"))
OBS = os.path.join(ROOT, "outputs", "rally_obs", "cctv")
MAX_GAP = float(os.environ.get("ST_GAP", "0.15"))      # m: two rays must pass this close to be the same point
MATCH = float(os.environ.get("ST_MATCH", "0.8"))       # m: side person <-> broadcast slot, feet on the court
MIN_KP = 0.3                                           # keypoint score
COCO12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]   # shoulders, elbows, wrists, hips, knees, ankles
SMPL12 = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]    # the same body points in SMPL-24
SLOTS = ("bottom0", "bottom1", "top0", "top1")


def closest_points(c1, d1, c2, d2):
    """Midpoint and gap of the closest approach of two rays (unit directions)."""
    w = c1 - c2
    b, d, e = d1 @ d2, d1 @ w, d2 @ w
    den = 1.0 - b * b
    if den < 1e-6:
        return None, np.inf
    s, t = (b * e - d) / den, (e - b * d) / den
    if s <= 0 or t <= 0:  # behind a camera
        return None, np.inf
    p, q = c1 + s * d1, c2 + t * d2
    return 0.5 * (p + q), float(np.linalg.norm(p - q))


def vimo_rel(uid, T):
    """VIMO's 24 joints relative to the pelvis, per VIMO person and frame, with that person's pelvis on the court."""
    v = np.load(os.path.join(ROOT, "outputs", "cctv", "vimo_mv", uid + ".npz"))
    fr = v["frames"]
    out = []
    for s in SLOTS:
        if s not in v.files:
            continue
        J = np.full((T, 24, 3), np.nan)
        ok = (fr >= 0) & (fr < T)
        J[fr[ok]] = v[s][ok]
        out.append(J)
    return out


def place(rel, target, w):
    """VIMO joints relative to its pelvis (24,3) -> court frame: turn about z and shift so the joints listed in
    target (k,3; NaN = unknown) land on it, weights w (k,). Translation only when fewer than 3 joints."""
    idx = [i for i in range(len(target)) if np.isfinite(target[i]).all()]
    src = rel[[SMPL12[i] for i in idx]]
    tgt = target[idx]
    ww = w[idx] / w[idx].sum()
    ms, mt = (src * ww[:, None]).sum(0), (tgt * ww[:, None]).sum(0)
    R = np.eye(3)
    if len(idx) >= 3:
        a, b = (src - ms)[:, :2], (tgt - mt)[:, :2]
        ang = np.arctan2((ww * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum(), (ww * (a * b).sum(1)).sum())
        c, s_ = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    return (rel - ms) @ R.T + mt


def players(uid):
    import cctv_tri as CT
    from birdseye_v2.court import Camera
    o = np.load(os.path.join(OBS, uid + ".npz"))
    C, kd, kc, foot = o["C"], o["kp_dir"], o["kp_conf"], o["foot"]
    T, P = kc.shape[:2]
    tv = Camera.from_dict(json.load(open(os.path.join(ROOT, "outputs", "cctv", "calib_bc", uid + ".json")))["cam"])
    side, shift = CT.side_camera(uid)
    S = load_pose(os.path.join(ROOT, "outputs", "cctv_side", "pose_side", uid + ".npz"))
    rels = vimo_rel(uid, T)

    J24 = np.full((T, P, 24, 3), np.nan)
    tri12 = np.full((T, P, 12, 3), np.nan)
    gap = np.full((T, P, 12), np.nan)
    mode = np.zeros((T, P), np.int8)
    for t in range(T):
        here = [q for q in range(P) if np.isfinite(foot[t, q]).all() and kc[t, q].max() > 0]
        if not here or not np.isfinite(C[t]).all():
            continue
        # side people at this instant, by where their feet are on the court
        fs = t + shift
        sp = S[fs] if 0 <= fs < len(S) else np.zeros((0, 17, 3))
        sg = [foot_point(side, k) for k in sp]
        pairs = {}
        if len(sp):
            D = np.full((len(here), len(sp)), 1e3)
            for i, q in enumerate(here):
                for j, g in enumerate(sg):
                    if g is not None:
                        D[i, j] = np.linalg.norm(foot[t, q] - g)
            for i, j in zip(*linear_sum_assignment(D)):
                if D[i, j] < MATCH:
                    pairs[here[i]] = j
        for q in here:
            w = np.ones(12)
            if q in pairs:  # two cameras: triangulate every keypoint both saw
                kp_s = sp[pairs[q]]
                ok = [i for i, k in enumerate(COCO12) if kc[t, q, k] > MIN_KP and kp_s[k, 2] > MIN_KP]
                if ok:
                    cs, ds = side.rays(kp_s[[COCO12[i] for i in ok], :2])
                    for i, d2 in zip(ok, ds):
                        X, g = closest_points(C[t], kd[t, q, COCO12[i]], cs, d2)
                        if X is not None and g < MAX_GAP:
                            tri12[t, q, i], gap[t, q, i] = X, g
                if np.isfinite(tri12[t, q, 6:8]).all(1).all():  # both hips: the body is placed by the cameras
                    mode[t, q] = 2
            # VIMO person for this slot: the one whose pelvis is nearest this player's feet
            best, bd = None, 1.0
            for R_ in rels:
                if np.isfinite(R_[t]).all():
                    dd = np.linalg.norm(R_[t, 0, :2] - foot[t, q])
                    if dd < bd:
                        best, bd = R_[t], dd
            if best is None:
                continue
            rel = best - best[0]
            if mode[t, q] == 2:
                J24[t, q] = place(rel, tri12[t, q], w)
            else:  # feet only: VIMO's ankles stand on the broadcast floor point
                ank = 0.5 * (rel[7] + rel[8])
                tgt = np.full((12, 3), np.nan)
                J = rel - ank + np.r_[foot[t, q], ANKLE_H]
                J24[t, q] = J
                mode[t, q] = 1
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, uid + ".npz"), J24=J24.astype(np.float32), mode=mode,
                        tri12=tri12.astype(np.float32), gap=gap.astype(np.float32))
    m = mode[mode > 0]
    print(f"{uid}: player-frames {len(m)}, triangulated {100 * (m == 2).mean():.0f}%, feet only {100 * (m == 1).mean():.0f}%, "
          f"median ray gap {np.nanmedian(gap) * 100:.1f} cm", flush=True)


def compare(uid):
    """Pelvis of the simple teacher vs the deployed teacher's bodies (body_mvt2), same frames, nearest player."""
    a = np.load(os.path.join(OUT, uid + ".npz"))
    b = np.load(os.path.join(ROOT, "outputs", "cctv", "body_mvt2", uid + ".npz"))
    J, mode = a["J24"], a["mode"]
    res = {1: [], 2: []}
    for i, fr in enumerate(b["frames"]):
        if not 0 <= fr < len(J):
            continue
        for s in SLOTS:
            if s not in b.files or not np.isfinite(b[s][i]).all():
                continue
            pb = b[s][i, 0]
            d = np.linalg.norm(J[fr, :, 0] - pb, axis=1)
            if np.isfinite(d).any():
                q = int(np.nanargmin(d))
                if d[q] < 1.5:
                    res[int(mode[fr, q])].append(d[q])
    for m, name in ((2, "triangulated"), (1, "feet only")):
        r = np.array(res[m])
        if len(r):
            print(f"  {uid} {name:12s}: {len(r)} player-frames, pelvis vs deployed teacher median {np.median(r) * 100:.0f} cm, "
                  f"p90 {np.percentile(r, 90) * 100:.0f} cm")


def ray_dist(X, c, d):
    v = X - c
    return np.linalg.norm(v - (v * d).sum(-1, keepdims=True) * d, axis=-1)


def shuttle(uid):
    """Steps 2 + 3. Hits = peaks of the video hit model (trained without hand labels). The hitter is on the side the
    model says, the player there whose hand is nearest the shuttle's broadcast ray; the shuttle at the hit is on that
    ray where it passes the hand. Each shot is then one gravity + drag flight from one contact to the next, pulled
    onto the two-camera triangulated points and the broadcast rays in between."""
    from scipy.optimize import least_squares
    from scipy.signal import find_peaks
    from birdseye_v2 import shuttle3d as S3
    o = np.load(os.path.join(OBS, uid + ".npz"))
    C, sd, sv = o["C"], o["sh_dir"], o["sh_vis"] > 0
    fps = float(np.asarray(o["fps"]).reshape(-1)[0]) if "fps" in o.files else 25.0
    T = len(C)
    pl = np.load(os.path.join(OUT, uid + ".npz"))
    J, T12 = pl["J24"], pl["tri12"]
    foot = o["foot"]
    pr = np.load(os.path.join(ROOT, "outputs", "cctv", "hitvid_lead34", "key_probs", uid + ".npz"))
    tri = {int(r[0]): np.array(r[1:4]) for r in json.load(open(os.path.join(ROOT, "outputs", "cctv", "tri", uid + ".json")))["shuttle"]}

    # hits: confident peaks of the video hit model (on the deployed teacher's rallies every real hit scored >= 0.98,
    # the spurious peaks 0.5-0.7); the model's near/far head gives the hitting side
    peaks = [int(h) for h in find_peaks(np.r_[0, pr["hit"], 0], height=float(os.environ.get("ST_HIT", "0.9")), distance=5)[0] - 1]
    hits = [(h, bool(pr["far"][min(h, len(pr["far"]) - 1)] > 0.5)) for h in peaks]

    def hands(h, q):
        """The player's two hands at frame h: triangulated wrists, else the body's, else above the feet."""
        out = []
        for i_coco, j_smpl in ((4, 20), (5, 21)):
            if np.isfinite(T12[h, q, i_coco]).all():
                out.append(T12[h, q, i_coco])
            elif np.isfinite(J[h, q, j_smpl]).all():
                out.append(J[h, q, j_smpl])
        if not out and np.isfinite(foot[h, q]).all():
            out.append(np.r_[foot[h, q], 1.3])
        return out

    contacts = []  # (frame, player slot, contact point, hand-to-ray distance)
    for h, far in hits:
        cand = [q for q in range(foot.shape[1]) if np.isfinite(foot[h, q]).all() and (foot[h, q, 1] > 6.7) == far]
        ks = [k for k in (h, h - 1, h + 1, h - 2, h + 2) if 0 <= k < T and sv[k]]
        best = None
        for q in cand:
            for w in hands(h, q):  # the racket hand is the one the shuttle is at
                if ks:
                    k = ks[0]
                    v = w - C[k]
                    X = C[k] + max(v @ sd[k], 0.0) * sd[k]  # the ray's point nearest the hand
                    dd = float(np.linalg.norm(X - w))
                else:
                    X, dd = w + np.array([0, 0, 0.5]), 9.0  # no shuttle in view: above the hand, weak
                if best is None or dd < best[3]:
                    best = (h, q, X, dd)
        if best is None:  # no hitter found: keep the hit, contact free on the shuttle's ray (typical depth for that side)
            y = 10.4 if far else 3.0
            if ks and abs(sd[ks[0], 1]) > 1e-6:
                k = ks[0]
                X = C[k] + max((y - C[k, 1]) / sd[k, 1], 0.0) * sd[k]
            else:
                X = np.array([3.05, y, 2.0])
            best = (h, -1, X, 9.0)
        contacts.append(best + (far,))

    P = np.full((T, 3), np.nan)
    good = np.zeros(T, bool)
    shot_px = []
    end = max([k for k in range(T) if sv[k]] or [0])
    for i, (h, q, X0, dd, _far) in enumerate(contacts):
        h1 = contacts[i + 1][0] if i + 1 < len(contacts) else end
        if h1 - h < 3:
            continue
        fr = np.arange(h, h1 + 1)
        ts = (fr - h) / fps
        tri_k = [k for k in fr if k in tri]
        ray_k = [k for k in fr if sv[k] and np.isfinite(C[k]).all()]
        X1 = contacts[i + 1][2] if i + 1 < len(contacts) else None

        def res(x):
            p0, v0 = x[:3], x[3:]
            S = S3.simulate(p0, v0, ts)
            r = [(p0 - X0) / (0.15 if dd < 1.2 else 0.6)]
            if tri_k:
                r.append(((S[[k - h for k in tri_k]] - np.array([tri[k] for k in tri_k])) / 0.05).ravel())
            if ray_k:
                r.append(ray_dist(S[[k - h for k in ray_k]], C[ray_k], sd[ray_k]) / 0.05)
            if X1 is not None:
                r.append((S[-1] - X1) / (0.15 if contacts[i + 1][3] < 1.2 else 0.6))
            r.append(np.minimum(S[:, 2], 0) / 0.02)  # never below the floor
            return np.concatenate(r)

        v_init = ((X1 if X1 is not None else X0 + np.array([0, 6 if X0[1] < 6.7 else -6, 0])) - X0) / max(ts[-1], 0.2)
        fit = least_squares(res, np.r_[X0, v_init + np.array([0, 0, 4.0])], loss="soft_l1", f_scale=1.0, max_nfev=200)
        S = S3.simulate(fit.x[:3], fit.x[3:], ts)
        P[fr] = S
        # keep a shot only when its depth is checked: by the two-camera points where there are some, otherwise by both
        # ends sitting on the shuttle's ray at a hitter's hand (the broadcast rays alone cannot check depth)
        e_ray = ray_dist(S[[k - h for k in ray_k]], C[ray_k], sd[ray_k]) if ray_k else np.array([])
        thirds = {min(2, 3 * (k - h) // max(h1 - h, 1)) for k in tri_k}  # depth checked across the whole flight
        if len(thirds) == 3:
            e = np.linalg.norm(S[[k - h for k in tri_k]] - np.array([tri[k] for k in tri_k]), axis=1)
            ok = np.median(e) < 0.10 and (not len(e_ray) or np.median(e_ray) < 0.10)
        else:
            e = e_ray
            ok = (len(e_ray) >= 4 and np.median(e_ray) < 0.10 and dd < 0.5 and X1 is not None
                  and contacts[i + 1][3] < 0.5)
        if ok:
            good[fr] = True
        elif len(tri_k) >= 2 and os.environ.get("ST_SPAN", "1") == "1":
            # partly checked flight: frames between two-camera checks that the flight passes are pinned by physics
            dk = np.linalg.norm(S[[k - h for k in tri_k]] - np.array([tri[k] for k in tri_k]), axis=1)
            chk = [k for k, dv in zip(tri_k, dk) if dv < 0.10]
            if len(chk) >= 2 and (not len(e_ray) or np.median(e_ray) < 0.10):
                good[chk[0]:chk[-1] + 1] = True
        shot_px.append((h, h1, len(e), float(np.median(e)) if len(e) else np.nan, round(dd, 2), bool(ok)))
    hits_out = [[int(c[0]), int(c[1]), int(c[4])] for c in contacts]
    np.savez_compressed(os.path.join(OUT, uid + "_shuttle.npz"), P=P.astype(np.float32), good=good,
                        hits=np.array(hits_out, int).reshape(-1, 3))
    ins = [k for k in range(T) if np.isfinite(P[k]).all()]
    print(f"{uid}: {len(hits)} hits, {len(contacts)} contacts, {sum(s[5] for s in shot_px)}/{len(shot_px)} shots kept, "
          f"labelled {good.sum()}/{len(ins)} frames", flush=True)


def shuttle_joint(uid):
    """Step 3, joint version: the whole rally in one fit. Unknowns: the 3D contact point of every hit and the launch
    velocity of every shot. Each shot is a gravity + drag flight from its contact; it must arrive at the next contact
    (shots share their contacts, so a well-seen shot pins its neighbours), lie on the broadcast camera's shuttle rays
    and on the side camera's own shuttle rays (every frame either camera saw it), start within racket reach of the
    hitter's hand on the hitter's side of the net, and pass above the net when it crosses. Hits and hitters are the
    simple rules' (video model peaks, alternation, hand nearest the ray). A frame is kept when its shot fits both
    cameras and the side camera checked that shot's depth across the flight."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from birdseye_v2 import shuttle3d as S3
    from xview_eval import side_refs
    from scipy.spatial.transform import Rotation
    import cv2
    o = np.load(os.path.join(OBS, uid + ".npz"))
    C, sd, sv = o["C"], o["sh_dir"], o["sh_vis"] > 0
    fps, T = 25.0, len(o["C"])
    pl = np.load(os.path.join(OUT, uid + ".npz"))
    J, T12, foot = pl["J24"], pl["tri12"], o["foot"]
    hz = np.load(os.path.join(OUT, uid + "_shuttle.npz"))["hits"]  # (frame, slot) from the simple rules
    side, shift, sh_side, _ = side_refs(uid)
    sk = sorted(k for k in sh_side if 0 <= k < T)
    if len(sk):
        cS, dS = side.rays(np.array([sh_side[k] for k in sk]))
    sray = {k: dS[i] for i, k in enumerate(sk)} if len(sk) else {}
    end = max([k for k in range(T) if sv[k]] + sk + [0])
    if len(hz):  # the last shot flies at most 3 s after the last hit (then the rally is over)
        end = min(end, int(hz[-1][0]) + int(3 * fps))
    H = [(int(r_[0]), int(r_[1]), bool(r_[2])) for r_ in hz] if len(hz) else []
    H = [h for h in H if h[0] < end - 2]
    if len(H) < 1:
        return
    bounds = [h for h, _, _ in H] + [end]
    n = len(H)
    NET_Y, NET_H, REACH = 6.7, 1.55, 0.8

    rhand = racket(uid, hand_only=True)  # racket hand per player, from the racket boxes (1 = right)

    def hand(h, q):
        # the racket hand only: the shuttle is struck by the racket held in this hand
        if q < 0:
            return []
        w = J[h, q, 21 if rhand[q] else 20]
        return [w] if np.isfinite(w).all() else []

    hands = [hand(h, q) for h, q, _ in H]
    near_side = [not far for _, _, far in H]

    def init_contact(i):
        h = H[i][0]
        ks = [k for k in (h, h - 1, h + 1, h - 2, h + 2) if 0 <= k < T and sv[k]]
        hs = hands[i]
        if ks and hs:
            w = min(hs, key=lambda w: ray_dist(w[None], C[ks[0]], sd[ks[0]][None])[0])
            return C[ks[0]] + max((w - C[ks[0]]) @ sd[ks[0]], 0) * sd[ks[0]]
        return hs[0] + np.array([0, 0, 0.5]) if hs else np.array([3.05, 3.0 if near_side[i] else 10.4, 2.0])

    x0 = []
    for i in range(n):
        c0 = init_contact(i)
        c1 = init_contact(i + 1) if i + 1 < n else c0 + np.array([0, 6.0 if c0[1] < NET_Y else -6.0, -c0[2]])
        dt = max((bounds[i + 1] - bounds[i]) / fps, 0.2)
        x0 += list(c0) + list((c1 - c0) / dt + np.array([0, 0, 0.5 * 9.81 * dt]))
    x0 = np.array(x0)
    frames = [np.arange(bounds[i], bounds[i + 1] + 1) for i in range(n)]
    tv_k = [[k for k in fr if sv[k] and np.isfinite(C[k]).all()] for fr in frames]
    sd_k = [[k for k in fr if k in sray] for fr in frames]
    pc = [[] for _ in range(n)]  # close-up shuttle rays per shot: (t in s from the shot's start, centre, direction)

    def landing(S):
        z = np.where(S[1:, 2] <= 0.0)[0]
        return int(z[0]) + 2 if len(z) else len(S)

    def shot_res(i, x):
        c, v = x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6]
        fr = frames[i]
        S = S3.simulate(c, v, (fr - fr[0]) / fps)
        land = landing(S) if i == n - 1 else len(S)  # the last shot ends where it lands: later detections are not flight
        r = []
        if tv_k[i]:
            m = np.array([k - fr[0] < land for k in tv_k[i]], float)
            r.append(m * ray_dist(S[[k - fr[0] for k in tv_k[i]]], C[tv_k[i]], sd[tv_k[i]]) / 0.05)
        if sd_k[i]:
            m = np.array([k - fr[0] < land for k in sd_k[i]], float)
            r.append(m * ray_dist(S[[k - fr[0] for k in sd_k[i]]], cS, np.array([sray[k] for k in sd_k[i]])) / 0.05)
        if pc[i]:
            tt = np.array([o_[0] for o_ in pc[i]])
            Sx = S3.simulate(c, v, tt)
            m = (tt * fps < land).astype(float)
            r.append(m * ray_dist(Sx, np.array([o_[1] for o_ in pc[i]]), np.array([o_[2] for o_ in pc[i]])) / 0.05)
        if i + 1 < n:
            r.append((S[-1] - x[6 * (i + 1):6 * (i + 1) + 3]) / 0.03)  # arrive at the next contact
        hs = hands[i]
        dmin = min(np.linalg.norm(c - w) for w in hs) if hs else 0.0
        # at a hit the shuttle is at the racket head: racket length from the hitter's hand (+-15 cm)
        r.append([(dmin - GRIP_TO_HEAD) / 0.02] if hs else [0.0])  # firmly racket length from the racket hand
        r.append([max((c[1] - NET_Y) if near_side[i] else (NET_Y - c[1]), 0.0) / 0.05])  # hitter's side of the net
        cross = np.where(np.diff(np.sign(S[:, 1] - NET_Y)) != 0)[0]
        r.append([max(NET_H - S[cross[0], 2], 0.0) / 0.05] if len(cross) else [0.0])  # over the net
        r.append(np.minimum(S[:land, 2], 0) / 0.02 if i == n - 1 else np.minimum(S[:, 2], 0) / 0.02)
        r[-1] = np.r_[r[-1], np.zeros(len(S) - len(r[-1]))]
        return np.concatenate([np.atleast_1d(np.asarray(a, float)).ravel() for a in r])

    def solve(xs):
        sizes = [len(shot_res(i, xs)) for i in range(n)]
        sp = lil_matrix((sum(sizes), 6 * n), dtype=int)
        row = 0
        for i, m in enumerate(sizes):
            sp[row:row + m, 6 * i:6 * i + 6] = 1
            if i + 1 < n:
                sp[row:row + m, 6 * (i + 1):6 * (i + 1) + 3] = 1
            row += m
        return least_squares(lambda x: np.concatenate([shot_res(i, x) for i in range(n)]), xs, jac_sparsity=sp,
                             loss="soft_l1", f_scale=1.0, max_nfev=1000, x_scale="jac")

    fit = solve(x0)
    x = fit.x
    src = os.environ.get("ST_PCAM", "none")  # close-up shuttle: none | self (player-based calibration) | old
    n_pc = 0
    if src != "none":  # second pass: each close-up frame's streak nearest to where the flight projects becomes a ray
        from birdseye_v2.court import Camera
        for vw in ("p1", "p2"):
            sp_ = os.path.join(ROOT, "outputs", "cctv_" + vw, "shuttle_streak_m", uid + ".json")
            if src == "self":
                cp = os.path.join(ROOT, "outputs", "cctv_" + vw, "selfcal", uid + ".npz")
            else:
                cp = os.path.join(ROOT, "outputs", "cctv_" + vw, "pcam", "calib", uid + ".npz")
            if not (os.path.exists(sp_) and os.path.exists(cp)):
                continue
            cal = np.load(cp)
            okc = cal["ok"] if "ok" in cal.files else np.isfinite(cal["f"])
            shv = float(cal["shift"]) if "shift" in cal.files and src == "old" else {"p1": -7.5, "p2": -6.9}[vw]
            dist = (float(cal["k1"]), 0.0) if src == "old" else (0.0, 0.0)
            stk = json.load(open(sp_))
            for kf, peaks in zip(stk["frames"], stk["peaks"]):
                if not peaks or kf >= len(okc) or not okc[kf]:
                    continue
                t = kf - shv
                i = next((j for j in range(n) if bounds[j] <= t < bounds[j + 1]), None)
                if i is None:
                    continue
                Rw = Rotation.from_rotvec(cal["rvec"][kf]).as_matrix()
                cam = Camera(float(cal["f"][kf]), cv2.Rodrigues(Rw)[0].ravel(), -Rw @ cal["C"], (864, 486), dist)
                Xp = S3.simulate(x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6], [(t - bounds[i]) / fps])[0]
                uv = cam.project(Xp[None])[0]
                pk = np.array([q_[:2] for q_ in peaks], float)
                dpx = np.linalg.norm(pk - uv, axis=1)
                if dpx.min() > 15:
                    continue
                c_, d_ = cam.rays(pk[[int(np.argmin(dpx))]])
                pc[i].append(((t - bounds[i]) / fps, c_, d_[0]))
                n_pc += 1
        if n_pc:
            fit = solve(x)
            x = fit.x
            # drop close-up detections the flight cannot agree with (a wrong streak), then fit once more
            dropped = 0
            for i in range(n):
                keep_ = []
                for o_ in pc[i]:
                    Xo = S3.simulate(x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6], [o_[0]])
                    if ray_dist(Xo, o_[1], o_[2][None])[0] <= 0.20:
                        keep_.append(o_)
                dropped += len(pc[i]) - len(keep_)
                pc[i] = keep_
            n_pc -= dropped
            if dropped:
                fit = solve(x)
                x = fit.x
    P = np.full((T, 3), np.nan)
    good = np.zeros(T, bool)
    kept = 0
    for i in range(n):
        fr = frames[i]
        S = S3.simulate(x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6], (fr - fr[0]) / fps)
        if i == n - 1:
            land = landing(S)
            fr, S = fr[:land], S[:land]
            tv_k[i] = [k for k in tv_k[i] if k <= fr[-1]]
            sd_k[i] = [k for k in sd_k[i] if k <= fr[-1]]
        P[fr] = S
        e_tv = ray_dist(S[[k - fr[0] for k in tv_k[i]]], C[tv_k[i]], sd[tv_k[i]]) if tv_k[i] else np.array([])
        e_sd = ray_dist(S[[k - fr[0] for k in sd_k[i]]], cS, np.array([sray[k] for k in sd_k[i]])) if sd_k[i] else np.array([])
        pk_t = [o_[0] * fps for o_ in pc[i] if o_[0] * fps < len(fr)]  # close-up rays check depth too
        e_pc = (ray_dist(S3.simulate(x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6], [o_[0] for o_ in pc[i] if o_[0] * fps < len(fr)]),
                         np.array([o_[1] for o_ in pc[i] if o_[0] * fps < len(fr)]),
                         np.array([o_[2] for o_ in pc[i] if o_[0] * fps < len(fr)])) if pk_t else np.array([]))
        # keep a shot when a second camera saw it (side or close-up, >= 2 points) and every camera agrees with it
        e_dep = np.r_[e_sd, e_pc]
        ok = (len(e_dep) >= 2 and np.median(e_dep) < 0.10 and (not len(e_tv) or np.median(e_tv) < 0.10))
        if ok:
            good[fr] = True; kept += 1
    np.savez_compressed(os.path.join(OUT, uid + "_shuttle.npz"), P=P.astype(np.float32), good=good,
                        hits=np.array([[h, q, int(f)] for h, q, f in H], int).reshape(-1, 3))
    print(f"{uid}: joint fit of {n} shots ({fit.nfev} evals), close-up rays {n_pc} ({src}), kept {kept}/{n} shots, labelled {good.sum()}/"
          f"{int(np.isfinite(P).all(1).sum())} frames", flush=True)


GRIP_TO_HEAD = 0.47  # m, hand to racket-head centre
BOX_R = float(os.environ.get("ST_BOXR", "0.47"))  # m, hand to the racket box's centre (mid-racket)


def racket(uid, hand_only=False):
    """Rackets, one rule: the racket head is where a racket box's ray passes at racket length from the hand. Every
    calibrated camera that sees a box near the player gives two candidate heads (the ray meets the sphere of radius
    GRIP_TO_HEAD around the hand twice); the head is the candidate the cameras agree on (else the one nearest the
    previous frame). The racket hand is the hand the boxes sit next to most often. At a hit the hitter's head is on the
    shuttle's contact point. Short gaps are bridged, the direction lightly smoothed.
    Output outputs/cctv/simple_teacher/<uid>_racket.npz: grip, head (T,P,3), hand (P,) 1 = right."""
    import cctv_tri as CT
    from birdseye_v2.court import Camera
    from scipy.spatial.transform import Rotation
    import cv2
    o = np.load(os.path.join(OBS, uid + ".npz"))
    T = len(o["C"])
    J = np.load(os.path.join(OUT, uid + ".npz"))["J24"]
    P_ = J.shape[1]
    sh = np.load(os.path.join(OUT, uid + "_shuttle.npz"))
    tv = Camera.from_dict(json.load(open(os.path.join(ROOT, "outputs", "cctv", "calib_bc", uid + ".json")))["cam"])
    side, shift = CT.side_camera(uid)

    def boxes(path):
        if not os.path.exists(path):
            return None
        d = np.load(path)
        idx = np.r_[0, np.cumsum(d["counts"])]
        return [d["boxes"][idx[i]:idx[i + 1]] for i in range(len(d["counts"]))]

    views = [("tv", boxes(os.path.join(ROOT, "outputs", "cctv", "racket", uid + ".npz")), lambda t: (tv, t)),
             ("side", boxes(os.path.join(ROOT, "outputs", "cctv_side", "racket", uid + ".npz")), lambda t: (side, t + shift))]
    for vw, sync in (("p1", -7.5), ("p2", -6.9)):
        cp = os.path.join(ROOT, "outputs", "cctv_" + vw, "selfcal", uid + ".npz")
        if not os.path.exists(cp):
            continue
        cal = np.load(cp)

        def cam_at(t, cal=cal, sync=sync):
            k = int(round(t + sync))
            if not (0 <= k < len(cal["ok"]) and cal["ok"][k]):
                return None, k
            Rw = Rotation.from_rotvec(cal["rvec"][k]).as_matrix()
            return Camera(float(cal["f"][k]), cv2.Rodrigues(Rw)[0].ravel(), -Rw @ cal["C"], (864, 486), (0, 0)), k
        views.append((vw, boxes(os.path.join(ROOT, "outputs", "cctv_" + vw, "racket", uid + ".npz")), cam_at))

    # candidate heads per frame, player, hand: list of (point, view)
    cand = [[[[], []] for _ in range(P_)] for _ in range(T)]
    votes = np.zeros((P_, 2))
    for vw, B, cam_of in views:
        if B is None:
            continue
        for t in range(T):
            cam, k = cam_of(t)
            if cam is None or not (0 <= k < len(B)) or not len(B[k]):
                continue
            bx = B[k][B[k][:, 4] > 0.15] if B[k].shape[1] > 4 else B[k]
            if not len(bx):
                continue
            c, D = cam.rays(np.c_[(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2])
            for q in range(P_):
                for hnd, wj in ((0, 20), (1, 21)):
                    w = J[t, q, wj]
                    if not np.isfinite(w).all():
                        continue
                    for d in D:
                        s0 = (w - c) @ d
                        p0 = c + s0 * d
                        d0 = np.linalg.norm(p0 - w)
                        if d0 > BOX_R or s0 <= 0:
                            continue
                        h = np.sqrt(BOX_R ** 2 - d0 ** 2)  # the box centre is mid-racket: extend to the head
                        for pc_ in (p0 - h * d, p0 + h * d):
                            cand[t][q][hnd].append((w + GRIP_TO_HEAD * (pc_ - w) / BOX_R, vw))
                        votes[q, hnd] += 1
    hand = (votes[:, 1] >= votes[:, 0]).astype(int)  # 1 = right
    if hand_only:
        return hand
    grip = np.full((T, P_, 3), np.nan)
    head = np.full((T, P_, 3), np.nan)
    # the racket moves smoothly through its candidates: one choice for the whole rally (dynamic programming). Each
    # frame prefers candidates the cameras agree on and that continue the forearm; moving the head far between frames
    # costs. Candidates are directions from the hand (unit), so the head is hand + GRIP_TO_HEAD * direction.
    W_AGREE, W_FORE, W_MOVE = 1.0, 0.5, 3.0
    for q in range(P_):
        wj = 21 if hand[q] else 20
        ts, U, unary = [], [], []
        for t in range(T):
            w = J[t, q, wj]
            if not np.isfinite(w).all():
                continue
            grip[t, q] = w
            cs = cand[t][q][hand[q]]
            if not cs:
                continue
            pts = np.array([p for p, _ in cs]); vs = [v for _, v in cs]
            u = (pts - w) / (np.linalg.norm(pts - w, axis=1, keepdims=True) + 1e-9)
            agree = np.array([sum(1 for j in range(len(u)) if vs[j] != vs[i] and np.linalg.norm(u[j] - u[i]) * GRIP_TO_HEAD < 0.12)
                              for i in range(len(u))], float)
            el = J[t, q, 19 if hand[q] else 18]
            fa = (w - el) / (np.linalg.norm(w - el) + 1e-9) if np.isfinite(el).all() else np.array([0, 0, 1.0])
            ts.append(t); U.append(u); unary.append(-W_AGREE * agree + W_FORE * (1 - u @ fa))
        if not ts:
            continue
        cost, back = [unary[0]], []
        for k in range(1, len(ts)):
            gap = ts[k] - ts[k - 1]
            mv = np.linalg.norm(U[k][:, None, :] - U[k - 1][None, :, :], axis=2) * GRIP_TO_HEAD / 0.47  # (n_k, n_k-1)
            tot = cost[-1][None, :] + W_MOVE * mv / max(gap, 1) ** 0.5
            back.append(np.argmin(tot, axis=1))
            cost.append(unary[k] + tot.min(axis=1))
        i = int(np.argmin(cost[-1]))
        for k in range(len(ts) - 1, -1, -1):
            t = ts[k]
            uk = U[k][i]
            # average the candidates the cameras agree on with the chosen one
            near = np.linalg.norm(U[k] - uk, axis=1) * GRIP_TO_HEAD < 0.12
            uk = U[k][near].mean(0)
            head[t, q] = grip[t, q] + GRIP_TO_HEAD * uk / (np.linalg.norm(uk) + 1e-9)
            if k:
                i = int(back[k - 1][i])
    # bridge gaps up to 12 frames (direction interpolated), then smooth the direction over 5 frames
    for q in range(P_):
        u = (head[:, q] - grip[:, q]) / GRIP_TO_HEAD
        ok = np.isfinite(u).all(1)
        idx = np.where(ok)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= 12:
                for t in range(a + 1, b):
                    if np.isfinite(grip[t, q]).all():
                        w_ = (t - a) / (b - a)
                        u[t] = (1 - w_) * u[a] + w_ * u[b]
        us = u.copy()
        okk = np.isfinite(u).all(1)
        for t in np.where(okk)[0]:
            m = [s for s in range(max(0, t - 2), min(T, t + 3)) if okk[s]]
            us[t] = u[m].mean(0)
        us /= np.linalg.norm(us, axis=1, keepdims=True) + 1e-9
        head[:, q] = np.where(np.isfinite(us).all(1, keepdims=True) & np.isfinite(grip[:, q]).all(1, keepdims=True),
                              grip[:, q] + GRIP_TO_HEAD * us, np.nan)
    # at a hit the hitter's head is on the shuttle (last, after smoothing, so it stays exact; eased over +-2 frames)
    Psh = sh["P"]
    for row in sh["hits"]:
        h, q = int(row[0]), int(row[1])
        if q < 0 or q >= P_ or not np.isfinite(Psh[min(h, len(Psh) - 1)]).all() or not np.isfinite(grip[h, q]).all():
            continue
        X = Psh[h]
        if np.linalg.norm(X - grip[h, q]) > 1.2:
            continue
        for dt_, wgt in ((-2, 0.3), (-1, 0.7), (0, 1.0), (1, 0.7), (2, 0.3)):
            t = h + dt_
            if not (0 <= t < T) or not np.isfinite(grip[t, q]).all():
                continue
            base = head[t, q] if np.isfinite(head[t, q]).all() else X
            u = (1 - wgt) * (base - grip[t, q]) + wgt * (X - grip[t, q])
            head[t, q] = grip[t, q] + GRIP_TO_HEAD * u / (np.linalg.norm(u) + 1e-9)
    np.savez_compressed(os.path.join(OUT, uid + "_racket.npz"), grip=grip.astype(np.float32), head=head.astype(np.float32), hand=hand)
    have = np.isfinite(head).all(2) & np.isfinite(grip).all(2)
    pres = np.isfinite(grip).all(2)
    print(f"{uid}: racket on {100 * have.sum() / max(pres.sum(), 1):.0f}% of player-frames, hands {hand.tolist()}", flush=True)


def bodies(uid):
    """Body labels in the format src/student/train_rallynet.py reads (BODY24, BODY_DIR=simple_body): the 24 joints of every
    player where both fixed cameras triangulated them (mode 2); elsewhere none (feet-only placements are not labels)."""
    a = np.load(os.path.join(OUT, uid + ".npz"))
    J, mode = a["J24"], a["mode"]
    T, P = mode.shape
    out = {"frames": np.arange(T)}
    for q, name in enumerate(SLOTS[:P]):
        Jq = np.where((mode[:, q] == 2)[:, None, None], J[:, q], np.nan).astype(np.float32)
        if os.environ.get("ST_FLOOR", "1") == "1":
            # the standing foot is on the floor: when the lower ankle is near ankle height (not mid-jump), the body is
            # moved vertically so it is exactly there (VIMO's leg length need not match the player's)
            low = np.nanmin(Jq[:, [7, 8], 2], axis=1)
            near = np.isfinite(low) & (low < ANKLE_H + 0.25)
            Jq[near, :, 2] -= (low[near] - ANKLE_H)[:, None]
        out[name] = Jq
        out[name + "_nobs"] = np.where((mode[:, q] == 2)[:, None], [[1, 1, 0, 0]], [[1, 0, 0, 0]]).astype(np.int8)
    d = os.path.join(ROOT, "outputs", "cctv", "simple_body")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, uid + ".npz"), **out)


def compare_shuttle(uid):
    """Simple teacher's shuttle vs the deployed teacher (docs/teacher, frames it certified) and its hits."""
    d = json.load(open(os.path.join(ROOT, "..", "Birdseye-v2-new", "docs", "teacher", "d", uid + ".json")))
    a = np.load(os.path.join(OUT, uid + "_shuttle.npz"))
    P, good = a["P"], a["good"]
    dep = {int(r[0]): (np.array(r[1:4]), int(r[4])) for r in d["path"]}
    both = [k for k, (x, lab) in dep.items() if lab == 1 and k < len(P) and good[k]]
    err = np.array([np.linalg.norm(P[k] - dep[k][0]) for k in both])
    cert = [k for k, (x, lab) in dep.items() if lab == 1]
    th = np.array(d["hits"]); sh = a["hits"][:, 0] if len(a["hits"]) else np.array([])
    matched = sum(np.min(np.abs(sh - h)) <= 2 for h in th) if len(sh) else 0
    print(f"  {uid}: deployed certified {len(cert)} frames, ours labels {int(good.sum())}; on frames both label: "
          f"{len(both)}, median {np.median(err) * 100 if len(err) else np.nan:.0f} cm, p90 "
          f"{np.percentile(err, 90) * 100 if len(err) else np.nan:.0f} cm | hits: deployed {len(th)}, ours {len(sh)}, "
          f"deployed found within 2 frames {matched}")


def export(uid):
    """Labels in the format src/student/train_rallynet.py reads (TEACH=1 TEACH_DIR=<ST_DIR>_json): kept shuttle frames and the
    hits; no hit is masked (every hit the rules keep is a label)."""
    a = np.load(os.path.join(OUT, uid + "_shuttle.npz"))
    P, good = a["P"], a["good"]
    S = [[int(k), *np.round(P[k], 4).tolist()] for k in range(len(P)) if good[k] and np.isfinite(P[k]).all()]
    hits = [int(h) for h in a["hits"][:, 0]] if len(a["hits"]) else []
    d = OUT + "_json"
    os.makedirs(d, exist_ok=True)
    ins = int(np.isfinite(P).all(1).sum())
    json.dump({"S": S, "hits": hits, "hit_mask": [], "conf_frac": round(len(S) / max(ins, 1), 3)},
              open(os.path.join(d, uid + ".json"), "w"))


def all_stages(uid):
    """players -> shuttle -> export for one rally; a failure is reported and skipped (that rally gets no labels)."""
    try:
        players(uid); shuttle(uid); export(uid)
    except Exception as e:
        print(f"{uid}: FAILED {e!r}", flush=True)


if __name__ == "__main__":
    stage, uids = sys.argv[1], sys.argv[2:]
    for u in uids:
        {"players": players, "compare": compare, "shuttle": shuttle, "shuttle_joint": shuttle_joint, "racket": racket, "bodies": bodies,
         "compare_shuttle": compare_shuttle, "export": export, "all": all_stages}[stage](u)
