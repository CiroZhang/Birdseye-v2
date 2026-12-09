"""Simple teacher: players from the two fixed cameras (the start of src/teacher/body_mv.py and the close-up
self-calibration, src/teacher/pcam_selfcal.py).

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
usage: python src/teacher/simple_teacher.py players uid ...
"""
import os, sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
pass  # paths set with ROOT
from players import load_pose, foot_point, ANKLE_H  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "cctv", os.environ.get("ST_DIR", "simple_teacher"))
OBS = os.path.join(ROOT, "outputs", "rally_obs", "cctv")
MAX_GAP = 0.15                                         # m: two rays must pass this close to be the same point
MATCH = 0.8                                            # m: side person <-> broadcast slot, feet on the court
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
    o = np.load(os.path.join(OBS, uid + ".npz"))
    C, kd, kc, foot = o["C"], o["kp_dir"], o["kp_conf"], o["foot"]
    T, P = kc.shape[:2]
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
                J = rel - ank + np.r_[foot[t, q], ANKLE_H]
                J24[t, q] = J
                mode[t, q] = 1
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, uid + ".npz"), J24=J24.astype(np.float32), mode=mode,
                        tri12=tri12.astype(np.float32), gap=gap.astype(np.float32))
    m = mode[mode > 0]
    print(f"{uid}: player-frames {len(m)}, triangulated {100 * (m == 2).mean():.0f}%, feet only {100 * (m == 1).mean():.0f}%, "
          f"median ray gap {np.nanmedian(gap) * 100:.1f} cm", flush=True)


if __name__ == "__main__":
    stage, uids = sys.argv[1], sys.argv[2:]
    for u in uids:
        {"players": players}[stage](u)
