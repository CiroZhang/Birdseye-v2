"""Broadcast + side two-view triangulation for the CCTV rallies: the 3D shuttle and the players' body keypoints.

Cameras: the TV/broadcast view (per-clip BirdsCourt camera, outputs/cctv/calib_bc) and the fixed side camera
(outputs/cctv/side_cam_<session>.json, src/detection/calibrate.py, once per session). The clips are cut synced, so
frame k is the same instant in both, up to the side feed's lag.

Shuttle: both shuttle tracks refined (outputs/cctv{,_side}/refined). The court is symmetric under a 180 deg turn about
its centre, so the side camera's world frame may be that turn away from the TV camera's, and the side feed's video can
lag its audio (the audio sync) by a few frames; the session takes the turn and frame shift that make the two views'
rays meet (median gap over a sample of rallies). A frame is kept when the rays pass within MAX_GAP of each other and
the midpoint is in the hall above the court. side_camera(uid) gives later stages that camera and shift.

Players (the start of src/teacher/bodies.py and the close-up self-calibration, src/teacher/closeup_selfcal.py), one
rule per case, nothing learned:
  - seen by broadcast AND side: triangulate each body keypoint from the two cameras' rays (the closest point between
    the rays, kept when they pass within PLAYERS_MAX_GAP);
  - seen by the broadcast only: the feet are on the floor (the broadcast ankle ray cut at ankle height);
  - the body's shape (24 SMPL joints) is VIMO's pose from the broadcast view, turned about the vertical and moved so
    it sits on the triangulated keypoints (or, feet-only, so its ankles stand on that floor point).
Player identities are the broadcast tracks (rally_obs slots); a side person is matched to a slot by where their feet
are on the court.

usage: python src/teacher/triangulation.py shuttle [uid ...]       (no uid = every rally with a refined side track)
       -> outputs/cctv/tri/<uid>.json {shuttle: [[frame, x, y, z], ...], gap_med, n_tv, n_side, shift, turned}
          (DroneData _gt.json style)
       python src/teacher/triangulation.py players uid ...
       -> outputs/cctv/<ST_DIR or simple_teacher>/<uid>.npz: J24 (T,P,24,3) court-frame joints (NaN: player not
          present), mode (T,P) 2 = triangulated, 1 = feet only, 0 = none, tri12 (T,P,12,3) the triangulated COCO body
          keypoints themselves (NaN where not triangulated), gap (T,P,12) ray gaps.
"""
import glob, json, os, sys
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# ---- Shuttle: broadcast + side rays ------------------------------------------------------------------------
from detection.court import L, W, Camera  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "cctv", "tri")
MAX_GAP = 0.1  # m (well-matched frames meet within ~2 cm)
SHIFTS = range(-15, 16)  # side frame = TV frame + shift


def turn180(cam):
    A, b = np.diag([-1.0, -1.0, 1.0]), np.array([W, L, 0.0])  # X_old = A X_new + b
    return Camera(cam.f, cv2.Rodrigues(cam.R @ A)[0].ravel(), cam.R @ b + cam.tvec, cam.size, cam.dist)


def track(path):
    if not os.path.exists(path):
        return {}
    t = json.load(open(path))
    return dict(zip(t["frames"], np.array(t["px"], float).reshape(-1, 2)))


def closest(c1, d1, c2, d2):
    """Midpoint and gap of the closest approach of rays c + s d (rows)."""
    w = c1 - c2
    a, b, c = (d1 * d1).sum(1), (d1 * d2).sum(1), (d2 * d2).sum(1)
    d, e = (d1 * w).sum(1), (d2 * w).sum(1)
    den = np.maximum(a * c - b * b, 1e-9)
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = c1 + s[:, None] * d1, c2 + t[:, None] * d2
    return (p1 + p2) / 2, np.linalg.norm(p1 - p2, axis=1), s, t


def tri(uid, side, shift=0):
    cp = os.path.join(ROOT, "outputs", "cctv", "calib_bc", uid + ".json")
    c = json.load(open(cp)).get("cam") if os.path.exists(cp) else None
    if not c:
        return None
    tv = Camera.from_dict(c)
    a, b = track(os.path.join(ROOT, "outputs", "cctv", "refined", uid + ".json")), \
        track(os.path.join(ROOT, "outputs", "cctv_side", "refined", uid + ".json"))
    fr = sorted(k for k in a if k + shift in b)
    if not fr:
        return {"frames": np.zeros(0, int), "X": np.zeros((0, 3)), "gap": np.zeros(0), "n_tv": len(a), "n_side": len(b)}
    c1, d1 = tv.rays(np.array([a[k] for k in fr]))
    c2, d2 = side.rays(np.array([b[k + shift] for k in fr]))
    X, gap, s, t = closest(np.broadcast_to(c1, d1.shape), d1, np.broadcast_to(c2, d2.shape), d2)
    ok = (s > 0) & (t > 0)
    return {"frames": np.array(fr)[ok], "X": X[ok], "gap": gap[ok], "n_tv": len(a), "n_side": len(b)}


def session_of(uid):
    return uid.rsplit("_", 1)[0]


def side_cam_raw(sess):
    """The session's side camera as calibrated (src/detection/calibrate.py; the first session's file has no suffix)."""
    p = os.path.join(ROOT, "outputs", "cctv", f"side_cam_{sess}.json")
    p = p if os.path.exists(p) else os.path.join(ROOT, "outputs", "cctv", "side_cam.json")
    return Camera.from_dict(json.load(open(p))["cam"])


def side_camera(uid):
    """(side camera in the TV camera's world frame, frame shift) for a triangulated rally, or None."""
    tp = os.path.join(OUT, uid + ".json")
    if not os.path.exists(tp):
        return None
    t = json.load(open(tp))
    cam = side_cam_raw(session_of(uid))
    return (turn180(cam) if t.get("turned", True) else cam), t.get("shift", 0)


def main(uids=()):
    uids = list(uids) or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(ROOT, "outputs", "cctv_side", "refined", "*.json")))
    os.makedirs(OUT, exist_ok=True)
    for sess in sorted(set(map(session_of, uids))):
        su = [u for u in uids if session_of(u) == sess]
        side0 = side_cam_raw(sess)
        probe = su[:: max(1, len(su) // 60)]
        med = {}
        for name, cam in (("as is", side0), ("turned", turn180(side0))):
            for sh in SHIFTS:
                g = [r["gap"] for r in (tri(u, cam, sh) for u in probe) if r is not None and len(r["gap"])]
                med[name, sh] = float(np.median(np.concatenate(g))) if g else np.inf
        (name, shift), best = min(med.items(), key=lambda kv: kv[1])
        side = side0 if name == "as is" else turn180(side0)
        print(f"{sess} side camera: {name}, shift {shift} frames, probe median gap {best:.3f} m "
              f"(unshifted: as is {med['as is', 0]:.3f}, turned {med['turned', 0]:.3f})", flush=True)
        kept, both, rallies = 0, 0, 0
        for u in su:
            r = tri(u, side, shift)
            if r is None:
                continue
            X, gap = r["X"], r["gap"]
            ok = (gap < MAX_GAP) & (X[:, 2] > -0.1) & (X[:, 2] < 15) & (X[:, 0] > -3) & (X[:, 0] < W + 3) &                  (X[:, 1] > -4) & (X[:, 1] < L + 4)
            rows = [[int(f)] + [round(float(v), 4) for v in x] for f, x in zip(r["frames"][ok], X[ok])]
            json.dump({"shuttle": rows, "gap_med": float(np.median(gap)) if len(gap) else None,
                       "n_tv": r["n_tv"], "n_side": r["n_side"], "shift": shift, "turned": name == "turned"}, open(os.path.join(OUT, u + ".json"), "w"))
            kept, both, rallies = kept + len(rows), both + len(gap), rallies + 1
        print(f"{sess}: {rallies} rallies: {both} frames seen by both views, {kept} kept (gap < {MAX_GAP} m)", flush=True)


# ---- Players: broadcast + side keypoints, VIMO body shape --------------------------------------------------
from detection.people import load_pose, foot_point, ANKLE_H  # noqa: E402

PLAYERS_OUT = os.path.join(ROOT, "outputs", "cctv", os.environ.get("ST_DIR", "simple_teacher"))
OBS = os.path.join(ROOT, "outputs", "rally_obs", "cctv")
PLAYERS_MAX_GAP = 0.15                                 # m: two rays must pass this close to be the same point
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
    o = np.load(os.path.join(OBS, uid + ".npz"))
    C, kd, kc, foot = o["C"], o["kp_dir"], o["kp_conf"], o["foot"]
    T, P = kc.shape[:2]
    side, shift = side_camera(uid)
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
                        if X is not None and g < PLAYERS_MAX_GAP:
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
    os.makedirs(PLAYERS_OUT, exist_ok=True)
    np.savez_compressed(os.path.join(PLAYERS_OUT, uid + ".npz"), J24=J24.astype(np.float32), mode=mode,
                        tri12=tri12.astype(np.float32), gap=gap.astype(np.float32))
    m = mode[mode > 0]
    print(f"{uid}: player-frames {len(m)}, triangulated {100 * (m == 2).mean():.0f}%, feet only {100 * (m == 1).mean():.0f}%, "
          f"median ray gap {np.nanmedian(gap) * 100:.1f} cm", flush=True)


if __name__ == "__main__":
    cmd, args = sys.argv[1:2], sys.argv[2:]
    if cmd == ["shuttle"]:
        main(args)
    elif cmd == ["players"]:
        for u in args:
            players(u)
    else:
        sys.exit(__doc__)
