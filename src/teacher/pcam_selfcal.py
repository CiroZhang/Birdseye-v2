"""Player cameras calibrated from the players (no court points, no hand clicks, no frame-to-frame chain).

A player camera stays at one position C for the whole session and only turns and zooms. The two fixed cameras already
triangulate the players' body keypoints (src/teacher/simple_teacher.py, tri12). In a close-up frame, YOLO sees the same
keypoints in 2D. So per frame only the rotation (3) and focal length (1) are unknown, fitted to those 2D-3D pairs;
C is shared by every frame of the session and found once, by the C that lets the most frames fit.

Per frame: candidate pairings (close-up person <-> triangulated player); for each and a range of focal lengths, the
rotation in closed form (Kabsch between the directions from C to the 3D joints and the camera's pixel directions);
the best is refined by robust least squares on pixels. Kept when >= MIN_PTS joints fit with median <= MAX_PX px.
Time: close-up frame k = broadcast frame k + SYNC[view] (the audio sync; src/teacher/hit_clips.py).

Output outputs/cctv_<view>/selfcal/<uid>.npz: rvec (Tp,3), f (Tp,), ok (Tp,), px (Tp,) median reprojection, C (3,)
usage: python src/teacher/pcam_selfcal.py centre <view> <session>      (C from a sample of the session's rallies)
       python src/teacher/pcam_selfcal.py rally <view> uid ...          (per-frame rotation + zoom, C fixed)
       python src/teacher/pcam_selfcal.py check <view> uid ...          (court lines: precision vs the existing calibration)
"""
import glob, json, os, sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
pass  # paths set with ROOT
from birdseye_v2.players import load_pose  # noqa: E402

W_, H_ = 864, 486
CX, CY = W_ / 2, H_ / 2
SYNC = {"p1": -7.5, "p2": -6.9}
COCO12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
MIN_KP, MIN_PTS, MAX_PX = 0.5, 6, 8.0
FS = np.geomspace(500, 4000, 28)
ST = os.path.join(ROOT, "outputs", "cctv", "simple_teacher")


def pairs_at(view, uid, cache={}):
    """For every close-up frame: list of (person keypoints (12,3) px+score, [(slot, 3D joints (12,3)) ...])."""
    key = (view, uid)
    if key in cache:
        return cache[key]
    t12 = np.load(os.path.join(ST, uid + ".npz"))["tri12"]
    people = load_pose(os.path.join(ROOT, "outputs", "cctv_" + view, "pose", uid + ".npz"))
    out = []
    for k, ppl in enumerate(people):
        t = int(round(k - SYNC[view]))
        if not 0 <= t < len(t12):
            out.append(None); continue
        players = [(q, t12[t, q]) for q in range(t12.shape[1]) if np.isfinite(t12[t, q]).all(1).sum() >= MIN_PTS]
        persons = [p[COCO12] for p in ppl if (p[COCO12, 2] > MIN_KP).sum() >= MIN_PTS]
        out.append((persons, players) if players and persons else None)
    cache[key] = out
    return out


def kabsch(a, b):
    """Rotation R with R a_i ~ b_i (unit vectors, rows)."""
    U, _, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def project(R, f, C, X):
    c = (X - C) @ R.T
    return np.c_[f * c[:, 0] / c[:, 2] + CX, f * c[:, 1] / c[:, 2] + CY], c[:, 2]


def solve_frame(C, persons, players, prev=None):
    """Best (R, f, slot, median px, n) for one close-up frame, or None."""
    best = None
    for person in persons:
        for q, X in players:
            m = (person[:, 2] > MIN_KP) & np.isfinite(X).all(1)
            if m.sum() < MIN_PTS:
                continue
            uv, Xm = person[m, :2], X[m]
            dw = Xm - C
            dw /= np.linalg.norm(dw, axis=1, keepdims=True)
            fs = FS if prev is None else np.r_[prev[1] * np.array([0.85, 0.93, 1.0, 1.07, 1.15]), FS[::4]]
            for f in fs:
                dc = np.c_[(uv[:, 0] - CX) / f, (uv[:, 1] - CY) / f, np.ones(len(uv))]
                dc /= np.linalg.norm(dc, axis=1, keepdims=True)
                R = kabsch(dw, dc)
                p, z = project(R, f, C, Xm)
                if (z <= 0).any():
                    continue
                e = np.median(np.linalg.norm(p - uv, axis=1))
                if best is None or e < best[3]:
                    best = (R, f, q, e, int(m.sum()), uv, Xm)
    if best is None:
        return None
    R, f, q, e, n, uv, Xm = best

    def res(x):
        p, _ = project(Rotation.from_rotvec(x[:3]).as_matrix(), np.exp(x[3]), C, Xm)
        return (p - uv).ravel()
    fit = least_squares(res, np.r_[Rotation.from_matrix(R).as_rotvec(), np.log(f)], loss="huber", f_scale=3.0)
    R, f = Rotation.from_rotvec(fit.x[:3]).as_matrix(), float(np.exp(fit.x[3]))
    p, _ = project(R, f, C, Xm)
    return R, f, q, float(np.median(np.linalg.norm(p - uv, axis=1))), n


def score_centre(C, samples):
    """Share of sample frames that fit within MAX_PX, and their median error."""
    ok, errs = 0, []
    for persons, players in samples:
        r = solve_frame(C, persons, players)
        if r is not None and r[3] <= MAX_PX:
            ok += 1; errs.append(r[3])
    return ok / max(len(samples), 1), (np.median(errs) if errs else np.inf)


def centre(view, sess):
    uids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ST, sess + "_*.npz")) if "_shuttle" not in p)
    rng = np.random.default_rng(0)
    samples = []
    for u in rng.choice(uids, min(40, len(uids)), replace=False):
        if not os.path.exists(os.path.join(ROOT, "outputs", "cctv_" + view, "pose", u + ".npz")):
            continue
        fr = [s for s in pairs_at(view, u) if s is not None]
        samples += [fr[i] for i in rng.choice(len(fr), min(6, len(fr)), replace=False)] if fr else []
    print(f"{view} {sess}: {len(samples)} sample frames", flush=True)
    # coarse grid beside the court (x beyond the sideline, y along the court, camera height)
    best = None
    for x in np.arange(8.0, 11.01, 0.5):
        for y in np.arange(2.0, 11.51, 0.5):
            for z in (0.8, 1.2, 1.6, 2.0, 2.6):
                for xs in (x, 6.1 - x):  # either side of the court
                    C = np.array([xs, y, z])
                    s, e = score_centre(C, samples[::3])
                    if best is None or (s, -e) > (best[1], -best[2]):
                        best = (C, s, e)
    print(f"  coarse: C {np.round(best[0], 2)} fits {100 * best[1]:.0f}% median {best[2]:.1f} px", flush=True)
    C0, cur = best[0], (best[1], best[2])
    sub = samples[::2]
    cur = score_centre(C0, sub)
    for step in (0.2, 0.08, 0.03):  # local refinement: move one axis at a time while it helps
        moved = True
        while moved:
            moved = False
            for ax in range(3):
                for sg in (-1, 1):
                    c = C0.copy(); c[ax] += sg * step
                    s = score_centre(c, sub)
                    if (s[0], -s[1]) > (cur[0], -cur[1]):
                        C0, cur, moved = c, s, True
        print(f"  step {step}: C {np.round(C0, 3)} fits {100 * cur[0]:.0f}% median {cur[1]:.1f} px", flush=True)
    s, e = score_centre(C0, samples)
    print(f"  refined: C {np.round(C0, 3)} fits {100 * s:.0f}% of frames, median {e:.1f} px", flush=True)
    old = json.load(open(os.path.join(ROOT, "outputs", "cctv", f"pcam_{view}_{sess}.json")))["C"]
    print(f"  (hand-clicked calibration had C {old}; distance {np.linalg.norm(C0 - np.array(old)) * 100:.0f} cm)")
    json.dump({"C": C0.tolist(), "fit_share": s, "median_px": e, "n_samples": len(samples)},
              open(os.path.join(ROOT, "outputs", "cctv", f"pcam_selfcal_{view}_{sess}.json"), "w"), indent=1)


def rally(view, uid):
    sess = uid.split("_")[0]
    C = np.array(json.load(open(os.path.join(ROOT, "outputs", "cctv", f"pcam_selfcal_{view}_{sess}.json")))["C"])
    P = pairs_at(view, uid)
    Tp = len(P)
    rvec, f, ok, px = np.zeros((Tp, 3)), np.full(Tp, np.nan), np.zeros(Tp, bool), np.full(Tp, np.nan)
    prev = None
    for k, s in enumerate(P):
        if s is None:
            continue
        r = solve_frame(C, s[0], s[1], prev)
        if r is None:
            continue
        R, ff, q, e, n = r
        px[k] = e
        if e <= MAX_PX:
            rvec[k], f[k], ok[k] = Rotation.from_matrix(R).as_rotvec(), ff, True
            prev = (R, ff)
    os.makedirs(os.path.join(ROOT, "outputs", "cctv_" + view, "selfcal"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "outputs", "cctv_" + view, "selfcal", uid + ".npz"), rvec=rvec, f=f, ok=ok, px=px, C=C)
    print(f"{view} {uid}: calibrated {ok.sum()}/{Tp} close-up frames, median {np.nanmedian(px[ok]) if ok.any() else np.nan:.1f} px", flush=True)


def check(view, uid):
    """Independent check on frames both calibrations have: project the court's line points with each and count how
    much lands on painted white lines (the player fit never saw the lines)."""
    from birdseye_v2.courtfit import line_mask, model_points
    a = np.load(os.path.join(ROOT, "outputs", "cctv_" + view, "selfcal", uid + ".npz"))
    b = np.load(os.path.join(ROOT, "outputs", "cctv_" + view, "pcam", "calib", uid + ".npz"))
    cap = cv2.VideoCapture(os.path.join(ROOT, "data", "cctv", "clips_" + view, uid + ".mp4"))
    pts = model_points()
    hits = {"self": [], "old": []}
    for k in np.where(a["ok"])[0][::5]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        okf, im = cap.read()
        if not okf:
            continue
        m = line_mask(im)
        if m.mean() < 0.002:  # no floor in view
            continue
        m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for name, R, f, C in (("self", Rotation.from_rotvec(a["rvec"][k]).as_matrix(), a["f"][k], a["C"]),
                              ("old", Rotation.from_rotvec(b["rvec"][k]).as_matrix(), b["f"][k], b["C"])):
            if not np.isfinite(f):
                continue
            p, z = project(R, f, C, pts)
            v = (z > 0) & (p[:, 0] >= 0) & (p[:, 0] < W_) & (p[:, 1] >= 0) & (p[:, 1] < H_)
            if v.sum() >= 20:
                q = p[v].astype(int)
                hits[name].append(m[q[:, 1], q[:, 0]].mean())
    for n_, h in hits.items():
        print(f"  {view} {uid} {n_}: court-line precision {np.median(h) if h else np.nan:.2f} over {len(h)} frames with floor")


if __name__ == "__main__":
    st, view = sys.argv[1], sys.argv[2]
    if st == "centre":
        centre(view, sys.argv[3])
    else:
        for u in sys.argv[3:]:
            {"rally": rally, "check": check}[st](view, u)
