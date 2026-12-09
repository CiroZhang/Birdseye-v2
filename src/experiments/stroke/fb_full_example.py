"""Racket placement for broadcast reconstructions: a fixed 675 mm racket held in the VIMO hand, pointed at the YOLOv8x
COCO 'tennis racket' box (lifted at the hand's depth), carried across short gaps, forearm direction otherwise (as
tracks.py). Used by the stroke features (bfmd_stroke.add_racket) and the viewer export (src/visualization/export_viewer.py)."""
import os, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
sys.path.insert(0, ROOT)
from tracks import RACKET_HOLD, RACKET_LEN, SIGMA_RACKET, _fill, _smooth  # noqa: E402

WRIST, ELBOW, HAND = {"L": 20, "R": 21}, {"L": 18, "R": 19}, {"L": 22, "R": 23}  # SMPL-24
HEAD_R = 0.48  # m, grip to racket-head centre (675 mm racket, 290 mm head, grip 80 mm from the butt)
TIP_R = RACKET_LEN - 0.08  # m, grip to racket tip


def rackets(cam, J, boxes):
    """J: (T,24,3) VIMO world joints for one player. -> grip w (T,3), unit dir u (T,3), seen (T,) bool.
    cam: one Camera or one per frame (None = no court view: no racket box used)."""
    T = len(J)
    ok = np.isfinite(J[:, 0, 0])
    uv = np.full((T, 24, 2), np.nan)
    if isinstance(cam, list):
        cams = cam + [None] * (T - len(cam))
        ok &= np.array([c is not None for c in cams[:T]])
        for i in np.where(ok)[0]:
            uv[i] = cams[i].project(J[i])
    else:
        cams = [cam] * T
        uv[ok] = cam.project(J[ok].reshape(-1, 3)).reshape(-1, 24, 2)
    assign = []
    for i in range(min(T, len(boxes))):
        if not ok[i]:
            continue
        k = uv[i]
        x0, y0 = k.min(0); x1, y1 = k.max(0); w, h = x1 - x0, y1 - y0
        for bx0, by0, bx1, by1, conf in boxes[i]:
            c = np.array([(bx0 + bx1) / 2, (by0 + by1) / 2])
            if conf >= 0.25 and x0 - 0.6 * w <= c[0] <= x1 + 0.6 * w and y0 - 0.7 * h <= c[1] <= y1 + 0.1 * h:
                d = {s: np.linalg.norm(c - k[WRIST[s]]) for s in "LR"}
                assign.append((i, (bx0, by0, bx1, by1), min(d, key=d.get)))
    votes = [s for _, _, s in assign]
    hand = max("LR", key=votes.count) if votes else "R"
    wr = J[:, HAND[hand]]
    fore = J[:, WRIST[hand]] - J[:, ELBOW[hand]]
    fore /= np.linalg.norm(fore, axis=1, keepdims=True) + 1e-9
    # no racket seen: forearm direction, but a hanging arm still holds the head up -> at least 0.2 rise
    h = np.linalg.norm(fore[:, :2], axis=1, keepdims=True) + 1e-9
    low = fore[:, 2] < 0.2
    fore[low] = np.c_[fore[low, :2] / h[low] * np.sqrt(1 - 0.2 ** 2), np.full(low.sum(), 0.2)]
    u_det = np.full((T, 3), np.nan)
    for i, b, s in assign:
        if s != hand:
            continue
        # The box spans the whole racket, so its centre is mid-shaft, not the head: the tip is the box corner
        # farthest from the hand, on the camera ray through it, TIP_R from the hand. Of the two ray-sphere
        # solutions keep the one closer to the forearm direction (keeping the higher one tipped rackets toward
        # or away from the camera); if the ray misses the sphere, its closest point. Checked from the top
        # drone (tools/eval_racket.py, 6 test rallies): tip 0.52 -> 0.27 m, direction 40 -> 14 deg.
        corners = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]])
        hp = cams[i].project(wr[i][None])[0]
        tip = corners[np.argmax(np.linalg.norm(corners - hp, axis=1))]
        cc, d = cams[i].rays(tip[None])
        cc = np.ravel(cc)[:3]
        d = d[0] / np.linalg.norm(d[0])
        tc = np.dot(wr[i] - cc, d)
        disc = TIP_R ** 2 - np.sum((cc + tc * d - wr[i]) ** 2)
        if disc <= 0 and np.sqrt(-disc + TIP_R ** 2) > 1.0:  # box ray passes > 1 m from the hand: not this racket
            continue
        tips = [cc + (tc + s * np.sqrt(disc)) * d for s in (-1, 1)] if disc > 0 else [cc + tc * d]
        vs = [(t - wr[i]) / (np.linalg.norm(t - wr[i]) + 1e-9) for t in tips]
        u_det[i] = max(vs, key=lambda v: v @ fore[i])
    seen = np.isfinite(u_det).all(1)
    u = _fill(np.arange(T), u_det, max_gap=2 * RACKET_HOLD)
    near = np.zeros(T, bool)
    for i in np.where(seen)[0]:
        near[max(0, i - RACKET_HOLD):i + RACKET_HOLD + 1] = True
    u[~near] = fore[~near]
    u = np.nan_to_num(u)
    u = _smooth(u, SIGMA_RACKET)
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
    return wr, u, near, hand
