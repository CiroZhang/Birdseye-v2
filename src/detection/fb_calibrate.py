"""Court surface mask for broadcast frames (the fallback person filter of src/detection/fb_vimo.py when a clip has
no trusted calibration). What is left of the original line-model calibration, superseded by BirdsCourt
(src/detection/fb_birdscourt.py)."""
import os

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]


def court_region(img):
    """The court surface: convex hull of all large court-coloured (green) regions -- the net splits the
    court in two and the far half is often darker -- widened a little so the outer lines are inside.
    Keeps ad boards / banners / scoreboards out of the line search and off-court people out of play."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (35, 40, 35), (95, 255, 255))
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(g)
    if n < 2:
        return np.full(g.shape, 255, np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.where(areas >= 0.1 * areas.max())[0]
    pts = np.concatenate([np.stack(np.nonzero(lab == k)[::-1], 1)[::7] for k in keep]).astype(np.int32)
    out = np.zeros(g.shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(pts), 255)
    return cv2.dilate(out, np.ones((15, 15), np.uint8))
