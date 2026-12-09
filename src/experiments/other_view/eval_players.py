"""DroneData player references and matching, shared by the cross-view scorer (src/experiments/other_view/xview_eval.py),
the student's DroneData evaluation (src/student/train_rallynet.py), src/detection/build_obs.py and the viewer export.

gt_players: CSV player{1..4}x/y (top-view px, top clock) -> floor (z = 0) via the calibrated top camera.
match_err: per frame, GT and predicted players matched one-to-one (Hungarian); a GT player left unmatched (or farther
than MAX_MATCH) counts as missed. Same matching idea as Birdseye v1's compute_doubles_final_error.py."""
import csv, os, sys

import numpy as np
from scipy.optimize import linear_sum_assignment

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
sys.path.insert(0, ROOT)

MAX_MATCH = 2.5  # m; a farther prediction is not this player


def gt_players(m, r, top):
    out = {}
    for row in csv.DictReader(open(os.path.join(ROOT, "data", "datacsv", m, r, "1.csv"))):
        pts = []
        for n in (1, 2, 3, 4):
            x, y = row.get(f"player{n}x", ""), row.get(f"player{n}y", "")
            if x in ("", None) or y in ("", None) or float(x) < 0 or float(y) < 0:
                continue
            pts.append(top.pixel_to_ground(np.array([[float(x), float(y)]]), z=0.0)[0][:2])
        if pts:
            out[int(row["frame"])] = np.array(pts)
    return out


def match_err(gt, pred):
    if not len(pred):
        return [None] * len(gt)
    C = np.linalg.norm(gt[:, None] - pred[None], axis=2)
    ri, ci = linear_sum_assignment(C)
    e = [None] * len(gt)
    for i, j in zip(ri, ci):
        if C[i, j] <= MAX_MATCH:
            e[i] = float(C[i, j])
    return e
