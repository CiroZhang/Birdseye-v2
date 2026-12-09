"""Display helpers shared by the viewer exporters (src/visualization/export_viewer3d.py,
src/visualization/export_teacher_tp_viewer.py): a racket face that turns with the swing, and a two-bone arm solve."""
import os, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
sys.path.insert(0, ROOT)
import rallynet as RN  # noqa: E402


def face_normals(w, u, full_speed=3.0):
    """Racket-face normal per frame, turning continuously: a swung racket moves face-first, so the head's velocity
    across the shaft says where the face points, trusted in proportion to the swing's speed (full at full_speed m/s)
    and otherwise carried along; filtered forward in time, sign-aligned (a face has two sides), always
    across the current shaft. Before the first swing it keeps the first swing's face."""
    T = len(u)
    head = np.nan_to_num(w + RN.GRIP_TO_HEAD * u)
    v = np.gradient(head, axis=0) * 30.0
    vp = v - np.sum(v * u, 1, keepdims=True) * u
    sp = np.linalg.norm(vp, axis=1)
    a = np.clip(sp / full_speed, 0, 1) ** 2 * 0.5
    d = vp / (sp[:, None] + 1e-9)
    ok = np.isfinite(u).all(1)

    def run(order):
        n, out = None, np.full((T, 3), np.nan)
        for i in order:
            if not ok[i]:
                continue
            if n is None:
                if a[i] < 0.1:
                    continue
                n = d[i]
            di = d[i] if d[i] @ n >= 0 else -d[i]
            m = (1 - a[i]) * n + a[i] * di
            m = m - (m @ u[i]) * u[i]
            if np.linalg.norm(m) > 1e-6:
                n = m / np.linalg.norm(m)
            out[i] = n
        return out
    f = run(range(T))
    b = run(range(T - 1, -1, -1))  # before the first swing: the first swing's face, carried back
    return np.where(np.isfinite(f), f, b)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _two_bone(sh, el0, target, a, b):
    """Elbow and wrist reaching from the shoulder towards target with bone lengths a, b; the elbow bends the way it
    already did (el0 is the pole). Out of reach: the arm straightens towards the target."""
    v = target - sh
    D = np.clip(np.linalg.norm(v), abs(a - b) + 1e-3, a + b - 1e-3)
    e = _unit(v)
    pole = (el0 - sh) - ((el0 - sh) @ e) * e
    if np.linalg.norm(pole) < 1e-4:
        pole = np.array([0, 0, -1.0]) - e[2] * e
    pole = _unit(pole)
    x = (a * a + D * D - b * b) / (2 * D)
    el = sh + x * e + np.sqrt(max(a * a - x * x, 0.0)) * pole
    return el, sh + D * e
