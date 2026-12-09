"""The teacher's input: every camera's shuttle detections of one CCTV rally on the TV frame clock (Views), solved by
src/teacher/teacher_dense.py (training-time only; the student never runs this).
"""
import numpy as np

import shuttle3d as S3


class Views:
    """Detections of every camera on the TV frame clock: cams[j], frames[j] (float), px[j] (n,2)."""

    def __init__(self, cams, frames, px, foot=None, C=None, rk_dir=None, rk_conf=None):
        self.cams = cams
        self.foot, self.C, self.rk_dir, self.rk_conf = foot, C, rk_dir, rk_conf  # TV-frame player context (rally_obs)
        self.fps = S3.FPS
        self.frames = [np.asarray(f, float) for f in frames]
        self.px = [np.asarray(p, float).reshape(-1, 2) for p in px]
