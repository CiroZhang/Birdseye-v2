"""Broadcast footage (FineBadminton / FBBench, 1280x720) for the back-view tools: native 25 fps frame indices.

FBBench clips were padded to 30 fps by repeating every 6th frame; those repeats are detected and dropped so that frame
k is time k/25 s again (native_frames). Pixel thresholds of the back-view pipeline were tuned on 4K drone video where
the court spans a similar fraction of the frame, so 720p coordinates are scaled by SCALE."""
import json, os

import cv2
import numpy as np

SCALE = 3.0
FPS = 25.0


def native_frames(video_path, cache=None):
    """Indices of the frames that are not repeats of the previous frame."""
    if cache and os.path.exists(cache):
        return np.array(json.load(open(cache)), int)
    cap = cv2.VideoCapture(video_path)
    prev, d = None, []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(im, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        d.append(np.inf if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    d = np.array(d)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps < 27:  # already native
        keep = np.arange(len(d))
    else:  # one repeat per 6 frames: in each run of 6, drop the frame most similar to its predecessor
        keep = []
        for s in range(0, len(d), 6):
            blk = np.arange(s, min(s + 6, len(d)))
            drop = blk[np.argmin(d[blk])] if len(blk) == 6 else None
            keep += [i for i in blk if i != drop]
        keep = np.array(keep, int)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(keep.tolist(), open(cache, "w"))
    return keep


def native_index(keep, frame):
    """Source frame number -> index in the native (repeat-free) sequence."""
    return int(np.clip(np.searchsorted(keep, frame), 0, len(keep) - 1))
