"""Broadcast and other rally clips: 2D shuttle + people detections, and native 25 fps frame indices.

detect  per clip of the FB_SET clip set: TrackNetV3 shuttle track (refined to the blur centroid, detection.shuttle)
        and YOLOv8x-pose people. FB_SET=bench (FBBench clips, default) | train (FineBadminton-20K rally clips,
        src/ingest/finebadminton20k.py) | bfmd (BFMD singles rallies) | cctv | cctv_side | cctv_p1 | cctv_p2
        (src/ingest/cctv_rallies.py TV / side / player-camera views). Env: POSE_ONLY=1 (people only, at POSE_IMGSZ,
        default 768), SHUTTLE_ONLY=1 (shuttle only), POSE_DIR (default pose). Skips finished clips.
        -> outputs/<set>/tracknet/<uid>.csv, outputs/<set>/refined/<uid>.json, outputs/<set>/<POSE_DIR>/<uid>.npz
        (<set> = fb for bench, fb20k for train, else the FB_SET name)

Library (for the back-view tools on broadcast footage, FineBadminton / FBBench 1280x720): FBBench clips were padded
to 30 fps by repeating every 6th frame; native_frames detects and drops those repeats so that frame k is time k/25 s
again (FPS). Pixel thresholds of the back-view pipeline were tuned on 4K drone video where the court spans a similar
fraction of the frame, so 720p coordinates are scaled by SCALE.

usage: python src/detection/broadcast.py detect [uid ...]   (env FB_SET; no uid = every downloaded clip)
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# ---- shuttle + pose detection on a clip set -------------------------------------------------
def detect_set(uids):
    """FB_SET clips -> TrackNet csv, refined shuttle json, pose npz (env POSE_ONLY, SHUTTLE_ONLY, POSE_IMGSZ, POSE_DIR)."""
    import torch

    torch.backends.cudnn.allow_tf32 = False  # lazy-JIT stall on the RTX 5080 (see NOTES.md)
    torch.backends.cuda.matmul.allow_tf32 = True
    from ultralytics import YOLO
    from detection.people import run_pose, save_pose
    from detection.shuttle import detect, load_model, read_small_frames, refine_track, write_csv

    # FB_SET=bench (FBBench clips), train (FineBadminton-20K rally clips, src/ingest/finebadminton20k.py) or bfmd (BFMD singles rallies)
    FB_SET = os.environ.get("FB_SET", "bench")
    CLIPS = os.path.join(ROOT, "data", *{"bench": ("fbbench", "hf_video_clips_qa"), "train": ("fb20k", "clips"),
                                         "bfmd": ("bfmd", "clips"), "cctv": ("cctv", "clips"),
                                         "cctv_side": ("cctv", "clips_side"), "cctv_p1": ("cctv", "clips_p1"),
                                         "cctv_p2": ("cctv", "clips_p2")}[FB_SET])  # bfmd: BFMD singles rally clips; cctv(_side): src/ingest/cctv_rallies.py TV / side views
    OUT = os.path.join(ROOT, "outputs", {"bench": "fb", "train": "fb20k", "bfmd": "bfmd", "cctv": "cctv", "cctv_side": "cctv_side",
                                 "cctv_p1": "cctv_p1", "cctv_p2": "cctv_p2"}[FB_SET])  # cctv_p1/p2: the two player (PTZ) cameras

    tn = load_model()
    POSE_IMGSZ = int(os.environ.get("POSE_IMGSZ", "768"))  # 1280 finds the far broadcast player in 94% of frames vs 72%
    pose = YOLO(os.path.join(ROOT, "third_party", "weights", "yolov8x-pose.pt"))
    uids = uids or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CLIPS, "*.mp4")))
    for uid in uids:
        src = os.path.join(CLIPS, uid + ".mp4")
        dst_t, dst_r, dst_p = (os.path.join(OUT, "tracknet", uid + ".csv"), os.path.join(OUT, "refined", uid + ".json"),
                               os.path.join(OUT, os.environ.get("POSE_DIR", "pose"), uid + ".npz"))
        pose_only = os.environ.get("POSE_ONLY") == "1"  # VIMO only needs player boxes
        shuttle_only = os.environ.get("SHUTTLE_ONLY") == "1"  # poses already made (e.g. POSE_ONLY at 1280)
        if os.path.exists(dst_r) if shuttle_only else os.path.exists(dst_p) and (pose_only or os.path.exists(dst_r)):
            continue
        t0 = time.time()
        try:
            if pose_only:
                save_pose(run_pose(src, pose, imgsz=POSE_IMGSZ), dst_p)
                print(f"{uid} pose {time.time() - t0:.1f}s", flush=True)
                continue
            frames, full = read_small_frames(src)
            rows = detect(tn, frames, full)
            write_csv(rows, dst_t)
            vis = [r for r in rows if int(r[1]) == 1]
            idx = np.array([r[0] for r in vis], int)
            px, ok, _ = refine_track(src, (idx, np.array([[r[2], r[3]] for r in vis], float).reshape(-1, 2)))
            os.makedirs(os.path.dirname(dst_r), exist_ok=True)
            json.dump({"frames": idx[ok].tolist(), "px": np.round(px[ok], 2).tolist(), "n_det": int(len(idx))}, open(dst_r, "w"))
            if not shuttle_only:
                save_pose(run_pose(src, pose, imgsz=768), dst_p)
        except Exception as e:
            print("FAILED", uid, repr(e), flush=True)
            continue
        print(f"{uid} {len(rows)}f {time.time() - t0:.1f}s", flush=True)


# ---- native 25 fps frames of 30 fps-padded broadcast clips ---------------------------------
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


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else (None, [])
    if cmd == "detect":
        detect_set(args)
    else:
        sys.exit(__doc__)
