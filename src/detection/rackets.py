"""Rackets: YOLOv8x COCO 'tennis racket' (class 38) boxes on rally clips.

Every output is an .npz with counts (boxes per frame) + boxes (N,5: xyxy, conf); load with people.load_rackets.

usage: python src/detection/rackets.py dronedata BD12 BD13/Rally-4 ...
         every back-view "(1).mp4" frame, imgsz 1920, conf 0.15 -> outputs/racket/<match>/<rally>.npz
       python src/detection/rackets.py dronedata_top BD15/Rally-39 ...   (env IMGSZ=1920; every 6th frame, on the CPU)
         TOP drone view "1.mp4" -- an independent check of the back-view 3D rackets (tools/eval_racket.py); the
         top view is never used by the pipeline -> outputs/racket_top/<match>/<rally>.npz (+ frames: top-clock
         frame idx; boxes in 4K px)
       python src/detection/rackets.py set [uid ...]   (env FB_SET=bfmd|bench|cctv|cctv_p1|cctv_p2|cctv_side, IMGSZ=1280)
         every frame of the FB_SET rally clips (clip frame i = 30 fps rally frame i); skips finished clips
         -> outputs/<set>/racket/<uid>.npz
       python src/detection/rackets.py clips <clips dir> <out dir> <uids file> <task index> <n tasks>
         imgsz 1280, conf 0.15 on every n-th uid of the file -> <out dir>/<uid>.npz (written atomically)
"""
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# ---- DroneData back view --------------------------------------------------------------------
def rackets_dronedata(targets):
    import torch

    torch.backends.cudnn.allow_tf32 = False
    from ultralytics import YOLO

    VIDEOS = os.path.join(ROOT, "data", "videos")
    OUT = os.path.join(ROOT, "outputs", "racket")
    model = YOLO(os.path.join(ROOT, "third_party", "weights", "yolov8x.pt"))
    for target in targets:
        pattern = target if "/" in target else target + "/Rally-*"
        for rd in sorted(glob.glob(os.path.join(VIDEOS, pattern))):
            m, r = os.path.basename(os.path.dirname(rd)), os.path.basename(rd)
            dst = os.path.join(OUT, m, r + ".npz")
            if os.path.exists(dst):
                continue
            t0 = time.time()
            counts, boxes = [], []
            for res in model.predict(os.path.join(rd, "(1).mp4"), imgsz=1920, conf=0.15, classes=[38], stream=True, verbose=False):
                b = res.boxes
                arr = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()] if len(b) else np.zeros((0, 5))
                counts.append(len(arr))
                boxes.append(arr)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            np.savez_compressed(dst, counts=np.array(counts), boxes=np.concatenate(boxes) if boxes else np.zeros((0, 5)))
            print(f"{m}/{r} {time.time() - t0:.1f}s", flush=True)


# ---- DroneData top view (independent check) -------------------------------------------------
def rackets_dronedata_top(rallies):
    import cv2
    from ultralytics import YOLO

    STEP = 6
    DEVICE = "cpu"
    IMGSZ = int(os.environ.get("IMGSZ", "1920"))
    model = YOLO(os.path.join(ROOT, "third_party", "weights", "yolov8x.pt"))
    for mr in rallies:
        m, r = mr.split("/")
        dst = os.path.join(ROOT, "outputs", "racket_top", m, r + ".npz")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        cap = cv2.VideoCapture(os.path.join(ROOT, "data", "videos", m, r, "1.mp4"))
        frames, counts, boxes, i = [], [], [], 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % STEP == 0:
                img = cap.retrieve()[1]
                b = model.predict(img, imgsz=IMGSZ, conf=0.15, classes=[38], device=DEVICE, verbose=False)[0].boxes
                arr = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()] if len(b) else np.zeros((0, 5))
                frames.append(i); counts.append(len(arr)); boxes.append(arr)
            i += 1
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez_compressed(dst, frames=np.array(frames), counts=np.array(counts),
                            boxes=np.concatenate(boxes) if boxes else np.zeros((0, 5)))
        print(f"{mr} {len(frames)} frames, {np.mean(counts):.1f} boxes/frame, {time.time() - t0:.0f}s", flush=True)


# ---- FB_SET rally clips (BFMD, FBBench, CCTV) -----------------------------------------------
def rackets_set(uids):
    import torch

    torch.backends.cudnn.allow_tf32 = False  # lazy-JIT stall on the RTX 5080 (see NOTES.md)
    from ultralytics import YOLO

    FB_SET = os.environ.get("FB_SET", "bfmd")  # bench: FBBench clips (as broadcast.py detect)
    CLIPS = os.path.join(ROOT, "data", *{"bfmd": ("bfmd", "clips"), "bench": ("fbbench", "hf_video_clips_qa"), "cctv": ("cctv", "clips"),
                                        "cctv_p1": ("cctv", "clips_p1"), "cctv_p2": ("cctv", "clips_p2"), "cctv_side": ("cctv", "clips_side")}[FB_SET])
    OUT = os.path.join(ROOT, "outputs", {"bfmd": "bfmd", "bench": "fb", "cctv": "cctv", "cctv_p1": "cctv_p1", "cctv_p2": "cctv_p2", "cctv_side": "cctv_side"}[FB_SET], "racket")
    IMGSZ = int(os.environ.get("IMGSZ", "1280"))
    model = YOLO(os.path.join(ROOT, "third_party", "weights", "yolov8x.pt"))
    uids = uids or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CLIPS, "*.mp4")))
    os.makedirs(OUT, exist_ok=True)
    for uid in uids:
        dst = os.path.join(OUT, uid + ".npz")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        counts, boxes = [], []
        try:
            for res in model.predict(os.path.join(CLIPS, uid + ".mp4"), imgsz=IMGSZ, conf=0.15, classes=[38], stream=True, verbose=False):
                b = res.boxes
                arr = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()] if len(b) else np.zeros((0, 5))
                counts.append(len(arr))
                boxes.append(arr)
        except Exception as e:
            print("FAILED", uid, repr(e), flush=True)
            continue
        np.savez_compressed(dst, counts=np.array(counts), boxes=np.concatenate(boxes) if boxes else np.zeros((0, 5)))
        print(f"{uid} {len(counts)}f {np.mean(np.array(counts) > 0):.2f} {time.time() - t0:.1f}s", flush=True)


# ---- any folder of clips, split into tasks --------------------------------------------------
def rackets_clips(src, out, uf, ti, nt):
    from ultralytics import YOLO

    os.makedirs(out, exist_ok=True)
    model = YOLO(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "weights", "yolov8x.pt"))
    uids = open(uf).read().split()[ti::nt]
    for i, u in enumerate(uids):
        dst = os.path.join(out, u + ".npz"); p = os.path.join(src, u + ".mp4")
        if os.path.exists(dst) or not os.path.exists(p):
            continue
        counts, boxes = [], []
        for res in model.predict(p, imgsz=1280, conf=0.15, classes=[38], stream=True, verbose=False):
            b = res.boxes
            arr = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()] if len(b) else np.zeros((0, 5))
            counts.append(len(arr)); boxes.append(arr)
        np.savez_compressed(dst + ".tmp.npz", counts=np.array(counts), boxes=np.concatenate(boxes) if boxes else np.zeros((0, 5)))
        os.replace(dst + ".tmp.npz", dst)
        print(i, len(uids), u, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else (None, [])
    if cmd == "dronedata":
        rackets_dronedata(args)
    elif cmd == "dronedata_top":
        rackets_dronedata_top(args)
    elif cmd == "set":
        rackets_set(args)
    elif cmd == "clips":
        rackets_clips(args[0], args[1], args[2], int(args[3]), int(args[4]))
    else:
        sys.exit(__doc__)
