"""YOLOv8x-pose at imgsz 1280 on the side-camera rally clips (same output format as birdseye_v2.players.save_pose).
usage: python src/detection/pose_side.py <clips dir> <out dir> <task index> <n tasks>"""
import os, sys
import numpy as np
from ultralytics import YOLO
src, out, ti, nt = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
model = YOLO(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "weights", "yolov8x-pose.pt"))
files = sorted(f for f in os.listdir(src) if f.endswith(".mp4"))[ti::nt]
for i, f in enumerate(files):
    dst = os.path.join(out, f[:-4] + ".npz")
    if os.path.exists(dst):
        continue
    fr = []
    for res in model.predict(os.path.join(src, f), imgsz=1280, conf=0.25, stream=True, verbose=False, classes=[0]):
        k = res.keypoints
        fr.append(np.zeros((0, 17, 3), np.float32) if k is None or k.data is None or len(k.data) == 0 else k.data.cpu().numpy().astype(np.float32))
    counts = np.array([len(k) for k in fr])
    flat = np.concatenate([k for k in fr if len(k)] or [np.zeros((0, 17, 3), np.float32)])
    np.savez_compressed(dst + ".tmp.npz", counts=counts, kp=flat); os.replace(dst + ".tmp.npz", dst)
    print(i, len(files), f, len(fr), flush=True)
print("DONE", flush=True)
