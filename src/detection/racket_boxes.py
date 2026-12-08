"""YOLOv8x COCO 'tennis racket' boxes at imgsz 1280, conf 0.15 (same output as src/detection/bfmd_racket.py).
usage: python src/detection/racket_boxes.py <clips dir> <out dir> <uids file> <task index> <n tasks>"""
import os, sys
import numpy as np
from ultralytics import YOLO
src, out, uf, ti, nt = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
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
