"""Shuttle detection: TrackNetV3 (pretrained, third_party/TrackNetV3) with lean GPU inference, plus sub-pixel refinement.

TrackNet: same model, input format (median background + 8 RGB frames at 512x288, /255) and positional temporal
ensemble as the official predict.py, but everything after decoding stays on the GPU (the official script spends minutes
per 4K clip in CPU-side resizing). InpaintNet is deliberately NOT used: on frames with no detection it emits the same
canned trajectory for every video. Output per frame: visibility, x, y (full-res px, centre of the largest >0.5 heatmap
blob, as in TrackNetV3) and conf = ensembled heatmap peak.

Refinement (refine_track): TrackNet runs at 512x288; on 4K drone footage its peak lands anywhere along the shuttle's
motion-blur streak (front on one frame, tail on the next), up to ~0.2 m of jitter. Each detection is replaced by the
centroid of the moving bright blob around it (|frame - median background|): the mid-exposure position, a consistent
time reference for both cameras.

usage: python src/detection/shuttle.py dronedata [BD12 BD13/Rally-4 ...]   (no match = every downloaded match)
       -> outputs/tracknet/<match>/<rally>/{top,back}.csv  (Frame,Visibility,X,Y,Conf; 4K px)
"""
import math
import os
import sys
import cv2
import numpy as np
import torch
import glob, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# ---- TrackNetV3 inference -------------------------------------------------------------------------------
TN = os.path.join(ROOT, "third_party", "TrackNetV3")
W, H, SEQ = 512, 288, 8

torch.backends.cudnn.allow_tf32 = False  # avoids a ~40s lazy cuDNN JIT stall on this GPU


def load_model(device="cuda"):
    sys.path.insert(0, TN)
    from model import TrackNet  # noqa: E402

    ck = torch.load(os.path.join(TN, "ckpts", "TrackNet_best.pt"), map_location=device)
    p = ck["param_dict"]
    assert p["bg_mode"] == "concat" and p["seq_len"] == SEQ
    m = TrackNet(in_dim=(SEQ + 1) * 3, out_dim=SEQ).to(device).eval()
    m.load_state_dict(ck["model"])
    return m


def _ensemble_weight():
    w = torch.ones(SEQ)
    for i in range(math.ceil(SEQ / 2)):
        w[i] = i + 1
        w[SEQ - i - 1] = i + 1
    return w / w.sum()


def read_small_frames(path):
    cap = cv2.VideoCapture(path)
    full = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    return np.stack(frames), full


@torch.no_grad()
def detect(model, frames_rgb, full_size, batch=16, device="cuda", chunk=1500):
    n = len(frames_rgb)
    if n > chunk:  # whole clip on the GPU is ~1.8 MB/frame (+0.6 for heatmaps); long FBBench clips spill past 16 GB
        out = []
        for a in range(0, n, chunk):
            lo, hi = max(a - SEQ, 0), min(a + chunk + SEQ, n)  # SEQ frames of context on each side
            rows = detect(model, frames_rgb[lo:hi], full_size, batch, device, chunk=hi - lo)
            out += [(f + lo, *r) for f, *r in rows if a <= f + lo < a + chunk]
        return out
    x =torch.from_numpy(np.ascontiguousarray(frames_rgb)).to(device).permute(0, 3, 1, 2).float() / 255.0
    median = x.median(0).values  # (3,H,W)
    starts = list(range(0, max(n - SEQ + 1, 1)))
    acc = torch.zeros(n, H, W, device=device)
    wsum = torch.zeros(n, device=device)
    wt = _ensemble_weight().to(device)
    for b0 in range(0, len(starts), batch):
        ss = starts[b0:b0 + batch]
        idx = torch.tensor([[min(s + k, n - 1) for k in range(SEQ)] for s in ss], device=device)
        inp = torch.cat([median.expand(len(ss), 3, H, W), x[idx].reshape(len(ss), SEQ * 3, H, W)], 1)
        y = model(inp)  # (B,SEQ,H,W) sigmoid heatmaps
        for j, s in enumerate(ss):
            for k in range(SEQ):
                f = s + k
                if f < n:
                    acc[f] += wt[k] * y[j, k]
                    wsum[f] += wt[k]
    heat = (acc / wsum.clamp(min=1e-6)[:, None, None]).cpu().numpy()
    sx, sy = full_size[0] / W, full_size[1] / H
    out = []
    for f in range(n):
        hm = heat[f]
        conf = float(hm.max())
        mask = (hm > 0.5).astype(np.uint8)
        if mask.any():
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            x0, y0, w0, h0 = max((cv2.boundingRect(c) for c in cnts), key=lambda r: r[2] * r[3])
            out.append((f, 1, (x0 + w0 / 2) * sx, (y0 + h0 / 2) * sy, conf))
        else:
            out.append((f, 0, 0.0, 0.0, conf))
    return out


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("Frame,Visibility,X,Y,Conf\n")
        for f, v, x, y, c in rows:
            fh.write(f"{f},{v},{x:.1f},{y:.1f},{c:.3f}\n")


# ---- sub-pixel refinement -------------------------------------------------------------------------------
def _background(path, n=25):
    """Median of n frames spread over the clip (seeking; never holds the whole 4K clip)."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fr = []
    for i in np.linspace(0, max(total - 2, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = cap.read()
        if ok:
            fr.append(im)
    return np.median(np.stack(fr), 0).astype(np.int16)


def refine_track(video_path, track, radius=60, diff_thr=40, min_area=6, max_area=4000):
    """track: (frame_idx (N,), px (N,2)). Streams the video once.
    Returns (px_refined (N,2), ok (N,) bool, area (N,)). ok=False when no plausible bright
    moving blob is near the detection (TrackNet point kept; callers treat it as unreliable)."""
    idx, px = track
    out, ok, areas = px.copy(), np.zeros(len(idx), bool), np.zeros(len(idx))
    if len(idx) == 0:
        return out, ok, areas
    bg = _background(video_path)
    h, w = bg.shape[:2]
    want = {int(f): k for k, f in enumerate(idx)}
    cap = cv2.VideoCapture(video_path)
    f = -1
    while True:
        ok_read, frame = cap.read()
        if not ok_read:
            break
        f += 1
        k = want.get(f)
        if k is None:
            continue
        x, y = px[k]
        x0, x1 = int(max(0, x - radius)), int(min(w, x + radius))
        y0, y1 = int(max(0, y - radius)), int(min(h, y + radius))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        crop = frame[y0:y1, x0:x1].astype(np.int16)
        diff = np.abs(crop - bg[y0:y1, x0:x1]).sum(2)
        bright = crop.min(2) > 120  # shuttle is white: bright and unsaturated
        m = ((diff > diff_thr) & bright).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
        best, bestd = None, 1e9
        for j in range(1, n):
            if not (min_area <= stats[j, cv2.CC_STAT_AREA] <= max_area):
                continue
            d = np.hypot(cent[j, 0] + x0 - x, cent[j, 1] + y0 - y)
            if d < bestd:
                best, bestd = j, d
        if best is not None and bestd < radius * 0.8:
            ys, xs = np.nonzero(lab == best)
            wgt = diff[ys, xs].astype(float)  # difference-weighted, blur-centred sub-pixel estimate
            out[k] = (x0 + (xs * wgt).sum() / wgt.sum(), y0 + (ys * wgt).sum() / wgt.sum())
            ok[k] = True
            areas[k] = stats[best, cv2.CC_STAT_AREA]
    return out, ok, areas


# ---- DroneData runner ----------------------------------------------------------------------------------------------
VIDEOS = os.path.join(ROOT, "data", "videos")
VIEWS = {"1.mp4": "top", "(1).mp4": "back"}


def run_dronedata(targets):
    """Every view of every rally of the given matches (or Match/Rally-N) -> outputs/tracknet/<match>/<rally>/<view>.csv."""
    out = os.path.join(ROOT, "outputs", "tracknet")
    model = load_model()
    for target in targets or sorted(os.listdir(VIDEOS)):
        pattern = target if "/" in target else target + "/Rally-*"
        for rally_dir in sorted(glob.glob(os.path.join(VIDEOS, pattern))):
            m, rally = os.path.basename(os.path.dirname(rally_dir)), os.path.basename(rally_dir)
            for vname, view in VIEWS.items():
                src = os.path.join(rally_dir, vname)
                dst = os.path.join(out, m, rally, f"{view}.csv")
                if not os.path.exists(src) or os.path.exists(dst):
                    continue
                t0 = time.time()
                try:
                    frames, full = read_small_frames(src)
                    rows = detect(model, frames, full)
                except Exception as e:  # corrupt / partial download
                    print("FAILED", src, e, flush=True)
                    continue
                write_csv(rows, dst)
                print(f"{m}/{rally}/{view} {len(rows)}f {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["dronedata"]:
        run_dronedata(sys.argv[2:])
    else:
        sys.exit(__doc__)
