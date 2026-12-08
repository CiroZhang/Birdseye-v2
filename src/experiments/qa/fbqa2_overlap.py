"""Do any of the 48 FineBadminton-20K matches used for training questions also appear in FBBench under another id?
Looks at pictures, not ids: every FBBench clip (3 frames) against every training clip (3 frames), correlation of the
high-passed 128x72 grey picture (venue, boards, camera). For each match: the most similar FBBench clip -> a montage to judge by eye.
out  outputs/fbqa2/overlap.json, overlap.png"""
import glob, json, os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
cv2.setNumThreads(1)


def grab(p, n=3):
    c = cv2.VideoCapture(p)
    T, out = int(c.get(7)), []
    for f in np.linspace(0.2, 0.8, n):
        c.set(1, int(T * f))
        ok, im = c.read()
        if ok:
            g = cv2.cvtColor(cv2.resize(im, (128, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            g -= cv2.GaussianBlur(g, (0, 0), 6)
            g -= g.mean()
            out.append(((g / (np.linalg.norm(g) + 1e-6)).ravel(), cv2.resize(im, (384, 216))))
    return out


def load(ps):
    with ThreadPoolExecutor(10) as ex:
        R = list(ex.map(grab, ps))
    ids, X, I = [], [], []
    for p, r in zip(ps, R):
        for v, im in r:
            ids.append(os.path.basename(p)[:-4]); X.append(v); I.append(im)
    return ids, np.stack(X), I


tr = sorted(glob.glob(os.path.join(ROOT, "data", "fb20k", "clips", "*.mp4")))
by = {}
for p in tr:
    by.setdefault(os.path.basename(p).split("_")[0], []).append(p)
tr = [p for m in sorted(by) for p in by[m][:: max(1, len(by[m]) // 8)][:8]]      # up to 8 rallies per match
a, A, Ia = load(tr)
b, B, Ib = load(sorted(glob.glob(os.path.join(ROOT, "data", "fbbench", "hf_video_clips_qa", "*.mp4"))))
S, res = A @ B.T, []
for m in sorted(by):
    k = [i for i, u in enumerate(a) if u.split("_")[0] == m]
    s = S[k]
    i, j = np.unravel_index(s.argmax(), s.shape)
    res.append({"match": m, "corr": float(s.max()), "train": a[k[i]], "bench": b[j], "n_over_0.8": int((s.max(0) > 0.8).sum()), "ij": [int(k[i]), int(j)]})
res.sort(key=lambda r: -r["corr"])
json.dump(res, open(os.path.join(ROOT, "outputs", "fbqa2", "overlap.json"), "w"), indent=1)
print([(r["match"], round(r["corr"], 2), r["n_over_0.8"]) for r in res])
rows = []
for r in res[:12]:
    x = np.hstack([Ia[r["ij"][0]], np.full((216, 6, 3), 255, np.uint8), Ib[r["ij"][1]]])
    cv2.putText(x, f"{r['match']} vs {r['bench']} {r['corr']:.2f}", (8, 208), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
    rows.append(x)
cv2.imwrite(os.path.join(ROOT, "outputs", "fbqa2", "overlap.png"), np.vstack([np.hstack([rows[2 * i], np.full((216, 14, 3), 255, np.uint8), rows[2 * i + 1]]) for i in range(6)]))
