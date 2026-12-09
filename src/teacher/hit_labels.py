"""Self-training labels for the video hit model (rounds 2 and 3 of the four labelling rounds in scripts/02_teacher.sh).

Round 2: positives = physics-verified teacher hits PLUS confident peaks of the sound+vision hit model
(src/teacher/hit_audio.py AH_MODE=av, prob >= thr, >= 4 frames from any positive); negatives = confident mid-flight
frames > 8 frames from every positive. Side is kept only for verified hits (-1 = unknown for the new ones).

Round 3: positives = physics-verified teacher hits, plus peaks where the round-2 video model and the sound+vision model
agree (video >= V_HI, or video >= V_MID with a sound+vision peak >= F_MID within 3 frames), >= 4 frames from each other.
Negatives: confident mid-flight frames as before, plus frames where BOTH models are sure there is no hit (video and
sound+vision < LO for +-3 frames) anywhere in the clip -- pre-serve, after the point, between shots -- > 8 frames from
every positive. Side: verified hits keep the teacher's side; new ones take the round-2 video side when it is sure.

usage: python src/teacher/hit_labels.py round2 [thr]                              (thr default 0.9)
       -> outputs/cctv/hitclips/labels2.json   (from outputs/cctv/hitclips/labels.json)
       python src/teacher/hit_labels.py round3 <round-2 per-frame probs dir>
       -> outputs/cctv/hitclips/labels3.json   (from outputs/cctv/hitclips/labels.json)
"""
import json, os, sys
import importlib.util
import numpy as np, torch
from scipy.signal import find_peaks

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# ---- Round 2: teacher hits + confident sound+vision peaks ----------------------------------------------------
def round2(thr=0.9):
    THR = thr
    os.environ["AH_MODE"] = "av"
    spec = importlib.util.spec_from_file_location("ah", os.path.join(ROOT, "src", "teacher", "hit_audio.py"))
    AH = importlib.util.module_from_spec(spec); spec.loader.exec_module(AH)
    net = AH.Net().to(AH.DEV); net.load_state_dict(torch.load(os.path.join(AH.OUT, "model.pt"))); net.eval()
    lab = json.load(open(os.path.join(ROOT, "outputs", "cctv", "hitclips", "labels.json")))
    added = 0
    for i, (u, d) in enumerate(lab.items()):
        if "error" in d:
            continue
        try:
            p = AH.prob(net, AH.feats(u))
        except Exception as e:
            print(u, "skip", e); continue
        pk = find_peaks(np.convolve(p, np.ones(5) / 5, "same"), height=THR, distance=int(0.2 * AH.AF))[0] / AH.AF * 25
        have = [h for h, _ in d["pos"]]
        new = [float(f) for f in pk if f < d["n"] and all(abs(f - h) >= 4 for h in have)]
        d["pos"] = d["pos"] + [[f, -1] for f in new]; added += len(new)
        allp = np.array([h for h, _ in d["pos"]]) if d["pos"] else np.zeros(0)
        d["neg"] = [c for c in d["neg"] if not len(allp) or np.abs(allp - c).min() > 8]
        if i % 200 == 0:
            print(i, u, "added", len(new), flush=True)
    json.dump(lab, open(os.path.join(ROOT, "outputs", "cctv", "hitclips", "labels2.json"), "w"))
    print("DONE added", added, "positives; total", sum(len(d.get("pos", [])) for d in lab.values()))


# ---- Round 3: round-2 video model and sound+vision model agree ----------------------------------------------
V_HI, V_MID, F_MID, LO = 0.85, 0.5, 0.5, 0.1


def round3(probs_dir):
    vdir = probs_dir
    os.environ["AH_MODE"] = "av"
    spec = importlib.util.spec_from_file_location("ah", os.path.join(ROOT, "src", "teacher", "hit_audio.py"))
    AH = importlib.util.module_from_spec(spec); spec.loader.exec_module(AH)
    net = AH.Net().to(AH.DEV); net.load_state_dict(torch.load(os.path.join(AH.OUT, "model.pt"))); net.eval()
    lab = json.load(open(os.path.join(ROOT, "outputs", "cctv", "hitclips", "labels.json")))
    rng = np.random.default_rng(3); n_new = n_neg = 0
    for i, (u, d) in enumerate(lab.items()):
        vp = os.path.join(vdir, u + ".npz")
        if "error" in d or not os.path.exists(vp):
            continue
        z = np.load(vp); vh = np.convolve(z["hit"], [.25, .5, .25], "same"); far = z["far"]; n = len(vh)
        pa = AH.prob(net, AH.feats(u))                       # 200 Hz -> per TV frame max
        fh = np.array([pa[f * 8:(f + 1) * 8].max() if f * 8 < len(pa) else 0.0 for f in range(n)])
        pos = [list(p) for p in d["pos"]]
        have = [h for h, _ in pos]
        for f in find_peaks(vh, height=V_MID, distance=5)[0]:
            a, b = max(0, f - 3), min(n, f + 4)
            if vh[f] >= V_HI or fh[a:b].max() >= F_MID:
                if all(abs(f - h) >= 4 for h in have):
                    side = 1 if far[f] > 0.9 else 0 if far[f] < 0.1 else -1
                    pos.append([float(f), side]); have.append(float(f)); n_new += 1
        allp = np.array(have) if have else np.zeros(0)
        far_from = lambda c: not len(allp) or np.abs(allp - c).min() > 8
        neg = [c for c in d["neg"] if far_from(c)]
        quiet = [c for c in range(3, n - 3) if vh[c - 3:c + 4].max() < LO and fh[c - 3:c + 4].max() < LO and far_from(c)]
        extra = list(rng.choice(quiet, size=min(20, len(quiet)), replace=False)) if quiet else []
        d["pos"] = pos; d["neg"] = sorted(set(neg) | {int(c) for c in extra}); n_neg += len(extra)
        if i % 200 == 0:
            print(i, u, "pos", len(pos), "neg", len(d["neg"]), flush=True)
    json.dump(lab, open(os.path.join(ROOT, "outputs", "cctv", "hitclips", "labels3.json"), "w"))
    print("DONE new positives", n_new, "quiet negatives", n_neg, "total positives", sum(len(d.get("pos", [])) for d in lab.values()))


if __name__ == "__main__":
    cmd, args = sys.argv[1:2], sys.argv[2:]
    if cmd == ["round2"]:
        round2(float(args[0]) if len(args) > 0 else 0.9)
    elif cmd == ["round3"] and args:
        round3(args[0])
    else:
        sys.exit(__doc__)
