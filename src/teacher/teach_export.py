"""Teacher labels for the student (src/student/train_rallynet.py TEACH=1 TEACH_DIR=<dir>).

The teacher (src/teacher/shot_fit.py on all four cameras + src/teacher/hit_decode.py hits), every label, no selection:
  3D shuttle  every frame the shot fit placed (finite position)
  hits        every decoded hit (shot fit contacts); no span is masked
Writes outputs/cctv/<dir>/<uid>.json {S: [[frame, x, y, z]], hits: [frame], hit_mask: [], conf_frac, n_shots} -- the
format train_rallynet reads.

usage: python src/teacher/teach_export.py <out dir name> [uid ...]   (default: every rally in outputs/cctv/<TX_SF>)
       python src/teacher/teach_export.py --eval <answer key json>   coverage + precision of the hits"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
SF = os.path.join(ROOT, "outputs", "cctv", os.environ.get("TX_SF", "shot_fit_all"))


def export(uid):
    o = json.load(open(os.path.join(SF, uid + ".json")))
    frames, P = np.array(o["frames"], int), np.array(o["P"], float)
    good = np.isfinite(P).all(1)
    S = [[int(f), *np.round(P[j], 3).tolist()] for j, f in enumerate(frames) if good[j]]
    hits = [int(c[0]) for c in o["contacts"]]
    return {"S": S, "hits": hits, "hit_mask": [], "conf_frac": round(float(good.mean()), 3) if len(good) else 0.0,
            "n_shots": len(o["contacts"])}


def evaluate(key_path):
    """hits vs the hand-labelled answer key: how many labelled hits the teacher keeps (coverage), how many of its hits
    are real (precision); abstained (inside a masked span) is always 0 now that no span is masked"""
    G = json.load(open(key_path))
    n = kept = pos = good_pos = abst = 0; fr = []
    for u, g in G.items():
        if not os.path.exists(os.path.join(SF, u + ".json")):
            continue
        t = export(u); gf = [f for f, _ in g]; n += len(gf)
        kept += sum(any(abs(h - f) <= 2 for h in t["hits"]) for f in gf)
        abst += sum(any(a <= f <= b for a, b in t["hit_mask"]) for f in gf)
        pos += len(t["hits"]); good_pos += sum(any(abs(h - f) <= 2 for f in gf) for h in t["hits"])
        fr.append(t["conf_frac"])
    print(f"rallies {len(fr)}  labelled hits {n}: confident {kept} ({kept / max(n, 1):.0%}), abstained {abst}, "
          f"missed {n - kept - abst} | confident hits {pos}, precision {good_pos / max(pos, 1):.1%} | "
          f"3D frames kept {np.mean(fr):.0%}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--eval":
        evaluate(a[1]); sys.exit()
    out = os.path.join(ROOT, "outputs", "cctv", a[0]); os.makedirs(out, exist_ok=True)
    uids = a[1:] or sorted(f[:-5] for f in os.listdir(SF))
    cf = []
    for u in uids:
        t = export(u); json.dump(t, open(os.path.join(out, u + ".json"), "w")); cf.append(t["conf_frac"])
    print(len(uids), "rallies, 3D frames kept", f"{np.mean(cf):.0%}")
