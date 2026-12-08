"""Adds each rally's per-method scores (cm, held-out view; the same files as Table 1), a label and a start frame to
the reprojection figure's index (OUT_DIR/r/index.json from src/visualization/export_reproj.py).
usage: python src/visualization/reproj_index.py OUT_DIR"""
import json, os, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
X = os.path.join(ROOT, "outputs", "xview")
RD = os.path.join(ROOT, "results", "recon_xview", "drone")


def load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def drone_shuttle(fn, key):
    out = {}
    for r in load(os.path.join(RD, fn)).get("rallies", []):
        e = [x for x in r["methods"].get(key, {}).get("err", []) if x is not None]
        if e:
            out[f"{r['match']}__{r['rally']}"] = {"shuttle": float(np.median(e))}
    return out


src = {"cctv": {"birdseye": load(f"{X}/cctv_sd0.json"), "monotrack": load(f"{X}/cctv_mt.json"), "freetrack": load(f"{X}/cctv_ft.json"),
                "tram": load(f"{X}/cctv_tram.json"), "gvhmr": load(f"{X}/cctv_gvhmr.json")},
       "drone": {"birdseye": load(f"{X}/drone_sd0.json"), "birdseye_da": load(f"{X}/drone_lf1.json"),
                 "monotrack": drone_shuttle("drone_shuttle_baselines_xtop.json", "mt"),
                 "freetrack": drone_shuttle("drone_shuttle_ft_xtop.json", "ft"),
                 "tram": load(f"{X}/drone_tram.json"), "gvhmr": load(f"{X}/drone_gvhmr.json")}}
p = os.path.join(sys.argv[1], "r", "index.json")
idx = json.load(open(p))
for e in idx:
    sc = {}
    for k, d in src[e["set"]].items():
        r = d.get(e["id"], {})
        v = {q: round(100 * r[q], 1) for q in ("shuttle", "player") if r.get(q) is not None}
        if v:
            sc[k] = v
    e["scores"] = sc
    if e["set"] == "drone":
        m, r = e["id"].split("__")
        e["label"] = f"{m} · {r.replace('-', ' ')}"
    else:
        e.setdefault("label", e["id"])
    print(e["id"], sc)
json.dump(idx, open(p, "w"), indent=1)
