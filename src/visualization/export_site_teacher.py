"""Site teacher viewer (docs/viewer/dt) for the paper recipe: the paper teacher (shot_fit_tp shuttle, body_tp bodies,
racket_tp rackets, hits) on the same rallies and frames as the current site file, every teacher frame a label
(teach_all, no certified/left-out split), and the student block re-made with the current student (TAG) on those frames.

usage: env <student env> TAG=sd0 python src/visualization/export_site_teacher.py SITE_DOCS OUT_DIR [uid ...]
  OUT_DIR/dt/<uid>.json + index.json (names and order kept from the site's index)"""
import json, os, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
import export_teacher_tp_viewer as ETP  # noqa: E402
import export_viewer3d as EV  # noqa: E402
import train_rallynet as TR  # noqa: E402


def main():
    docs, out = sys.argv[1], sys.argv[2]
    idx = json.load(open(os.path.join(docs, "viewer", "dt", "index.json")))
    uids = sys.argv[3:] or [e["uid"] for e in idx]
    os.makedirs(os.path.join(out, "dt"), exist_ok=True)
    model = TR.load_model(os.environ.get("TAG", "sd0"))
    new_idx = []
    for e in idx:
        uid = e["uid"]
        if uid not in uids:
            continue
        src = json.load(open(os.path.join(docs, "teacher", "d", uid + ".json")))
        old = json.load(open(os.path.join(docs, "viewer", "dt", uid + ".json")))
        o = ETP.new_rally(uid, src, old)
        o["video"] = old["video"]
        o.pop("label", None)  # every teacher frame trains the student
        k0, T = int(src["k0"]), o["T"]
        ta = json.load(open(os.path.join(ROOT, "outputs", "cctv", "teach_all", uid + ".json")))  # its hits: all decoded
        o["hits"] = [{"f": int(round(h)) - k0, "p": -1} for h in ta["hits"] if 0 <= int(round(h)) - k0 < T]
        st = EV.student_rally(model, uid, k0, T)
        per = max(max(sum(p["on"][t] for p in st["players"] if p["side"] == s_) for t in range(st["T"])) for s_ in ("near", "far"))
        st = EV.merge_side(st, max(per, 1))
        o["student"] = {k: st[k] for k in ("fps", "T", "shuttle", "players", "hits")}
        a = np.array([x if x is not None else [np.nan] * 3 for x in o["shuttle"]], float)
        b = np.array([x if x is not None else [np.nan] * 3 for x in st["shuttle"]], float)
        n = min(len(a), len(b))
        dd = np.linalg.norm(a[:n] - b[:n], axis=1)
        o["stats"] = {"hits": len(o["hits"]), "student_cm": round(100 * float(np.nanmedian(dd)), 1)}
        o["uid"] = uid
        json.dump(o, open(os.path.join(out, "dt", uid + ".json"), "w"), separators=(",", ":"))
        new_idx.append({"uid": uid, "mode": "teacher", "sec": round(T / float(o["fps"]), 1), "players": len(o["players"]),
                        "hits": len(o["hits"]), "name": e.get("name", uid)})
        print(uid, "teacher players", len(o["players"]), "hits", len(o["hits"]), "| student players", len(st["players"]),
              "hits", len(st["hits"]), "| student-teacher shuttle", o["stats"]["student_cm"], "cm", flush=True)
    json.dump(new_idx, open(os.path.join(out, "dt", "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
