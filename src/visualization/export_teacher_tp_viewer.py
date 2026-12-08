"""Review viewer data for the paper teacher (teach_tp: body_tp bodies, racket_tp rackets, shot_fit_tp shuttle with the
teach_tp labelled flag and hits), in the site viewer's teacher format (docs/viewer/dt), next to the old teacher's file
for the same rally. The rallies, their first frame k0, camera centres and four-camera video are those of the site's
teacher viewer (docs/teacher/d, docs/teacher/v); the student block is copied from the old file (unchanged student).

usage: python src/visualization/export_teacher_tp_viewer.py SITE_DOCS OUT_DIR uid ...
  OUT_DIR/dt/<uid>_new.json, <uid>_old.json, index.json; OUT_DIR/teacher/v/<uid>.mp4 copied"""
import json, os, shutil, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
from export_viewer3d import steady_face, r  # noqa: E402
from export_rallynet_viewer import face_normals  # noqa: E402

CC = os.path.join(ROOT, "outputs", "cctv")
HEAD_D = 0.47


def new_rally(uid, src, old):
    k0, k1 = int(src["k0"]), int(src["k1"]); T = k1 - k0 + 1
    sf = json.load(open(os.path.join(CC, "shot_fit_tp", uid + ".json")))
    tp = json.load(open(os.path.join(CC, "teach_tp", uid + ".json")))
    P = np.array(sf["P"], float); fr0 = int(sf["frames"][0]) if "frames" in sf and len(sf["frames"]) else 0
    kept = {int(row[0]) for row in tp["S"]}
    sh, lab = [None] * T, [0] * T
    for i in range(len(P)):
        f = fr0 + i; t = f - k0
        if 0 <= t < T and np.isfinite(P[i]).all():
            sh[t] = r(P[i]); lab[t] = int(f in kept)
    B = np.load(os.path.join(CC, "body_tp", uid + ".npz")); R = np.load(os.path.join(CC, "racket_tp", uid + ".npz"))
    bfr = B["frames"].astype(int)
    players = []
    for s in ("bottom0", "bottom1", "top0", "top1"):
        if s not in B.files:
            continue
        J = np.full((T, 24, 3), np.nan); g = np.full((T, 3), np.nan); u = np.full((T, 3), np.nan)
        for i, f in enumerate(bfr):
            t = f - k0
            if 0 <= t < T:
                J[t] = B[s][i]
                if s + "_grip" in R.files:
                    g[t], u[t] = R[s + "_grip"][i], R[s + "_u"][i]
        on = np.isfinite(J).all((1, 2))
        if on.sum() < 10:
            continue
        rk_on = on & np.isfinite(u).all(1) & np.isfinite(g).all(1)
        u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
        fn = steady_face(face_normals(np.where(rk_on[:, None], g, np.nan), np.where(rk_on[:, None], u, np.nan)), u, rk_on)
        head = g + HEAD_D * u
        hand = "R" if (s + "_hand" in R.files and int(R[s + "_hand"]) == 21) else "L"
        players.append({"hand": hand, "side": "near" if s.startswith("bottom") else "far",
                        "f0": int(np.where(on)[0][0]), "f1": int(np.where(on)[0][-1]), "on": on.astype(int).tolist(),
                        "j": [r(J[t].reshape(-1)) if on[t] else None for t in range(T)],
                        "rk": [r(np.r_[g[t], head[t]]) if rk_on[t] else None for t in range(T)],
                        "fn": [r(fn[t]) if rk_on[t] and np.isfinite(fn[t]).all() else None for t in range(T)]})
    hits = [{"f": int(h) - k0, "p": -1} for h in tp["hits"] if 0 <= int(h) - k0 < T]
    o = dict(old)
    o.update({"shuttle": sh, "label": lab, "players": players, "hits": hits, "video": f"teacher/v/{uid}.mp4",
              "stats": {"labelled_frac": round(100 * float(tp.get("conf_frac", 0)), 0), "hits": len(hits),
                        "student_cm": old.get("stats", {}).get("student_cm")}})
    return o


def main():
    docs, out, uids = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(os.path.join(out, "dt"), exist_ok=True); os.makedirs(os.path.join(out, "teacher", "v"), exist_ok=True)
    names = {e["uid"]: e.get("name", e["uid"]) for e in json.load(open(os.path.join(docs, "viewer", "dt", "index.json")))}
    index = []
    for uid in uids:
        src = json.load(open(os.path.join(docs, "teacher", "d", uid + ".json")))
        old = json.load(open(os.path.join(docs, "viewer", "dt", uid + ".json")))
        old["video"] = f"teacher/v/{uid}.mp4"
        new = new_rally(uid, src, old)
        for tag, o in (("new", new), ("old", old)):
            o = dict(o); o["uid"] = f"{uid}_{tag}"
            json.dump(o, open(os.path.join(out, "dt", f"{uid}_{tag}.json"), "w"), separators=(",", ":"))
            index.append({"uid": f"{uid}_{tag}", "mode": "teacher", "sec": round(o["T"] / float(o["fps"]), 1),
                          "players": len(o["players"]), "hits": len(o["hits"]), "labelled": o["stats"]["labelled_frac"],
                          "name": f"{names.get(uid, uid)} ({'new' if tag == 'new' else 'old'} teacher)"})
        shutil.copy(os.path.join(docs, "teacher", "v", uid + ".mp4"), os.path.join(out, "teacher", "v", uid + ".mp4"))
        print(uid, "new: players", len(new["players"]), "hits", len(new["hits"]), "labelled", new["stats"]["labelled_frac"],
              "| old: hits", len(old["hits"]), "labelled", old["stats"]["labelled_frac"], flush=True)
    json.dump(index, open(os.path.join(out, "dt", "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
