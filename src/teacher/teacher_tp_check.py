"""Teacher check with the side camera held out: rackets and bodies of a teacher configuration, scored in the side view.

Racket: src/teacher/racket_mv.py is rerun WITHOUT the side camera's racket boxes (hits kept), and its racket centre (wrist +
0.38 m along the racket = grip + 0.31 m) is scored like the student (src/experiments/other_view/racket_xview.py): distance to the side
camera's ray through each YOLOv8x racket box centre (conf >= 0.3), Hungarian per frame, gate 1 m, median per rally,
median over rallies with a 95% bootstrap interval. Control row: the same wrist, racket along the forearm.
Body: src/teacher/body_mv.py held-out side camera (median px of the fitted body vs the side keypoints, and VIMO's own).
The configuration comes from the environment, as for the teacher run:
  paper teacher: BMV_PCAM=selfcal BMV_TRI=1 BMV_CLOSE=1 BMV_VIMO=vimo_mv BMV_SIG_GROUND=0.03 RK_BODY=body_tp
  old teacher:   BMV_VIMO=vimo_mv BMV_SIG_GROUND=0.03 RK_BODY=body_mvt2
usage: python src/teacher/teacher_tp_check.py <tag> N   -> outputs/xview/teacher_check_<tag>.json"""
import json, os, random, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
pass  # paths set with ROOT
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("RK_TEACH", os.path.join(ROOT, "outputs", "cctv", "teach_best"))
os.environ.setdefault("RK_HITS", os.path.join(ROOT, "outputs", "cctv", "hits_all_fk.json"))
os.environ.setdefault("RK_SIG_GRIP", "0.03")
import racket_mv as RM  # noqa: E402
import body_mv as BM  # noqa: E402
import racket_xview as RX  # noqa: E402

MID_FROM_GRIP = RX.RK_MID - RM.HAND


def boot(x, n=2000):
    x = np.asarray(x); r = np.random.default_rng(0)
    m = [np.median(r.choice(x, len(x))) for _ in range(n)]
    return [round(float(np.median(x)), 2), round(float((np.percentile(m, 97.5) - np.percentile(m, 2.5)) / 2), 2)]


def main():
    tag, N = sys.argv[1], int(sys.argv[2])
    uids = [u.strip() for u in open(os.path.join(ROOT, "outputs", "jobs", "teacher_uids.txt")) if u.strip()]
    uids = [u for u in uids if os.path.exists(os.path.join(ROOT, "outputs", "cctv_side", "racket", u + ".npz"))
            and os.path.exists(os.path.join(ROOT, "outputs", "cctv", RM.BODY, u + ".npz"))]
    random.Random(0).shuffle(uids)
    if os.environ.get("TC_UIDS"):  # a fixed list (the same rallies for every teacher)
        uids = [u.strip() for u in open(os.environ["TC_UIDS"]) if u.strip()]
    rk = {"racket": [], "fore": []}; cnt = {k: [0, 0] for k in rk}; body = {"fit": [], "vimo": []}
    todo = uids[:N]
    shard = os.environ.get("TC_SHARD")  # "i/n": this process takes every n-th of the N rallies; raw lists saved
    if shard:
        i_, n_ = map(int, shard.split("/")); todo = todo[i_::n_]; tag = f"{tag}_part{i_}"
    for u in todo:
        ref = RX.cctv_refs(u)
        if ref is None:
            continue
        side, refs = ref
        res, cams, names = RM.run(u, drop=("side",))
        B = np.load(os.path.join(ROOT, "outputs", "cctv", RM.BODY, u + ".npz"))
        fr = B["frames"].astype(int); T = int(fr.max()) + 1
        P = {k: np.full((T, len(names), 3), np.nan) for k in rk}
        for q, s in enumerate(names):
            g, uu = res[s + "_grip"], res[s + "_u"]
            h = int(res[s + "_hand"]); el = B[s][:, h - 2].astype(float); wr = B[s][:, h].astype(float)
            fa = wr - el; fa /= np.linalg.norm(fa, axis=1, keepdims=True) + 1e-9
            P["racket"][fr, q] = g + MID_FROM_GRIP * uu
            P["fore"][fr, q] = wr + RX.RK_MID * fa
        line = {}
        for k in rk:
            E, n = RX.match(side, refs, P[k])
            cnt[k][0] += len(E); cnt[k][1] += n
            if len(E) >= 5:
                rk[k].append(100 * float(np.median(E))); line[k] = round(rk[k][-1], 1)
        hb = BM.heldout(u, "side")
        if hb["fit"][0]:
            body["fit"].append(float(hb["fit"][1])); body["vimo"].append(float(hb["vimo"][1]))
        print(u, line, "body px fit %.1f vimo %.1f" % (hb["fit"][1], hb["vimo"][1]), flush=True)
    json.dump({"rk": rk, "cnt": cnt, "body": body}, open(os.path.join(ROOT, "outputs", "xview", "teacher_check_" + tag + "_raw.json"), "w"))
    out = {"racket_cm": {k: {"cm": boot(v), "rallies": len(v), "cov": round(cnt[k][0] / max(cnt[k][1], 1), 2)} for k, v in rk.items() if v},
           "body_side_px": {k: {"median": boot(v), "rallies": len(v)} for k, v in body.items() if v}}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "outputs", "xview", "teacher_check_" + tag + ".json"), "w"), indent=1)


def merge(tag, n):
    rk = {"racket": [], "fore": []}; cnt = {k: [0, 0] for k in rk}; body = {"fit": [], "vimo": []}
    for i in range(n):
        d = json.load(open(os.path.join(ROOT, "outputs", "xview", f"teacher_check_{tag}_part{i}_raw.json")))
        for k in rk:
            rk[k] += d["rk"][k]; cnt[k][0] += d["cnt"][k][0]; cnt[k][1] += d["cnt"][k][1]
        for k in body:
            body[k] += d["body"][k]
    out = {"racket_cm": {k: {"cm": boot(v), "rallies": len(v), "cov": round(cnt[k][0] / max(cnt[k][1], 1), 2)} for k, v in rk.items() if v},
           "body_side_px": {k: {"median": boot(v), "rallies": len(v)} for k, v in body.items() if v}}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "outputs", "xview", "teacher_check_" + tag + ".json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge(sys.argv[2], int(sys.argv[3]))
    else:
        main()
