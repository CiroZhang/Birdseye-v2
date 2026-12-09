"""Checks on the generated QA training questions (outputs/fbqa2; never used to build them).

rules    can options be guessed without the video? Rules fitted on train (option text prior, option rank for numbers,
         longest option), scored on val and on FBBench; question wording shared with FBBench; answers that disagree
         with the annotation they cite. Prints a table.
overlap  do any of the 48 FineBadminton-20K matches used for training questions also appear in FBBench under another
         id? Looks at pictures, not ids: every FBBench clip (3 frames) against every training clip (3 frames),
         correlation of the high-passed 128x72 grey picture (venue, boards, camera). For each match the most similar
         FBBench clip -> a montage to judge by eye.

usage: python src/experiments/qa/questions_check.py rules
       python src/experiments/qa/questions_check.py overlap   -> outputs/fbqa2/overlap.json, overlap.png
"""
import collections, glob, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# ---- rules: can the answers be guessed without the video? -------------------------------------------
D = os.path.join(ROOT, "data", "fbbench", "finebadmintonbenchmark")
BENCH = {"stroke": "benchmark_action_classification.json", "next_stroke": "benchmark_action_prediction.json", "which_hit": "benchmark_action_localization.json",
         "area": "benchmark_hitting_localization_new.json", "next_area": "benchmark_hitting_prediction.json", "path": "benchmark_moving_recognization.json",
         "n_hits": "benchmark_hitcount.json", "n_stroke": "benchmark_select_detail_count_questions.json", "hit_comment": "benchmark_hitting_comment2_updated.json",
         "rally_comment": "benchmark_round_comment_updated.json", "reason": "benchmark_pointer_recog_updated.json"}


def check_rules():
    rd = lambda s: [json.loads(l) for l in open(os.path.join(ROOT, "outputs", "fbqa2", s + ".jsonl"), encoding="utf8")]
    tr, va = rd("train"), rd("val")
    key = lambda o: re.sub(r"\s+", " ", re.split(r":", re.sub(r"^[A-D]\.\s*", "", o))[0].lower().replace("->", " ")).strip(" .'")
    rng = random.Random(0)
    tot = collections.Counter()
    print(f"{'task':14s} train  val | no-video rules on val: text prior / number rank / longest | text prior on FBBench")
    for t in BENCH:
        A, B = [x for x in tr if x["task"] == t], [x for x in va if x["task"] == t]
        shown, right, rank = collections.Counter(), collections.Counter(), collections.Counter()
        num = lambda x: all(re.fullmatch(r"[A-D]\. \d+", o) for o in x["options"])
        rk = lambda x, i: sorted(x["options"], key=lambda o: int(o[3:])).index(x["options"][i])
        for x in A:
            for o in x["options"]:
                shown[key(o)] += 1
            i = "ABCD".index(x["answer"])
            right[key(x["options"][i])] += 1
            if num(x):
                rank[rk(x, i)] += 1
        prior = lambda x: max(range(4), key=lambda i: (right[key(x["options"][i])] + 1) / (shown[key(x["options"][i])] + 4) + 1e-6 * rng.random())
        Q = []
        for x in json.load(open(os.path.join(D, BENCH[t]), encoding="utf8")):
            Q.append({"options": x["options_en"], "answer": x["answer"]})
        acc = lambda L, f: 100 * sum("ABCD"[f(x)] == x["answer"] for x in L) / max(1, len(L))
        r = acc(B, lambda x: next(i for i in range(4) if rk(x, i) == rank.most_common(1)[0][0])) if B and num(B[0]) else None
        l = acc(B, lambda x: max(range(4), key=lambda i: len(x["options"][i])))
        b = acc(Q, prior)
        tot["n"] += len(Q); tot["b"] += b * len(Q); tot["v"] += acc(B, prior) * len(B); tot["nv"] += len(B)
        print(f"{t:14s} {len(A):5d} {len(B):4d} | {acc(B, prior):4.0f} / {'  - ' if r is None else f'{r:4.0f}'} / {l:4.0f} | {b:4.0f}   (train in-sample {acc(A, prior):.0f})")
    print("over all: val %.1f%%, FBBench %.1f%%" % (tot["v"] / tot["nv"], tot["b"] / tot["n"]))
    nz = lambda s: re.sub(r"[^a-z ]", "", re.sub(r"\b(top|bottom)\b", "x", s.lower())).strip()
    bq = set()
    for f in BENCH.values():
        for x in json.load(open(os.path.join(D, f), encoding="utf8")):
            q = x.get("question"); bq.add(nz((q.get("question_en") if isinstance(q, dict) else q) or ""))
    print("questions whose wording appears in FBBench:", sum(nz(x["question"]) in bq for x in tr + va), "of", len(tr) + len(va))
    bad = 0
    for x in tr + va:
        c = json.load(open(os.path.join(ROOT, "data", "fb20k", "clips", x["uid"] + ".json"), encoding="utf8")) if x["task"] in ("stroke", "next_stroke", "area", "next_area", "n_hits") else None
        if c:
            a = x["options"]["ABCD".index(x["answer"])][3:]
            m = re.match(r"hitting\[(\d+)\]\.(type|area)", x["source"])
            if m:
                v = c["hits"][int(m.group(1))][m.group(2)]
                bad += {"kill": "smash"}.get(v, v) != a
            elif x["task"] == "n_hits":
                w = re.search(r"\((\w+)\)", x["source"]).group(1)
                bad += str(sum(w in ("both", h["hitter"]) for h in c["hits"])) != a
    print("answers that disagree with the annotation they cite:", bad)


# ---- overlap: FineBadminton-20K training matches vs FBBench clips, by picture ----------------------------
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


def check_overlap():
    cv2.setNumThreads(1)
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


if __name__ == "__main__":
    if sys.argv[1:2] == ["rules"]:
        check_rules()
    elif sys.argv[1:2] == ["overlap"]:
        check_overlap()
    else:
        sys.exit(__doc__)
