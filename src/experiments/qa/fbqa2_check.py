"""Checks on outputs/fbqa2 (never used to build it): can options be guessed without the video (rules fitted on train: option
text prior, option rank for numbers, longest option), on val and on FBBench; wording shared with FBBench; answers agree with the annotations."""
import collections, json, os, random, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
D = os.path.join(ROOT, "data", "fbbench", "finebadmintonbenchmark")
BENCH = {"stroke": "benchmark_action_classification.json", "next_stroke": "benchmark_action_prediction.json", "which_hit": "benchmark_action_localization.json",
         "area": "benchmark_hitting_localization_new.json", "next_area": "benchmark_hitting_prediction.json", "path": "benchmark_moving_recognization.json",
         "n_hits": "benchmark_hitcount.json", "n_stroke": "benchmark_select_detail_count_questions.json", "hit_comment": "benchmark_hitting_comment2_updated.json",
         "rally_comment": "benchmark_round_comment_updated.json", "reason": "benchmark_pointer_recog_updated.json"}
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
