"""Training questions for rally question answering, built from the public FineBadminton-20K annotations by one rule:

    For every annotated fact, fill in one question template. The correct option is the annotation. The three wrong
    options are drawn at random from the other values of the same field.

FBBench's files are never opened here (src/experiments/qa/fbqa2_check.py measures leaks and overlap afterwards); its 20 source videos
are excluded. Fields and their "other values":
  stroke          the 10 stroke types (serves are not asked)
  area            the 9 court areas, seen from the hitter's own side
  hit number      the other hits of the window (serves left out)
  count           the answers of other questions of the same task
  area sequence   area sequences of the same length from other rallies
  text            the same comment field of other rallies (top / bottom swapped so all name the same player)
Windows: up to three hits before the asked hit, ending just before the next contact (halfway to it when the next hit
is asked for). Split by match. Per task: at most CAP questions and MAX_PER_RALLY per rally, answers balanced over the
field's values as far as possible, correct letters uniform.

out  outputs/fbqa2/{train,val}.jsonl  {uid, task, question, options, answer, field, source, meta {clip, fps, clip_s, ...}}
     `source` names the annotation the answer comes from (hit index and field), so every answer can be traced.
usage: python src/experiments/qa/fbqa2_build.py"""
import collections, glob, json, os, random, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
FB20 = os.path.join(ROOT, "data", "fb20k")
OUT = os.path.join(ROOT, "outputs", "fbqa2")
SEED, CAP, MAX_PER_RALLY, VAL_MATCHES, PAD = 0, 1000, 3, 5, 10
AREAS = [f"{a} {b} court".replace("mid mid court", "mid court") for b in ("front", "mid", "back") for a in ("left", "mid", "right")]
STROKE = {"clear": "clear", "kill": "smash", "drop shot": "drop shot", "push shot": "push shot", "net shot": "net shot", "net kill": "net kill",
          "net lift": "net lift", "block": "block", "cross-court net shot": "cross-court net shot", "drive": "drive"}
DUP = {"0055"}  # the same broadcast as 0026 (found by src/experiments/qa/fbqa2_overlap.py + frame comparison): dropped
OTHER = {"top": "bottom", "bottom": "top"}
T = {"stroke": "What stroke does the {S} player play with their last hit in the clip?",
     "next_stroke": "What stroke will the {O} player play in reply to the {S} player's last hit in the clip?",
     "which_hit": "Counting the hits in the clip from 1, which one is the {X}?",
     "area": "Seen from their own side of the net, in which part of the court is the {S} player at their last hit in the clip?",
     "next_area": "Seen from the {O} player's side of the net, from which part of the court will they play their reply to the last hit in the clip?",
     "path": "Seen from their own side of the net, through which parts of the court does the {S} player go, hit by hit?",
     "n_hits": "How many times {W} hit the shuttle in this rally?",
     "n_stroke": "How many times is a {X} played in this rally?",
     "hit_comment": "Which comment describes the {S} player's last hit in the clip?",
     "rally_comment": "Which comment describes this rally?",
     "reason": "Why was this point {X}?"}


def rallies():
    ex = {l.strip()[:4] for l in open(os.path.join(FB20, "benchmark_source_videos.txt")) if l.strip()}
    out = []
    for p in sorted(glob.glob(os.path.join(FB20, "clips", "*.json"))):
        c, uid = json.load(open(p, encoding="utf8")), os.path.basename(p)[:-5]
        m = uid.split("_")[0]
        assert m not in ex, uid
        if m in DUP:
            continue
        if c["hits"]:
            for h in c["hits"]:
                h["stroke"] = STROKE.get(h["type"])
                h["zone"] = h["area"] if h["area"] in AREAS else None
            out.append({"uid": uid, "match": m, "fps": c["fps"], "hits": c["hits"], "eval": c.get("evaluation", {}), "n": c["hits"][-1]["end"] + PAD + 1})
    return out


def window(r, j, k, half=False):
    """Frames from 0.4 s before hit j (never before the previous contact) to just before the contact after hit k."""
    h = r["hits"]
    a = max(0 if j == 0 else h[j - 1]["frame"] + 1, h[j]["frame"] - int(round(0.4 * r["fps"])), 0)
    if k + 1 < len(h):
        b = h[k]["frame"] + max(1, (h[k + 1]["frame"] - h[k]["frame"]) // 2) if half else h[k + 1]["frame"] - 1
    else:
        b = min(r["n"] - 1, h[k]["end"] + PAD)
    return [a, max(b, a + 1)]


def swap(t):
    s = {"top": "bottom", "bottom": "top", "upper": "lower", "lower": "upper"}

    def f(m):
        o = s[m.group(0).lower()]
        return o.capitalize() if m.group(0)[0].isupper() else o
    return re.sub(r"\b(top|bottom|upper|lower)\b", f, t, flags=re.I)


english = lambda t: isinstance(t, str) and len(t.strip()) >= 40 and all(ord(c) < 128 for c in t)


def facts(r, rng):
    """Every question this rally can give: (task, answer, field, question, window, source, extra)."""
    H, full = r["hits"], [0, r["n"] - 1]
    for k, h in enumerate(H):
        s, j = h["hitter"], max(0, k - rng.randrange(4))
        src = f"hitting[{k}]"
        if h["stroke"]:
            yield "stroke", h["stroke"], "stroke", T["stroke"].format(S=s), window(r, j, k), src + ".type", {}
        if h["zone"] and h["type"] != "serve":
            yield "area", h["zone"], "area", T["area"].format(S=s), window(r, j, k), src + ".area", {}
        if english(h["comment"]) and h["stroke"]:
            yield "hit_comment", h["comment"].strip(), "text", T["hit_comment"].format(S=s), window(r, j, k), src + ".comment", {"side": s, "pool": "hit"}
        if k + 1 < len(H):
            n, w = H[k + 1], window(r, j, k, half=True)
            if n["stroke"]:
                yield "next_stroke", n["stroke"], "stroke", T["next_stroke"].format(S=s, O=OTHER[s]), w, f"hitting[{k + 1}].type", {}
            if n["zone"]:
                yield "next_area", n["zone"], "area", T["next_area"].format(O=OTHER[s]), w, f"hitting[{k + 1}].area", {}
    if len(H) >= 4:
        N = min(len(H), rng.randint(4, 8))
        a = rng.randrange(len(H) - N + 1)
        c = collections.Counter(h["stroke"] for h in H[a:a + N])
        nums = [str(i + 1) for i in range(N) if H[a + i]["stroke"]]  # serves are never asked, so never offered
        for i in range(N):
            x = H[a + i]["stroke"]
            if x and c[x] == 1 and len(nums) >= 4:
                yield "which_hit", str(i + 1), "hit number", T["which_hit"].format(X=x), window(r, a, a + N - 1), f"hitting[{a + i}].type", {"nums": nums}
    for s in ("top", "bottom"):
        ks = [k for k, h in enumerate(H) if h["hitter"] == s]
        L = rng.randint(3, 6)
        if len(ks) >= L:
            a = rng.randrange(len(ks) - L + 1)
            z = [H[k]["zone"] for k in ks[a:a + L]]
            if None not in z:
                yield "path", " -> ".join(z), "area sequence", T["path"].format(S=s), window(r, ks[a], ks[a + L - 1]), f"hitting[{ks[a]}..{ks[a + L - 1]}].area ({s})", {"L": L}
    for who in ("top", "bottom", "both"):
        n = len(H) if who == "both" else sum(h["hitter"] == who for h in H)
        yield "n_hits", str(n), "count", T["n_hits"].format(W="do both players together" if who == "both" else f"does the {who} player"), full, f"hitting: number of hits ({who})", {}
    for x, n in collections.Counter(h["stroke"] for h in H if h["stroke"]).items():
        yield "n_stroke", str(n), "count", T["n_stroke"].format(X=x), full, f"hitting: number of type = {x}", {}
    if english(r["eval"].get("total_eva")):
        yield "rally_comment", r["eval"]["total_eva"].strip(), "text", T["rally_comment"], full, "evaluation.total_eva", {"pool": "total_eva"}
    for x, key in (("won", "score_reason"), ("lost", "lose_reason")):
        if english(r["eval"].get(key)):
            yield "reason", r["eval"][key].strip(), "text", T["reason"].format(X=x), full, f"evaluation.{key}", {"pool": key}


def wrong(q, r, pools, rng, answers):
    f, a, x = q["field"], q["ans"], q["extra"]
    if f == "stroke":
        return rng.sample([v for v in STROKE.values() if v != a], 3)
    if f == "area":
        return rng.sample([v for v in AREAS if v != a], 3)
    if f == "hit number":
        return rng.sample([v for v in x["nums"] if v != a], 3)
    if f == "count":
        o = []
        while len(o) < 3:
            v = rng.choice(answers)
            if v != a and v not in o:
                o.append(v)
        return o
    pool, out = pools[(f, x.get("L"), x.get("pool"))], []
    while len(out) < 3:
        uid, v, side = rng.choice(pool)
        if x.get("side") and side != x["side"]:
            v = swap(v)
        if uid != r["uid"] and v != a and v not in out:
            out.append(v)
    return out


def main():
    rng = random.Random(SEED)
    R = rallies()
    ms = sorted({r["match"] for r in R})
    val = set(rng.sample(ms, VAL_MATCHES))
    os.makedirs(OUT, exist_ok=True)
    total = {}
    for split in ("train", "val"):
        rs = [r for r in R if (r["match"] in val) == (split == "val")]
        by, pools = collections.defaultdict(list), collections.defaultdict(list)
        for r in rs:
            for task, ans, field, q, w, src, extra in facts(r, rng):
                c = dict(task=task, ans=ans, field=field, q=q, w=w, src=src, extra=extra, r=r)
                by[task].append(c)
                if field in ("area sequence", "text"):
                    pools[(field, extra.get("L"), extra.get("pool"))].append((r["uid"], ans, extra.get("side")))
        rows = []
        for task in T:
            C, per, kept = by[task], collections.Counter(), []
            rng.shuffle(C)
            for c in C:
                if per[c["r"]["uid"]] < MAX_PER_RALLY:
                    per[c["r"]["uid"]] += 1
                    kept.append(c)
            g = collections.defaultdict(list)     # balance over the field's values (texts and sequences: no classes)
            for c in kept:
                g[c["ans"] if c["field"] in ("stroke", "area", "count") else ""].append(c)
            out, i, cap = [], 0, CAP if split == "train" else CAP // 10
            while len(out) < cap and any(i < len(v) for v in g.values()):
                out += [v[i] for v in g.values() if i < len(v)][:cap - len(out)]
                i += 1
            L = [i % 4 for i in range(len(out))]
            rng.shuffle(L)
            for c, i in zip(out, L):
                o = wrong(c, c["r"], pools, rng, [x["ans"] for x in out])
                rng.shuffle(o)
                o.insert(i, c["ans"])
                r = c["r"]
                rows.append({"uid": r["uid"], "task": task, "question": c["q"], "options": [f"{'ABCD'[j]}. {v}" for j, v in enumerate(o)], "answer": "ABCD"[i],
                             "field": c["field"], "source": c["src"], "meta": {"clip": c["w"], "fps": r["fps"], "clip_s": [round(v / r["fps"], 2) for v in c["w"]]}})
            total[(split, task)] = len(out)
        assert all(len(set(x["options"])) == 4 for x in rows)
        with open(os.path.join(OUT, split + ".jsonl"), "w", encoding="utf8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        print(split, len(rows), "questions from", len({x["uid"] for x in rows}), "rallies,", len({x["uid"].split("_")[0] for x in rows}), "matches")
    json.dump({"seed": SEED, "val_matches": sorted(val), "n_rallies": len(R), "n_matches": len(ms), "counts": {f"{s}/{t}": n for (s, t), n in total.items()}},
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print({t: (total[("train", t)], total[("val", t)]) for t in T})


if __name__ == "__main__":
    main()
