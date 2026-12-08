"""Zero-shot comparison rows: newer API models on a fixed FBBench sample (PER_TASK questions per task, 11 tasks; seed 101).
ARM  video    16 frames evenly over the clip, 512 px wide, as images (no 3D)
     typed3d  the Birdseye 3D text without the hit list (tools/qa_train.text_3d), no image
     none     the question and options only
Answers are saved as they come (resume), and a run stops once its total cost reaches CAP dollars (all models together,
counted from what the API reports).  usage: python src/experiments/qa/qa_api.py run MODEL ARM | score
out  outputs/qa_api/<model>/<arm>.jsonl"""
import base64, io, json, os, random, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HITS", "0")
os.environ.setdefault("COND", "none")
os.environ.setdefault("FBQA", "fbqa2")
os.environ.setdefault("SKIP_TASK", "roundcount")
os.environ.setdefault("RATE", "5")
os.environ.setdefault("MAX_LINES", "60")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import qa_train as Q  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "qa_api")
PER_TASK = int(os.environ.get("PER_TASK", "15"))
CAP = float(os.environ.get("CAP", "10"))
NFR = int(os.environ.get("NFR", "16"))
SYS = ("You answer multiple-choice questions about one badminton rally. 'top' is the player at the top of the broadcast picture (far side of the "
       "net), 'bottom' the player at the bottom. Reply with the letter of the best option only.")
KEYF = os.path.expanduser("~/.openrouter_key")


def sample():
    _, _, te = Q.load_questions()
    rng, by, out = random.Random(101), {}, []
    for q in te:
        by.setdefault(q["task"], []).append(q)
    for t in sorted(by):
        out += rng.sample(by[t], min(PER_TASK, len(by[t])))
    return out


PAPER = ("This is a segment from a badminton match. 'top' refers to the player at the top of the screen, and 'bottom' refers to the player at the bottom. {Q} "
         "Watch the video carefully, paying attention to the rally's progression, and the players' actions and postures. Based on your observation, select the option "
         "that most accurately answers the question. Respond with a single option letter.")


def frames2fps(uid):
    c = cv2.VideoCapture(os.path.join(ROOT, "data", "fbbench", "hf_video_clips_qa", uid + ".mp4"))
    n, fps = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), float(c.get(cv2.CAP_PROP_FPS) or 30)
    idx = np.round(np.arange(0, n / fps, 0.5) * fps).astype(int)
    idx = idx[idx < n]
    if len(idx) > 64:
        idx = idx[np.linspace(0, len(idx) - 1, 64).round().astype(int)]
    out = []
    for i in idx:
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = c.read()
        if ok:
            im = cv2.resize(im, (512, int(512 * im.shape[0] / im.shape[1])))
            out.append(base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode())
    return out


def frames(uid):
    c = cv2.VideoCapture(os.path.join(ROOT, "data", "fbbench", "hf_video_clips_qa", uid + ".mp4"))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, n - 1, NFR).round().astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = c.read()
        if ok:
            im = cv2.resize(im, (512, int(512 * im.shape[0] / im.shape[1])))
            out.append(base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode())
    return out


def content(q, arm):
    qt = f"Question: {q['question']}\nOptions:\n" + "\n".join(q["options"]) + "\nAnswer with the letter only."
    if arm == "video":
        return [{"type": "text", "text": "Frames of the clip in time order, evenly spaced.\n" + qt}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b, "detail": "low"}} for b in frames(q["uid"])]
    if arm in ("paper_video", "paper_3d"):
        pt = PAPER.format(Q=q["question"] + "\n" + "\n".join(q["options"]))
        if arm == "paper_video":
            return [{"type": "text", "text": pt}] + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b, "detail": "low"}} for b in frames2fps(q["uid"])]
        return [{"type": "text", "text": Q.text_3d(Q.scene(q["set"], q["uid"]), q["window"]) + "\n\n" + pt}]
    if arm == "typed3d_shuf":  # control: another clip's 3D (same task), fixed per question
        same = [x for x in sample() if x["task"] == q["task"] and x["uid"] != q["uid"]]
        o = same[(int(re.sub(r"[^0-9]", "", q["uid"]) or 0) * 7919) % len(same)]
        return [{"type": "text", "text": Q.text_3d(Q.scene(o["set"], o["uid"]), o["window"]) + "\n\n" + qt}]
    if arm == "typed2d":  # the broadcast-view 2D detections as text (tools/qa_train.text_2d), no image
        return [{"type": "text", "text": Q.text_2d(Q.scene(q["set"], q["uid"]), q["window"]) + "\n\n" + qt}]
    if arm == "typed3d":
        return [{"type": "text", "text": Q.text_3d(Q.scene(q["set"], q["uid"]), q["window"]) + "\n\n" + qt}]
    return [{"type": "text", "text": qt}]


def ask(model, c):
    key = open(KEYF, encoding="utf-8").read().strip()
    body = {"model": model, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": c}], "reasoning": {"effort": "low"}, "max_tokens": 6000, "usage": {"include": True}}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    for a in range(6):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=240))
            if "choices" not in d:
                raise ValueError(str(d)[:160])
            return d["choices"][0]["message"].get("content") or "", d.get("usage", {})
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:200]
            if e.code not in (408, 429, 500, 502, 503, 524) or a == 5:
                raise RuntimeError(f"{e.code} {msg}")
        except Exception:
            if a == 5:
                raise
        time.sleep(6 * (a + 1))


def total_spent():
    s = 0.0
    for m in os.listdir(OUT) if os.path.isdir(OUT) else []:
        for f in os.listdir(os.path.join(OUT, m)):
            s += sum((json.loads(l)["cost"] or 0) for l in open(os.path.join(OUT, m, f), encoding="utf8"))
    return s


def run(model, arm):
    d = os.path.join(OUT, model.replace("/", "_"))
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, arm + os.environ.get("ARM_SUFFIX", "") + ".jsonl")
    done = {json.loads(l)["qid"] for l in open(p, encoding="utf8")} if os.path.exists(p) else set()
    todo = [q for q in sample() if q["qid"] not in done]
    lock, spent, f = threading.Lock(), [total_spent()], open(p, "a", encoding="utf8")
    t0 = time.time()

    BS = chr(92)

    def pick(t):
        m = re.search(BS + "b([ABCD])" + BS + "b", t.strip().upper()) or re.search("([ABCD])", t.strip().upper())
        return m.group(1) if m else None

    def one(q):
        if spent[0] >= CAP:
            return
        try:
            txt, u = ask(model, content(q, arm))
            if arm.startswith("paper"):  # the paper's loop: a right answer is asked again with the options shuffled, and counts only if right again
                if pick(txt) == q["answer"]:
                    perm = random.Random(int(re.sub(r"[^0-9]", "", q["uid"]) or 0) + 17).sample(range(len(q["options"])), len(q["options"]))
                    while perm == list(range(len(perm))):  # never the same order
                        perm = perm[1:] + perm[:1]
                    letters = "ABCD"
                    q2 = dict(q, options=[letters[i] + ". " + q["options"][j].split(". ", 1)[-1] for i, j in enumerate(perm)], answer=letters[perm.index(letters.index(q["answer"]))])
                    txt2, u2 = ask(model, content(q2, arm))
                    for kk in ("cost", "prompt_tokens", "completion_tokens"):
                        u[kk] = (u.get(kk) or 0) + (u2.get(kk) or 0)
                    if pick(txt2) != q2["answer"]:
                        txt = "?"
        except Exception as e:
            print("failed", q["qid"], str(e)[:140], flush=True)
            return
        m = pick(txt)
        with lock:
            spent[0] += u.get("cost") or 0
            f.write(json.dumps({"qid": q["qid"], "uid": q["uid"], "task": q["task"], "answer": q["answer"], "pred": m,
                                "raw": txt[:30], "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "cost": u.get("cost")}) + "\n")
            f.flush()
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(one, todo))
    f.close()
    print(f"{model} {arm}: {len(todo)} asked in {time.time() - t0:.0f}s; total spent so far ${spent[0]:.2f}", flush=True)


def score():
    ids = {q["qid"] for q in sample()}
    n = len(ids)
    for m in sorted(os.listdir(OUT)):
        for f in sorted(os.listdir(os.path.join(OUT, m))):
            r = [x for x in (json.loads(l) for l in open(os.path.join(OUT, m, f), encoding="utf8")) if x["qid"] in ids]
            ok = sum(x["pred"] == x["answer"] for x in r)
            print(f"{m:30s} {f[:-6]:8s} {ok}/{len(r)} of {n} = {100 * ok / max(1, len(r)):.1f}% | in {np.mean([x['in'] or 0 for x in r]):.0f} tok, ${sum(x['cost'] or 0 for x in r):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        score()
