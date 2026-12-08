"""Page for checking 100 random training questions against their clips (seed 1, about 9 per task).
out  <preview>/qa_review/index.html + clips   (marks stay in the browser; a box shows the result to copy)"""
import collections, html, json, os, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import imageio_ffmpeg

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
OUT = sys.argv[1]
os.makedirs(os.path.join(OUT, "c"), exist_ok=True)
Q = [json.loads(l) for s in ("train", "val") for l in open(os.path.join(ROOT, "outputs", "fbqa2", s + ".jsonl"), encoding="utf8")]
rng, by = random.Random(1), collections.defaultdict(list)
for i, x in enumerate(Q):
    by[x["task"]].append(i)
for v in by.values():
    rng.shuffle(v)
pick, k = [], 0
while len(pick) < 100:
    pick += [v[k] for v in by.values()][:100 - len(pick)]
    k += 1
rng.shuffle(pick)
ff = imageio_ffmpeg.get_ffmpeg_exe()


def cut(n):
    x = Q[pick[n]]
    a, b = x["meta"]["clip"]
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", os.path.join(ROOT, "data", "fb20k", "clips", x["uid"] + ".mp4"), "-vf",
                        f"trim=start_frame={a}:end_frame={b + 1},setpts=PTS-STARTPTS,scale=960:-2", "-an", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", os.path.join(OUT, "c", f"{n}.mp4")])
    return r.returncode == 0


with ThreadPoolExecutor(6) as ex:
    print(sum(ex.map(cut, range(100))), "clips cut")
D = [{"id": pick[n], "uid": Q[pick[n]]["uid"], "task": Q[pick[n]]["task"], "q": Q[pick[n]]["question"], "o": Q[pick[n]]["options"], "a": Q[pick[n]]["answer"]} for n in range(100)]
json.dump(D, open(os.path.join(ROOT, "outputs", "fbqa2", "review_sample.json"), "w"), indent=1)
open(os.path.join(OUT, "index.html"), "w", encoding="utf8").write('''<!doctype html><meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1"><title>Question check</title>
<style>body{font:16px system-ui;max-width:980px;margin:0 auto;padding:12px 16px;background:#f3f4f6;color:#111}video{width:100%;background:#000;border-radius:6px}
.o{padding:6px 10px;margin:4px 0;border-radius:6px;background:#fff}.o.a{background:#d6f0dc;font-weight:600}button{font:16px system-ui;padding:10px 16px;border-radius:6px;border:1px solid #bbb;background:#fff;margin:8px 6px 0 0}
button.on{background:#14532d;color:#fff}textarea{width:100%;height:90px}</style>
<p><b id=n></b> &nbsp; <span id=s></span></p><video id=v controls loop muted autoplay playsinline></video><h3 id=q></h3><div id=o></div>
<div id=b></div><button id=p>&larr; back</button><button id=x>next &rarr;</button>
<p>Keys: 1 = right, 2 = wrong, 3 = another option is also right, 4 = can't tell. When done, send this text back:</p><textarea id=t readonly></textarea>
<script>const D=''' + json.dumps(D).replace("</", "<\/") + ''',L=["right","wrong","another option also right","can't tell"],$=i=>document.getElementById(i);let M={},k=0;
try{M=JSON.parse(localStorage.qa2||"{}")}catch(e){}
function show(){const d=D[k];$("n").textContent=(k+1)+" / 100";$("v").src="c/"+k+".mp4";$("q").textContent=d.q;$("o").innerHTML="";
d.o.forEach(t=>{const e=document.createElement("div");e.className="o"+(t[0]==d.a?" a":"");e.textContent=t;$("o").append(e)});
$("b").innerHTML="";L.forEach((l,i)=>{const b=document.createElement("button");b.textContent=(i+1)+" "+l;b.className=M[k]==i?"on":"";b.onclick=()=>mark(i);$("b").append(b)});
$("s").textContent=L.map((l,i)=>l+": "+Object.values(M).filter(x=>x==i).length).join(" · ");
$("t").value=D.map((d,i)=>M[i]==null?null:i+":"+(M[i]+1)).filter(Boolean).join(" ")}
function mark(i){M[k]=i;try{localStorage.qa2=JSON.stringify(M)}catch(e){}if(k<99)k++;show()}
$("p").onclick=()=>{k=Math.max(0,k-1);show()};$("x").onclick=()=>{k=Math.min(99,k+1);show()};
onkeydown=e=>{if("1234".includes(e.key))mark(+e.key-1);else if(e.key=="ArrowLeft")$("p").click();else if(e.key=="ArrowRight")$("x").click()};show()</script>''')
