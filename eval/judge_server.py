"""Local page for judging the points of eval/judge_sample.py; every click is saved to answers.json.

usage: python eval/judge_server.py configs/example_aerial.yaml [--out-name judge] [--port 8770]
Serves on 127.0.0.1 only (customer photos), then open http://127.0.0.1:8770/. The page is blind:
it never shows what a run predicted. Keys: 1-n classes, o = other, u = unsure, arrows = back/next,
h = hide the crosshair.
"""
import argparse, json, os, re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("--out-name", default="judge"); ap.add_argument("--port", type=int, default=8770)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
out = Path(cfg["out"]) / a.out_name
data = json.loads((out / "points.json").read_text())
ans_path = out / "answers.json"
answers = json.loads(ans_path.read_text()) if ans_path.exists() else {}
labels = [c["name"] for c in data["meta"]["classes"]] + ["other", "unsure"]
public = {"meta": {k: data["meta"][k] for k in ("classes", "zoom", "mid")},
          "points": [{"id": p["id"], "fx": (p["x"] + 0.5) / p["w"], "fy": (p["y"] + 0.5) / p["h"]} for p in data["points"]]}

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Pixel judge</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#d9d9d4;--acc:#1f6feb}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecece8;--muted:#9a9a94;--card:#222220;--line:#3a3a37;--acc:#58a6ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif}
main{max-width:1280px;margin:0 auto;padding:16px}
header{display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
h1{font-size:18px;margin:0} .muted{color:var(--muted)}
.bar{height:6px;background:var(--line);border-radius:3px;margin:8px 0 14px}
.bar>div{height:100%;background:var(--acc);border-radius:3px;width:0}
.views{display:flex;gap:10px;flex-wrap:wrap}
.view{position:relative;line-height:0;background:#000;max-width:100%}
.view img{max-width:100%;height:auto}
.view svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.cap{font-size:12px;color:var(--muted);margin-top:4px}
.btns{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 8px}
button{font:inherit;padding:10px 14px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:8px;cursor:pointer;text-align:left}
button:hover{border-color:var(--acc)} button.on{border-color:var(--acc);box-shadow:0 0 0 2px var(--acc) inset}
button small{display:block;color:var(--muted);font-size:12px;max-width:220px}
kbd{font:12px ui-monospace,monospace;border:1px solid var(--line);border-radius:4px;padding:0 4px;margin-right:6px}
.nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#done{display:none;padding:12px;border:1px solid var(--acc);border-radius:8px;margin:12px 0}
</style></head><body><main>
<header><h1>Which class is the pixel at the centre of the crosshair?</h1>
<span class="muted" id="prog"></span></header>
<div class="bar"><div id="barfill"></div></div>
<div id="done">All points answered. Answers are saved; score them with eval/judge_score.py. You can still review and change answers.</div>
<div class="muted">Judge the surface you see exactly at the centre (the tree crown, not the ground under it). Use <b>other</b> for anything outside the classes (water, pole, fence, person, ...), <b>unsure</b> if you cannot tell.</div>
<div class="views" style="margin-top:12px">
 <div><div class="view" id="vz"><img id="iz"><svg id="sz"></svg></div><div class="cap">zoom 5x</div></div>
 <div><div class="view" id="vm"><img id="im"><svg id="sm"></svg></div><div class="cap">surroundings 1:1 (box = zoom area)</div></div>
 <div><div class="view" id="vf"><img id="if"><svg id="sf"></svg></div><div class="cap">whole photo</div></div>
</div>
<div class="btns" id="btns"></div>
<div class="nav"><button id="prev"><kbd>&larr;</kbd>back</button><button id="next"><kbd>&rarr;</kbd>skip</button>
<button id="nextopen">next unanswered</button><span class="muted"><kbd>h</kbd>hide crosshair</span><span class="muted" id="state"></span></div>
</main><script>
let P=[],M={},A={},cur=0,hide=false;const L=%LABELS%;
const keyOf=(l,i)=>l==="other"?"o":l==="unsure"?"u":String(i+1);
const NS="http://www.w3.org/2000/svg";
function cross(svg,w,h,cx,cy,gap,len,box){svg.setAttribute("viewBox",`0 0 ${w} ${h}`);svg.innerHTML="";if(hide)return;
 const add=(t,at)=>{const e=document.createElementNS(NS,t);for(const k in at)e.setAttribute(k,at[k]);svg.appendChild(e)};
 for(const [c,sw] of [["#000",4],["#ffeb3b",1.6]]){
  for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]])add("line",{x1:cx+dx*gap,y1:cy+dy*gap,x2:cx+dx*(gap+len),y2:cy+dy*(gap+len),stroke:c,"stroke-width":sw});
  if(box)add("rect",{x:cx-box/2,y:cy-box/2,width:box,height:box,fill:"none",stroke:c,"stroke-width":sw});}}
function show(){const p=P[cur];if(!p)return;const z=M.zoom[0]*M.zoom[1],m=M.mid;
 for(const [k,s] of [["iz","zoom"],["im","mid"],["if","full"]])document.getElementById(k).src=`crops/${p.id}_${s}.jpg`;
 cross(document.getElementById("sz"),z,z,z/2,z/2,M.zoom[1]*2,40);
 cross(document.getElementById("sm"),m,m,m/2,m/2,M.zoom[0]/2+6,30,M.zoom[0]);
 const fi=document.getElementById("if");const draw=()=>{const w=fi.naturalWidth,h=fi.naturalHeight;cross(document.getElementById("sf"),w,h,p.fx*w,p.fy*h,6,18)};
 fi.complete&&fi.naturalWidth?draw():fi.onload=draw;
 document.querySelectorAll("#btns button").forEach(b=>b.classList.toggle("on",A[p.id]===b.dataset.l));
 const n=Object.keys(A).length;document.getElementById("prog").textContent=`point ${cur+1} of ${P.length} · ${n} answered`;
 document.getElementById("barfill").style.width=(100*n/P.length)+"%";
 document.getElementById("state").textContent=A[p.id]?`answer: ${A[p.id]}`:"";
 document.getElementById("done").style.display=n===P.length?"block":"none";}
function firstOpen(from){for(let k=0;k<P.length;k++){const j=(from+k)%P.length;if(!(P[j].id in A))return j}return -1}
async function answer(l){const p=P[cur];A[p.id]=l;show();
 const r=await fetch("answer",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:p.id,label:l})});
 if(!r.ok){alert("Saving failed: "+r.status);return}
 const j=firstOpen(cur+1);if(j>=0){cur=j;show()}}
function go(d){cur=(cur+d+P.length)%P.length;show()}
(async()=>{const d=await (await fetch("points.json")).json();P=d.points;M=d.meta;A=await (await fetch("answers.json")).json();
 const hint={};for(const c of M.classes)hint[c.name]=c.prompts.join(", ");hint.other="water, pole, fence, person, anything else";hint.unsure="cannot tell";
 const B=document.getElementById("btns");L.forEach((l,i)=>{const b=document.createElement("button");b.dataset.l=l;
  b.innerHTML=`<kbd>${keyOf(l,i)}</kbd><b>${l}</b><small>${hint[l]||""}</small>`;b.onclick=()=>answer(l);B.appendChild(b)});
 document.getElementById("prev").onclick=()=>go(-1);document.getElementById("next").onclick=()=>go(1);
 document.getElementById("nextopen").onclick=()=>{const j=firstOpen(cur);if(j>=0){cur=j;show()}};
 const j=firstOpen(0);cur=j<0?0:j;show();})();
addEventListener("keydown",e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;const k=e.key.toLowerCase();
 if(k==="arrowleft")go(-1);else if(k==="arrowright")go(1);else if(k==="h"){hide=!hide;show()}
 else{const i=L.findIndex((l,i)=>keyOf(l,i)===k);if(i>=0)answer(L[i])}});
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, body, ctype, code=200):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            return self._send(PAGE.replace("%LABELS%", json.dumps(labels)).encode(), "text/html; charset=utf-8")
        if p == "/points.json":
            return self._send(json.dumps(public).encode(), "application/json")
        if p == "/answers.json":
            return self._send(json.dumps(answers).encode(), "application/json")
        m = re.fullmatch(r"/crops/(\d+_(zoom|mid|full)\.jpg)", p)
        if m and (out / "crops" / m[1]).exists():
            return self._send((out / "crops" / m[1]).read_bytes(), "image/jpeg")
        self._send(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.path != "/answer":
            return self._send(b"not found", "text/plain", 404)
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if d.get("label") not in labels or not any(p["id"] == d.get("id") for p in data["points"]):
            return self._send(b"bad answer", "text/plain", 400)
        answers[str(d["id"])] = d["label"]
        tmp = ans_path.with_suffix(".tmp"); tmp.write_text(json.dumps(answers, indent=0)); os.replace(tmp, ans_path)
        self._send(b"{}", "application/json")

    def log_message(self, *args):
        pass


print(f"{len(data['points'])} points, {len(answers)} answered -> http://127.0.0.1:{a.port}/  (Ctrl+C to stop)", flush=True)
HTTPServer(("127.0.0.1", a.port), H).serve_forever()
