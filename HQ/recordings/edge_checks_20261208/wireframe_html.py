"""Turn outline_match_300.json into a self-contained, rotatable 3D page."""
import json, sys
d = json.load(open(sys.argv[1]))
html = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Tick 300: edges and corners matched between the cameras</title>
<style>
body{margin:0;font:13px system-ui,sans-serif;background:#fafaf8;color:#222}
#bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:8px 12px;border-bottom:1px solid #ddd}
#bar label{display:flex;gap:6px;align-items:center}
#wrap{position:relative}
canvas{display:block;width:100%;height:calc(100vh - 120px);cursor:grab}
#tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #bbb;border-radius:4px;padding:4px 7px;font-size:12px;display:none;white-space:nowrap}
#legend{padding:6px 12px;font-size:12px;color:#555}
.sw{display:inline-block;width:22px;height:4px;border-radius:2px;vertical-align:middle;margin:0 4px 0 10px}
</style></head><body>
<div id="bar">
 <label>Keep runs whose best miss is at most <input id="q" type="range" min="0.25" max="2" step="0.25" value="0.5"> <b id="qv"></b> sigma</label>
 <label><input id="two" type="checkbox"> runs where two heights fit</label>
 <label><input id="unc" type="checkbox" checked> height uncertainty (vertical bar, 1 sd)</label>
 <label><input id="cor" type="checkbox"> corners (mostly chance, see note)</label>
 <span id="count"></span>
</div>
<div id="wrap"><canvas id="c"></canvas><div id="tip"></div></div>
<div id="legend">Height: <span class="sw" style="background:#9ecae1"></span>floor 0-2 cm<span class="sw" style="background:#4292c6"></span>3-8 cm<span class="sw" style="background:#2166ac"></span>8-20 cm<span class="sw" style="background:#08306b"></span>over 20 cm<span class="sw" style="background:#c51b7d"></span>two heights fit (drawn at the better one)
&nbsp;·&nbsp; grey squares = cameras &nbsp;·&nbsp; floor grid 50 cm &nbsp;·&nbsp; drag to turn, wheel to zoom, hover a run for its numbers.
<br>Each line is one run of about 10 edge pixels from cam1, placed at the height where cam2 sees it. sigma = 1.21 px, the typical leftover miss of a correctly warped pixel.
Corners: shifting cam2's corners 37 px sideways (so none can truly match) still "matches" 299 of 1263 cam1 corners within 0.5 sigma, against 423 for the real ones, so most corner matches are coincidence.</div>
<script>
const D=__DATA__;
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),tip=document.getElementById('tip');
let yaw=-0.6,pitch=0.9,zoom=1.5,drag=null,hov=null;
const cx=-0.7,cy=-0.2;
function col(z,two){if(two)return'#c51b7d';return z<=.02?'#9ecae1':z<=.08?'#4292c6':z<=.2?'#2166ac':'#08306b'}
function proj(x,y,z){x-=cx;y-=cy;const cyw=Math.cos(yaw),syw=Math.sin(yaw);let X=x*cyw-y*syw,Y=x*syw+y*cyw;
 const cp=Math.cos(pitch),sp=Math.sin(pitch);let Yd=Y*cp-z*sp,Z=Y*sp+z*cp; // Yd toward viewer depth
 const s=Math.min(cv.width,cv.height)*0.38*zoom, f=4/(4+Yd);
 return[cv.width/2+X*s*f, cv.height/2-Z*s*f, Yd]}
function draw(){
 const r=window.devicePixelRatio||1;cv.width=cv.clientWidth*r;cv.height=cv.clientHeight*r;ctx.setTransform(1,0,0,1,0,0);
 ctx.clearRect(0,0,cv.width,cv.height);ctx.lineCap='round';
 const q=+document.getElementById('q').value,two=document.getElementById('two').checked,unc=document.getElementById('unc').checked,cor=document.getElementById('cor').checked;
 document.getElementById('qv').textContent=q.toFixed(2);
 ctx.strokeStyle='#e2e2dc';ctx.lineWidth=1*r;
 for(let g=-2;g<=0.5001;g+=0.5){let a=proj(g,-1,0),b=proj(g,0.6,0);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}
 for(let g=-1;g<=0.6001;g+=0.5){let a=proj(-2,g,0),b=proj(0.5,g,0);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}
 for(const c of D.cams){const p=proj(...c.c),e=proj(c.c[0]+.3*c.l[0],c.c[1]+.3*c.l[1],c.c[2]+.3*c.l[2]);
  ctx.fillStyle='#888';ctx.fillRect(p[0]-5*r,p[1]-5*r,10*r,10*r);ctx.strokeStyle='#888';ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(e[0],e[1]);ctx.stroke();}
 let n=0;D.vis=[];
 for(const R of D.runs){const [x0,y0,z0,x1,y1,z1,x2,y2,z2,z,sd,tw,cost]=R;if(cost>q||(tw&&!two))continue;n++;
  const a=proj(x0,y0,z0),m=proj(x1,y1,z1),b=proj(x2,y2,z2);
  if(unc&&!tw){const lo=proj(x1,y1,Math.max(0,z-sd)),hi=proj(x1,y1,z+sd);ctx.strokeStyle='rgba(120,120,120,.35)';ctx.lineWidth=1*r;ctx.beginPath();ctx.moveTo(lo[0],lo[1]);ctx.lineTo(hi[0],hi[1]);ctx.stroke();}
  ctx.strokeStyle=col(z,tw);ctx.lineWidth=(hov===R?5:3)*r;ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(m[0],m[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();D.vis.push([m[0]/r,m[1]/r,R]);}
 if(cor){for(const C of D.corners){const p=proj(C[0],C[1],C[2]);ctx.strokeStyle='#d95f02';ctx.lineWidth=1*r;ctx.beginPath();ctx.arc(p[0],p[1],3*r,0,7);ctx.stroke();}}
 document.getElementById('count').textContent=n+' runs shown of '+D.runs.length+' seen by cam2 (2351 traced)';}
cv.onmousedown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];cv.style.cursor='grabbing'};
window.onmouseup=()=>{drag=null;cv.style.cursor='grab'};
cv.onmousemove=e=>{if(drag){yaw=drag[2]+(e.clientX-drag[0])*0.01;pitch=Math.max(0,Math.min(1.57,drag[3]+(e.clientY-drag[1])*0.01));draw();return;}
 const b=cv.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;let best=null,bd=64;
 for(const v of D.vis||[]){const d=(v[0]-x)**2+(v[1]-y)**2;if(d<bd){bd=d;best=v}}
 const R=best?best[2]:null;if(R!==hov){hov=R;draw();}
 if(R){tip.style.display='block';tip.style.left=(x+12)+'px';tip.style.top=(y+8)+'px';
  tip.textContent=`height ${Math.round(R[9]*100)} cm ± ${(R[10]*100).toFixed(1)} (1 sd)${R[11]?' — another height fits about as well':''}; best miss ${R[12].toFixed(2)} sigma`;}else tip.style.display='none';};
cv.onmouseleave=()=>{tip.style.display='none';hov=null;draw()};
cv.onwheel=e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*0.001);draw()};
for(const id of['q','two','unc','cor'])document.getElementById(id).oninput=draw;
window.onresize=draw;draw();
</script></body></html>"""
open(sys.argv[2], "w", encoding="utf-8").write(html.replace("__DATA__", json.dumps(d, separators=(",", ":"))))
