"""chain_edges_300.json -> rotatable 3D page of the joined edges."""
import json, sys
d = json.load(open(sys.argv[1]))
html = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Tick 300: edges joined from runs, built from both cameras</title>
<style>
body{margin:0;font:13px system-ui,sans-serif;background:#fafaf8;color:#222}
#bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:8px 12px;border-bottom:1px solid #ddd}
#bar label{display:flex;gap:6px;align-items:center}
#wrap{position:relative}
canvas{display:block;width:100%;height:calc(100vh - 110px);cursor:grab}
#tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #bbb;border-radius:4px;padding:4px 7px;font-size:12px;display:none;white-space:nowrap}
#legend{padding:6px 12px;font-size:12px;color:#555}
.sw{display:inline-block;width:22px;height:4px;border-radius:2px;vertical-align:middle;margin:0 4px 0 10px}
</style></head><body>
<div id="bar">
 <label><input id="unc" type="checkbox"> height uncertainty (vertical bar, 1 sd, at each corner point)</label>
 <label><input id="drop" type="checkbox" checked> drop lines to the floor</label>
 <label><input id="gh" type="checkbox" checked> too-close-to-call edges: show the other placement too</label>
 <span id="count"></span>
</div>
<div id="wrap"><canvas id="c"></canvas><div id="tip"></div></div>
<div id="legend">Height: <span class="sw" style="background:#9ecae1"></span>floor 0-2 cm<span class="sw" style="background:#4292c6"></span>3-8 cm<span class="sw" style="background:#2166ac"></span>8-20 cm<span class="sw" style="background:#08306b"></span>over 20 cm<span class="sw" style="background:#e6550d"></span>too close to call (dashed; dotted = its other placement)
&nbsp;·&nbsp; thin grey drop lines show where a raised edge sits over the floor &nbsp;·&nbsp; grey squares = cameras &nbsp;·&nbsp; floor grid 50 cm &nbsp;·&nbsp; drag to turn, wheel to zoom, hover an edge.
<br>Each line is one edge: neighbouring runs whose heights agree were joined, each pixel's position averaged with its partner pixel in cam2, then straightened to within one pixel's size at that distance.</div>
<script>
const D=__DATA__;
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),tip=document.getElementById('tip');
let yaw=-0.6,pitch=0.9,zoom=1.5,drag=null,hov=null;const cx=-0.7,cy=-0.2;
function col(z){return z<=.02?'#9ecae1':z<=.08?'#4292c6':z<=.2?'#2166ac':'#08306b'}
function proj(x,y,z){x-=cx;y-=cy;const a=Math.cos(yaw),b=Math.sin(yaw);let X=x*a-y*b,Y=x*b+y*a;
 const cp=Math.cos(pitch),sp=Math.sin(pitch);let Yd=Y*cp-z*sp,Z=Y*sp+z*cp;const s=Math.min(cv.width,cv.height)*0.38*zoom,f=4/(4+Yd);
 return[cv.width/2+X*s*f,cv.height/2-Z*s*f]}
function draw(){const r=window.devicePixelRatio||1;cv.width=cv.clientWidth*r;cv.height=cv.clientHeight*r;ctx.clearRect(0,0,cv.width,cv.height);ctx.lineCap='round';ctx.lineJoin='round';
 const unc=document.getElementById('unc').checked,drop=document.getElementById('drop').checked;
 ctx.strokeStyle='#e2e2dc';ctx.lineWidth=r;
 for(let g=-2;g<=0.5001;g+=0.5){let a=proj(g,-1,0),b=proj(g,0.6,0);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();}
 for(let g=-1;g<=0.6001;g+=0.5){let a=proj(-2,g,0),b=proj(0.5,g,0);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();}
 for(const c of D.cams){const p=proj(...c.c),e=proj(c.c[0]+.3*c.l[0],c.c[1]+.3*c.l[1],c.c[2]+.3*c.l[2]);ctx.fillStyle='#888';ctx.fillRect(p[0]-5*r,p[1]-5*r,10*r,10*r);ctx.strokeStyle='#888';ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...e);ctx.stroke();}
 D.vis=[];
 for(const E of D.edges){const P=E.p;
  if(drop){ctx.strokeStyle='rgba(150,150,150,.25)';ctx.lineWidth=r;for(const q of P){if(q[2]<=.02)continue;const a=proj(q[0],q[1],0),b=proj(...q);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();}}
  if(unc){ctx.strokeStyle='rgba(200,80,0,.45)';ctx.lineWidth=r;for(const q of P){const a=proj(q[0],q[1],Math.max(0,q[2]-E.sd)),b=proj(q[0],q[1],q[2]+E.sd);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();}}
  ctx.lineWidth=(hov===E?5:3)*r;ctx.setLineDash(E.nunc?[6*r,5*r]:[]);
  for(let k=0;k+1<P.length;k++){const a=proj(...P[k]),b=proj(...P[k+1]);ctx.strokeStyle=E.nunc?'#e6550d':col((P[k][2]+P[k+1][2])/2);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();D.vis.push([(a[0]+b[0])/2/r,(a[1]+b[1])/2/r,E]);}
  if(E.nunc&&document.getElementById('gh').checked){ctx.strokeStyle='rgba(230,85,13,.45)';ctx.lineWidth=2*r;ctx.setLineDash([2*r,4*r]);
   for(const G of E.ghost){const a=proj(...G[0]),m=proj(...G[1]),b=proj(...G[2]);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...m);ctx.lineTo(...b);ctx.stroke();}}
  ctx.setLineDash([]);}
 document.getElementById('count').textContent=D.edges.length+' edges, '+D.edges.reduce((s,e)=>s+e.p.length,0)+' corner points';}
cv.onmousedown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];cv.style.cursor='grabbing'};window.onmouseup=()=>{drag=null;cv.style.cursor='grab'};
cv.onmousemove=e=>{if(drag){yaw=drag[2]+(e.clientX-drag[0])*0.01;pitch=Math.max(0,Math.min(1.57,drag[3]+(e.clientY-drag[1])*0.01));draw();return;}
 const b=cv.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;let best=null,bd=100;for(const v of D.vis||[]){const d=(v[0]-x)**2+(v[1]-y)**2;if(d<bd){bd=d;best=v}}
 const E=best?best[2]:null;if(E!==hov){hov=E;draw();}
 if(E){const zs=E.p.map(q=>q[2]);tip.style.display='block';tip.style.left=(x+12)+'px';tip.style.top=(y+8)+'px';
  tip.textContent=`${E.n} runs joined; height ${Math.round(Math.min(...zs)*100)}-${Math.round(Math.max(...zs)*100)} cm, ± ${(E.sd*100).toFixed(1)} (1 sd, mean over its runs); ${Math.round(E.both*100)}% of its pixels averaged with a cam2 partner${E.nunc?` - TOO CLOSE TO CALL: ${E.nunc} runs; this placement ${Math.round(E.unc*100)}% likely, the dotted one ${100-Math.round(E.unc*100)}%`:''}`;}else tip.style.display='none';};
cv.onmouseleave=()=>{tip.style.display='none';hov=null;draw()};cv.onwheel=e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*0.001);draw()};
for(const id of['unc','drop','gh'])document.getElementById(id).oninput=draw;window.onresize=draw;draw();
</script></body></html>"""
open(sys.argv[2], "w", encoding="utf-8").write(html.replace("__DATA__", json.dumps(d, separators=(",", ":"))))
