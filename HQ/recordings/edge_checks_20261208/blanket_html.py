"""blanket_300.json + chain_edges_300.json -> rotatable 3D page: edges, and per object the solid
(hidden from both cameras, inside a closed outline) and the fog (only bridged by the taut blanket).
Usage: python blanket_html.py   (in this folder) -> blanket_300_3d.html"""
import json
B = json.load(open("blanket_300.json")); C = json.load(open("chain_edges_300.json"))
r3 = lambda V: [[round(x, 3) for x in q] for q in V]
d = dict(cams=C["cams"], edges=[e["p"] for e in C["edges"]], spikes=[q["p"][::2] + [q["p"][-1]] for q in B["spikes"]],
         objs=[dict(ch=o["chains"], top=round(o["zmax"], 3), sd=round(o["sd"], 3), solid=round(o["solid"] * 1e3, 2), fog=round(o["fogv"] * 1e3, 2),
                    sv=r3(o["sv"]), sf=o["sf"], fv=r3(o["fv"]), ff=o["ff"]) for o in B["objects"] if o["vol"] > 1e-5])
html = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Tick 300: blankets from both cameras</title>
<style>body{margin:0;font:13px system-ui,sans-serif;background:#fafaf8;color:#222}
#bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:8px 12px;border-bottom:1px solid #ddd}#bar label{display:flex;gap:6px;align-items:center}
#wrap{position:relative}canvas{display:block;width:100%;height:calc(100vh - 90px);cursor:grab}
#tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #bbb;border-radius:4px;padding:4px 7px;font-size:12px;display:none;white-space:nowrap}
#legend{padding:6px 12px;font-size:12px;color:#555}</style></head><body>
<div id="bar"><label><input id="so" type="checkbox" checked> solid (hidden from both cameras, inside a closed outline)</label>
<label><input id="fo" type="checkbox" checked> fog (hidden from both, but only bridged by the taut blanket)</label>
<label><input id="sp" type="checkbox" checked> spikes (red: edges with no face attached; they poke through the blanket)</label>
<label><input id="ed" type="checkbox"> all edges</label></div>
<div id="wrap"><canvas id="c"></canvas><div id="tip"></div></div>
<div id="legend">Each object has its own colour. Drag to turn, wheel to zoom, hover an object for its numbers. Grid: 50 cm. Grey squares: cameras.</div>
<script>
const D=__DATA__;const cv=document.getElementById('c'),ctx=cv.getContext('2d'),tip=document.getElementById('tip');
let yaw=-0.6,pitch=0.9,zoom=1.5,drag=null,hov=null;const cx=-0.4,cy=-0.1;
const pal=['#2a78d6','#e0702a','#1f9e6e','#c23b7a','#7a5ad8','#b08a1e','#2aa3b8','#d6453d','#5f7f2a','#8c5a3c'];
D.objs.forEach((o,i)=>o.col=pal[i%pal.length]);
function proj(x,y,z){x-=cx;y-=cy;const a=Math.cos(yaw),b=Math.sin(yaw);let X=x*a-y*b,Y=x*b+y*a;
 const cp=Math.cos(pitch),sp=Math.sin(pitch);let Yd=Y*cp-z*sp,Z=Y*sp+z*cp;const s=Math.min(cv.width,cv.height)*0.38*zoom,f=4/(4+Yd);
 return[cv.width/2+X*s*f,cv.height/2-Z*s*f,Yd]}
function draw(){const r=window.devicePixelRatio||1;cv.width=cv.clientWidth*r;cv.height=cv.clientHeight*r;ctx.clearRect(0,0,cv.width,cv.height);
 ctx.strokeStyle='#e2e2dc';ctx.lineWidth=r;
 for(let g=-1.5;g<=0.5001;g+=0.5){let a=proj(g,-1,0),b=proj(g,0.6,0);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}
 for(let g=-1;g<=0.6001;g+=0.5){let a=proj(-1.5,g,0),b=proj(0.5,g,0);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}
 for(const c of D.cams){const p=proj(...c.c);ctx.fillStyle='#888';ctx.fillRect(p[0]-5*r,p[1]-5*r,10*r,10*r);}
 const tris=[];D.vis=[];
 for(const o of D.objs){for(const [k,on,al] of [['s','so',.55],['f','fo',.13]]){if(!document.getElementById(on).checked)continue;
  const V=o[k+'v'].map(q=>proj(...q));for(const t of o[k+'f']){const a=V[t[0]],b=V[t[1]],c=V[t[2]];tris.push([(a[2]+b[2]+c[2])/3,a,b,c,o,al*(hov===o?1.4:1)]);}
  for(const v of V)D.vis.push([v[0]/r,v[1]/r,o]);}}
 tris.sort((p,q)=>q[0]-p[0]);
 for(const [_,a,b,c,o,al] of tris){ctx.globalAlpha=Math.min(al,.9);ctx.fillStyle=o.col;ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1]);ctx.closePath();ctx.fill();}
 ctx.globalAlpha=1;
 if(document.getElementById('sp').checked){ctx.strokeStyle='#d62728';ctx.lineWidth=2*r;for(const P of D.spikes){ctx.beginPath();P.forEach((q,i)=>{const p=proj(...q);i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])});ctx.stroke();}}
 if(document.getElementById('ed').checked){ctx.strokeStyle='#222';ctx.lineWidth=1.3*r;for(const P of D.edges){ctx.beginPath();P.forEach((q,i)=>{const p=proj(...q);i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])});ctx.stroke();}}}
cv.onmousedown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];cv.style.cursor='grabbing'};window.onmouseup=()=>{drag=null;cv.style.cursor='grab'};
cv.onmousemove=e=>{if(drag){yaw=drag[2]+(e.clientX-drag[0])*0.01;pitch=Math.max(0,Math.min(1.57,drag[3]+(e.clientY-drag[1])*0.01));draw();return;}
 const b=cv.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;let best=null,bd=400;for(const v of D.vis||[]){const d=(v[0]-x)**2+(v[1]-y)**2;if(d<bd){bd=d;best=v}}
 const o=best?best[2]:null;if(o!==hov){hov=o;draw();}
 if(o){tip.style.display='block';tip.style.left=(x+12)+'px';tip.style.top=(y+8)+'px';
  tip.textContent=`chains ${o.ch.join(', ')}: top ${Math.round(o.top*100)} cm (edge heights ± ${(o.sd*100).toFixed(1)} cm, median 1 sd); solid ${o.solid} L, fog ${o.fog} L`;}else tip.style.display='none';};
cv.onmouseleave=()=>{tip.style.display='none';hov=null;draw()};cv.onwheel=e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*0.001);draw()};
for(const id of['so','fo','sp','ed'])document.getElementById(id).oninput=draw;window.onresize=draw;draw();
</script></body></html>"""
open("blanket_300_3d.html", "w", encoding="utf-8").write(html.replace("__DATA__", json.dumps(d, separators=(",", ":"))))
