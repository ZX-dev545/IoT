"""blanket_robot_300.json -> rotatable 3D page with a slider over robot positions: wrapping edges in
their object's colour, spikes red, the robot's own edges grey, solid strong, fog faint, robot as a box.
Usage: python blanket_robot_html.py   (in this folder) -> blanket_robot_300_3d.html"""
import json
B = json.load(open("blanket_robot_300.json"))
r3 = lambda V: [[round(x, 3) for x in q] for q in V]
d = dict(cams=B["cams"], body=B["body"], pos=[dict(robot=p["robot"], yaw=p["yaw"],
         lines=[[l["k"][0], l["o"], r3(l["p"])] for l in p["lines"]],
         objs=[dict(o=o["o"], top=round(o["top"], 3), solid=o["solid"], fog=o["fog"], sv=r3(o["sv"]), sf=o["sf"], fv=r3(o["fv"]), ff=o["ff"]) for o in p["objs"]])
         for p in B["positions"]])
html = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Tick 300: blankets fired from the robot</title>
<style>body{margin:0;font:13px system-ui,sans-serif;background:#fafaf8;color:#222}
#bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:8px 12px;border-bottom:1px solid #ddd}#bar label{display:flex;gap:6px;align-items:center}
#wrap{position:relative}canvas{display:block;width:100%;height:calc(100vh - 110px);cursor:grab}
#tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #bbb;border-radius:4px;padding:4px 7px;font-size:12px;display:none;white-space:nowrap}
#legend{padding:6px 12px;font-size:12px;color:#555}</style></head><body>
<div id="bar"><label>robot position <input id="pos" type="range" min="0" value="0" step="1"> <span id="pl"></span></label>
<label><input id="so" type="checkbox" checked> solid</label><label><input id="fo" type="checkbox" checked> fog</label>
<label><input id="wr" type="checkbox" checked> wrapping edges</label><label><input id="sp" type="checkbox" checked> spikes</label></div>
<div id="wrap"><canvas id="c"></canvas><div id="tip"></div></div>
<div id="legend">Blankets leave the robot (black dot, at its sensor height) and wrap round each object's edges. Solid (strong): hidden from the robot's blanket and from both cameras. Fog (faint): hidden from both cameras, in front of the robot's blanket. Edge colours: object colour = wraps the blanket; red = spike (free end pointing along the robot's line of sight, pokes through); grey = the robot's own. Position 1 is where the robot really is; the rest are a drive round box 1. Drag to turn, wheel to zoom, hover an object for its numbers. Grid 50 cm.</div>
<script>
const D=__DATA__;const cv=document.getElementById('c'),ctx=cv.getContext('2d'),tip=document.getElementById('tip'),sl=document.getElementById('pos');sl.max=D.pos.length-1;
let yaw=-0.6,pitch=0.9,zoom=1.5,drag=null,hov=null;const cx=-0.4,cy=-0.1;
const pal=['#2a78d6','#e0702a','#1f9e6e','#7a5ad8','#c23b7a','#2aa3b8','#b08a1e','#5f7f2a','#8c5a3c','#3d45d6'];const col=o=>pal[o%pal.length];
function proj(x,y,z){x-=cx;y-=cy;const a=Math.cos(yaw),b=Math.sin(yaw);let X=x*a-y*b,Y=x*b+y*a;
 const cp=Math.cos(pitch),sp=Math.sin(pitch);let Yd=Y*cp-z*sp,Z=Y*sp+z*cp;const s=Math.min(cv.width,cv.height)*0.38*zoom,f=4/(4+Yd);
 return[cv.width/2+X*s*f,cv.height/2-Z*s*f,Yd]}
function line(P,c,w){ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();P.forEach((q,i)=>{const p=proj(...q);i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])});ctx.stroke();}
function draw(){const r=window.devicePixelRatio||1;cv.width=cv.clientWidth*r;cv.height=cv.clientHeight*r;ctx.clearRect(0,0,cv.width,cv.height);
 const S=D.pos[+sl.value];document.getElementById('pl').textContent=`${+sl.value+1} of ${D.pos.length}${+sl.value?'':' (where it really is)'}: (${S.robot[0].toFixed(2)}, ${S.robot[1].toFixed(2)}) m`;
 ctx.strokeStyle='#e2e2dc';ctx.lineWidth=r;
 for(let g=-1.5;g<=0.5001;g+=0.5)line([[g,-1,0],[g,0.6,0]],'#e2e2dc',r);for(let g=-1;g<=0.6001;g+=0.5)line([[-1.5,g,0],[0.5,g,0]],'#e2e2dc',r);
 for(const c of D.cams){const p=proj(...c.c);ctx.fillStyle='#888';ctx.fillRect(p[0]-5*r,p[1]-5*r,10*r,10*r);}
 const tris=[];D.vis=[];
 for(const o of S.objs){for(const [k,on,al] of [['s','so',.55],['f','fo',.13]]){if(!document.getElementById(on).checked)continue;
  const V=o[k+'v'].map(q=>proj(...q));for(const t of o[k+'f']){const a=V[t[0]],b=V[t[1]],c=V[t[2]];tris.push([(a[2]+b[2]+c[2])/3,a,b,c,o,al*(hov===o?1.4:1)]);}
  for(const v of V)D.vis.push([v[0]/r,v[1]/r,o]);}}
 tris.sort((p,q)=>q[0]-p[0]);
 for(const [_,a,b,c,o,al] of tris){ctx.globalAlpha=Math.min(al,.9);ctx.fillStyle=col(o.o);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1]);ctx.closePath();ctx.fill();}
 ctx.globalAlpha=1;
 for(const [k,o,P] of S.lines){if(k==='w'&&document.getElementById('wr').checked)line(P,col(o),2*r);else if(k==='s'&&document.getElementById('sp').checked)line(P,'#d62728',2.5*r);else if(k==='r')line(P,'#999',1.5*r);}
 const [L,W,H]=D.body,c=Math.cos(S.yaw),s=Math.sin(S.yaw),[x,y]=S.robot;const cn=[[L/2,W/2],[L/2,-W/2],[-L/2,-W/2],[-L/2,W/2]].map(([a,b])=>[x+c*a-s*b,y+s*a+c*b]);
 for(const z of[0,H])line([...cn,cn[0]].map(q=>[q[0],q[1],z]),'#333',1.2*r);for(const q of cn)line([[q[0],q[1],0],[q[0],q[1],H]],'#333',1.2*r);
 const e=proj(...S.robot);ctx.fillStyle='#000';ctx.beginPath();ctx.arc(e[0],e[1],4*r,0,7);ctx.fill();}
cv.onmousedown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];cv.style.cursor='grabbing'};window.onmouseup=()=>{drag=null;cv.style.cursor='grab'};
cv.onmousemove=e=>{if(drag){yaw=drag[2]+(e.clientX-drag[0])*0.01;pitch=Math.max(0,Math.min(1.57,drag[3]+(e.clientY-drag[1])*0.01));draw();return;}
 const b=cv.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;let best=null,bd=400;for(const v of D.vis||[]){const d=(v[0]-x)**2+(v[1]-y)**2;if(d<bd){bd=d;best=v}}
 const o=best?best[2]:null;if(o!==hov){hov=o;draw();}
 if(o){tip.style.display='block';tip.style.left=(x+12)+'px';tip.style.top=(y+8)+'px';tip.textContent=`object ${o.o}: top ${Math.round(o.top*100)} cm; solid ${o.solid.toFixed(2)} L, fog ${o.fog.toFixed(2)} L`;}else tip.style.display='none';};
cv.onmouseleave=()=>{tip.style.display='none';hov=null;draw()};cv.onwheel=e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*0.001);draw()};
for(const id of['pos','so','fo','wr','sp'])document.getElementById(id).oninput=draw;window.onresize=draw;draw();
</script></body></html>"""
open("blanket_robot_300_3d.html", "w", encoding="utf-8").write(html.replace("__DATA__", json.dumps(d, separators=(",", ":"))))
