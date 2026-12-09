// HQ dashboard (7 Dec 2026).
//
// Threads and latency: everything here is driven by the browser, never by HQ's loop.
// - The scene is polled every 250 ms with at most one request in flight and a time-out; the
//   server answers 204 while the scene is unchanged (?since=), so a slow link carries each
//   scene once. A late or failed poll changes only the status pill.
// - Camera pictures load through one Image per camera, never queued: when one arrives and a
//   newer one exists, only the newest is fetched.
// - The 3D view renders every display frame from what it already has; switching views, modes
//   and layers is local (no request), so it is instant however far away HQ is.
// - The developer console is fetched only while the developer view is open.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ------------------------------------------------------------------ helpers
const $ = (s, el = document) => el.querySelector(s);
const esc = t => String(t ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ok = v => v !== null && v !== undefined && Number.isFinite(+v);
const f = (v, d = 2) => ok(v) ? (+v).toFixed(d) : "–";
const pct1 = v => ok(v) ? `${(100 * v).toFixed(v < 0.1 ? 1 : 0)}%` : "–";
const pct = v => ok(v) ? `${Math.round(100 * v)}%` : "–";
const deg = r => ok(r) ? `${Math.round(r * 180 / Math.PI)}°` : "–";
const el = html => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; };
// A corner's uncertainty sphere: relative to the robot and cut by the robot's own evidence
// when HQ sent that (point = [x, y, z, conf, abs sigma, rel sigma after cut, dx, dy, dz, cut, p]),
// else the absolute one.
const haloOf = q => q.length > 9 ? { r: q[5], c: [q[0] + q[6], q[1] + q[7], q[2] + q[8]], cut: q[9] } : { r: q[4] ?? 0, c: [q[0], q[1], q[2]], cut: 0 };
// Several facts side by side: one label each (no separator characters).
const chips = (...xs) => `<span class="lbls">${xs.flat().filter(x => x != null && x !== false && x !== "").map(x => `<span class="lbl">${x}</span>`).join("")}</span>`;
const ago = s => !ok(s) ? "–" : s < 1 ? `${(s * 1000).toFixed(0)} ms` : s < 90 ? `${s.toFixed(1)} s` : `${Math.round(s / 60)} min`;

// ------------------------------------------------------------------ state
const st = {
  S: null, gotAt: 0, lastPollOk: 0, rtt: null, fails: 0, sceneT: null,
  mode: localStorage.getItem("hq.mode") || "mission",
  main: localStorage.getItem("hq.main") || "map",
  mapView: localStorage.getItem("hq.mapView") || "3d",
  cams: [], renderFps: 0,
};

// Layers: what each overlay is, in words, so the picture explains itself. Defaults per mode.
const MAP_LAYERS = [
  { key: "obstacles", label: "Obstacles", c: "#4f8cff", d: "Objects the cameras found: clusters of matched corners, drawn as solids", m: 1, v: 1 },
  { key: "corners", label: "Corner points", c: "#ffd24a", d: "Corners both cameras matched and triangulated; bright = confident (seen repeatedly)", m: 1, v: 1 },
  { key: "halos", label: "Corner uncertainty", c: "rgba(255,210,74,.35)", d: "Sphere as wide as each corner's position uncertainty relative to the robot, with the part the robot's body and ToF beam proved empty cut away (smaller, shifted; orange where cut). Absolute uncertainty while the robot is unseen", m: 0, v: 0 },
  { key: "edges", label: "Matched edges", c: "#ffe58a", d: "Straight edges matched between the cameras and triangulated", m: 1, v: 1 },
  { key: "blankets", label: "Blankets (from the robot)", c: "linear-gradient(90deg,#f0a030 50%,#d9dee4 0)", d: "hq run --blankets: blankets fired from the robot. Solid orange: what a blanket wraps, clipped by both cameras; pale: fog, hidden from both cameras in front of the blanket (even odds). Lines: the 3D edges it wraps (teal) and spikes that poke through (red)", m: 1, v: 1 },
  { key: "fog", label: "Unknown space", c: "#b8c2cc", d: "Fog: space nothing has proven empty yet, up to the height it reaches", m: 1, v: 1 },
  { key: "unseen", label: "Unseen floor", c: "#3a3350", d: "Floor no camera has evidence for", m: 1, v: 1 },
  { key: "free", label: "Proven empty by the robot", c: "linear-gradient(90deg,#38d39f,#ffb38a)", d: "Floor the robot's own body (green) or its ToF beam (orange) proved empty", m: 0, v: 1 },
  { key: "hazard", label: "Collision chance (planner)", c: "linear-gradient(90deg,rgba(255,170,60,.35),#ff7a1a,#ff3355)", d: "Chance the robot, with its turning point (between the wheels) here, touches something the map holds (unknown space aside: that is the fog), facing whichever way is best. The planner uses the body's real rectangle at each of 8 headings, and what it sweeps turning on the spot: red = blocked facing any way (> 50%); red outline only = blocked facing some ways, not all. See-through, so the pictures underneath show what is there", m: 1, v: 1 },
  { key: "tofwall", label: "ToF wall", c: "#ff5a36", d: "Where time-of-flight readings ended (2 cm cells). Each reading is one thing somewhere on its 25° arc, so its cells share it: a lone reading's arc is dim, cells several readings agree on are bright; beams passing through since take their share away", m: 1, v: 1 },
  { key: "beam", label: "ToF beam", c: "#ff7a59", d: "The latest reading, from the sensor to where it ended", m: 1, v: 1 },
  { key: "changes", label: "Changes this tick", c: "conic-gradient(#ffd24a 0 25%,#2f8fe0 0 50%,#38d39f 0 75%,#ff5a36 0)", d: "Every map change this tick, coloured by the method that made it", m: 0, v: 1 },
  { key: "path", label: "Goal and path", c: "#ff4fd8", d: "The clicked goal and the planned path to it", m: 1, v: 1 },
  { key: "replan", label: "Last change of plan", c: "#9aa4ae", d: "The way the planner gave up at its last change of plan (grey, dashed, from where the robot was then) and the spots along it whose hit chance rose most (orange rings). Pick another change in the Planner decisions card", m: 1, v: 1 },
  { key: "clear", label: "Turning circle", c: "rgba(56,211,159,.5)", d: "The circle the body sweeps turning right round on the spot, about the point it turns round (learnt from its own turns: the marker swings round it; the body centre until 3 turns are seen). A turn only needs the slice it actually sweeps clear; the robot backs off first if something is more likely than not in that slice", m: 0, v: 1 },
  { key: "cams", label: "Cameras", c: "#aab4c0", d: "Where the cameras placed themselves, and their fields of view", m: 1, v: 1 },
  { key: "grid", label: "Floor grid", c: "#3a4552", d: "10 cm grid on the floor (z = 0), origin where the robot was first seen", m: 1, v: 1 },
  { key: "ff_kept", group: "floorfit", only: "mission", label: "Floor mapping", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "Where the floor mapping the map uses says floor (green) or standing up (red), laid on the floor from each camera's latest fit. Floor lands where it is; anything standing is smeared away from the camera", m: 0, v: 0 },
  { key: "ff_pose", group: "floorfit", only: "dev", label: "Floor mapping: poses only", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "Where the floor mapping from the two placements alone says floor (green) or standing up (red), laid on the floor from each camera's latest fit. Floor lands where it is; anything standing is smeared away from the camera", m: 0, v: 0 },
  { key: "ff_pairs", group: "floorfit", only: "dev", label: "Floor mapping: RANSAC on matched pairs", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "The same, with the mapping fitted by RANSAC to the corners the placement search matched", m: 0, v: 0 },
  { key: "ff_sift", group: "floorfit", only: "dev", label: "Floor mapping: SIFT + RANSAC", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "The same, with the mapping fitted to SIFT features on the floor's texture", m: 0, v: 0 },
  { key: "ff_direct", group: "floorfit", only: "dev", label: "Floor mapping: direct alignment (ECC)", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "The same, with the pictures aligned directly on the sheet (no features)", m: 0, v: 0 },
  { key: "photo", label: "Camera pictures on the floor", c: "linear-gradient(90deg,#8a6a4a,#c9b9a0)", d: "Both pictures projected onto the floor, under everything else, so the obstacles behind each patch can be seen. The floor lands true; anything standing up is smeared away from the camera that sees it (it starts where it meets the floor). Not blurred: the map and the robot are placed with the same camera poses, so near the robot the pictures line up with the map; where the two cameras disagree, things show twice. HQ draws it only while this is on (~0.2 s a tick)", m: 1, v: 1 },
];
const METHODS = [["pose", "Poses only", "homography from the two camera placements"], ["pairs", "RANSAC on matched pairs", "fitted to corners the placement search matched"],
  ["sift", "SIFT + RANSAC", "fitted to SIFT features on the floor's texture"], ["direct", "Direct alignment (ECC)", "pictures aligned on the sheet, no features; kept if the sheet then agrees better"]];
const CAM_LAYERS = [
  { key: "robot", label: "Robot body", c: "#38d39f", d: "The robot's box where HQ places it, projected back into this picture", m: 1, v: 1 },
  { key: "marker", label: "Marker detected", c: "#7dffc8", d: "The ArUco marker's corners as detected in this picture", m: 1, v: 1 },
  { key: "obstacles", label: "Obstacles", c: "#4f8cff", d: "The map's obstacles projected into this picture", m: 1, v: 1 },
  { key: "points", label: "Map corners", c: "#ffd24a", d: "The map's corners projected back; ring = absolute position uncertainty", m: 0, v: 1 },
  { key: "detections", label: "Corner detections", c: "#5be0ff", d: "Corners found in this picture (dots) and those matched with the other camera (rings)", m: 0, v: 1 },
  { key: "tof", label: "ToF beam and wall", c: "#ff5a36", d: "The time-of-flight beam and the wall cells it found", m: 1, v: 1 },
  { key: "path", label: "Goal and path", c: "#ff4fd8", d: "Goal and planned path, on the floor", m: 1, v: 1 },
  { key: "ff_kept", group: "floorfit", only: "mission", label: "Floor mapping", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "Where the other camera's picture, mapped onto the floor by the mapping the map uses, agrees with this one (green: floor) or clearly doesn't (red: standing up); shaded where the pictures don't overlap. From the latest fit", m: 0, v: 0 },
  { key: "ff_pose", group: "floorfit", only: "dev", label: "Floor mapping: poses only", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "Where the other camera's picture, mapped onto the floor from the two placements alone, agrees with this one (green: floor) or clearly doesn't (red: standing up); shaded where the pictures don't overlap. From the latest fit", m: 0, v: 0 },
  { key: "ff_pairs", group: "floorfit", only: "dev", label: "Floor mapping: RANSAC on matched pairs", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "The same, with the mapping fitted by RANSAC to the corners the placement search matched", m: 0, v: 0 },
  { key: "ff_sift", group: "floorfit", only: "dev", label: "Floor mapping: SIFT + RANSAC", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "The same, with the mapping fitted to SIFT features on the floor's texture", m: 0, v: 0 },
  { key: "ff_direct", group: "floorfit", only: "dev", label: "Floor mapping: direct alignment (ECC)", c: "linear-gradient(90deg,#5adc5a 50%,#ff4646 0)", d: "The same, with the pictures aligned directly on the sheet (no features)", m: 0, v: 0 },
  { key: "grid", label: "Floor grid", c: "rgba(255,255,255,.5)", d: "25 cm grid on the floor (z = 0): where it misses floor features, the camera's placement is off", m: 0, v: 1 },
  { key: "hq", label: "HQ's annotated picture", c: "#8d99a7", d: "Show the picture HQ draws itself (numbered matches, consensus) instead; costs HQ ~0.5 s a tick while shown", m: 0, v: 0 },
];
let prefs = {};
try { prefs = JSON.parse(localStorage.getItem("hq.layers") || "{}"); } catch { prefs = {}; }
function layerOn(kind, key) {
  const L = (kind === "map" ? MAP_LAYERS : CAM_LAYERS).find(l => l.key === key);
  if (L?.only && L.only !== (st.mode === "dev" ? "dev" : "mission")) return false;
  const v = prefs?.[st.mode]?.[kind]?.[key];
  if (v !== undefined) return v;
  return !!(L && (st.mode === "dev" ? L.v : L.m));
}
function setLayer(kind, key, on) {
  prefs[st.mode] ??= {}; prefs[st.mode][kind] ??= {};
  const grp = (kind === "map" ? MAP_LAYERS : CAM_LAYERS).find(l => l.key === key)?.group;
  if (on && grp) for (const l of (kind === "map" ? MAP_LAYERS : CAM_LAYERS)) if (l.group === grp) prefs[st.mode][kind][l.key] = false;   // one of a group at a time
  prefs[st.mode][kind][key] = on;
  localStorage.setItem("hq.layers", JSON.stringify(prefs));
}

// ------------------------------------------------------------------ panels
function makePanel(id, title) {
  const p = el(`<section class="panel" id="panel-${id}">
    <div class="hd"><span class="title">${esc(title)}</span><span class="meta"></span>
      <span class="tools"></span></div>
    <div class="body"><div class="overlay-msg"></div></div>
    <div class="ft"><span class="legend"></span><span class="readout"></span><span class="hint"></span></div></section>`);
  const P = { id, el: p, body: $(".body", p), meta: $(".meta", p), tools: $(".tools", p),
              legend: $(".legend", p), readout: $(".readout", p), hint: $(".hint", p), msg: $(".overlay-msg", p) };
  const focus = el(`<button class="iconbtn" title="Show this view large">⤢ Focus</button>`);
  focus.onclick = () => { st.main = id; localStorage.setItem("hq.main", id); placePanels(); };
  const layers = el(`<button class="iconbtn" title="Choose what is drawn, with what each thing means">Layers ▾</button>`);
  layers.onclick = e => { e.stopPropagation(); openMenu(P, id === "map" ? "map" : "cam"); };
  P.tools.append(layers, focus); P.focusBtn = focus;
  return P;
}
const panels = {};
function placePanels() {
  // The two cameras are a pair and always sit side by side, so their pictures can be compared
  // across: focusing either one puts both in the large row, with the map below.
  const ids = ["map", ...st.cams].filter(i => panels[i]);
  if (!ids.includes(st.main)) st.main = "map";
  const cams = ids.filter(i => i !== "map");
  const camsBig = st.main !== "map";
  const big = camsBig ? cams : [st.main];
  const small = camsBig ? ids.filter(i => i === "map") : cams;
  const put = (slot, list) => { const s = $(slot); s.replaceChildren(...list.filter(Boolean).map(i => panels[i].el)); };
  put("#slot-main", big); $("#slot-main").classList.toggle("pair", big.length > 1);
  put("#slot-a", [small[0]]); put("#slot-b", [small[1]]); $("#strip").classList.toggle("single", small.length < 2);
  for (const id of ids) { panels[id].el.classList.toggle("focus", big.includes(id)); panels[id].focusBtn.classList.toggle("hidden", big.includes(id)); }
  requestAnimationFrame(() => { resizeMap(); for (const c of st.cams) drawCam(c); });
}
let menuEl = null;
function closeMenu() { menuEl?.remove(); menuEl = null; }
addEventListener("click", e => { if (menuEl && !menuEl.contains(e.target)) closeMenu(); });
function openMenu(P, kind) {
  closeMenu();
  const L = kind === "map" ? MAP_LAYERS : CAM_LAYERS;
  menuEl = el(`<div class="menu"><h4>${kind === "map" ? "Map layers" : "Camera overlays"} <span class="lbl">${st.mode === "dev" ? "developer" : "mission"} view</span></h4></div>`);
  for (const l of L.filter(l => !l.only || l.only === (st.mode === "dev" ? "dev" : "mission"))) {
    const row = el(`<label><input type="checkbox" ${layerOn(kind, l.key) ? "checked" : ""}><i style="background:${l.c}"></i>
      <span>${esc(l.label)}<small>${esc(l.d)}</small></span></label>`);
    $("input", row).onchange = e => { setLayer(kind, l.key, e.target.checked); applyLayers(); if (l.group) openMenu(P, kind); };
    menuEl.append(row);
  }
  P.el.style.position = "relative"; P.el.append(menuEl);
}
function legendHTML(kind) {
  const L = kind === "map" ? MAP_LAYERS : CAM_LAYERS, ff = L.find(l => l.group && layerOn(kind, l.key));
  return L.filter(l => layerOn(kind, l.key) && l.key !== "grid" && l.key !== "hq" && !l.group)
    .map(l => `<span title="${esc(l.d)}"><i style="background:${l.c}"></i>${esc(l.label)}</span>`).join("")
    + (ff ? `<span title="${esc(ff.d)}"><i style="background:#5adc5a"></i>Floor</span><span><i style="background:#ff4646"></i>Standing up</span><span title="The robot, and where the other camera's picture of it lands once laid on the floor: set aside, not judged"><i style="background:#38d39f"></i>Robot, set aside</span>`
      + (kind === "cam" ? `<span><i style="background:#222"></i>Pictures don't overlap</span>` : ffStatus(ff.key.slice(3))) : "");
}
// What became of one method in one fit. Each method starts from the one before it (poses,
// then pairs, then SIFT, then direct), so a method that worked and was then improved on is
// still part of the mapping the map used.
function fitStatus(e, k) {
  const m = e.f[k], kept = e.f.kept;
  if (kept === k) return { s: "used for the map", cls: "ok" };
  if (!m) return { s: "not run" };
  if (m.res == null && !m.used) return { s: "failed" };
  const order = METHODS.map(x => x[0]);
  if ((k === "pose" || m.used) && order.indexOf(kept) > order.indexOf(k))
    return { s: `refined by ${{ sift: "SIFT", direct: "direct alignment", pairs: "RANSAC" }[kept]}`, cls: "part" };
  return { s: "not kept" };
}
// For the map's floor-mapping layer: the method, and what became of it into each camera.
function ffStatus(k) {
  const last0 = {};
  if (k === "kept") {               // mission view: just which method each camera's mapping came from
    for (const e of H.events) if (e.tech === "floor" && e.f.cams) last0[e.f.cams[1]] = e;
    const per = Object.entries(last0).map(([to, e]) => `<span class="lbl">into ${esc(to)}: ${esc(METHODS.find(m => m[0] === e.f.kept)?.[1] || e.f.kept)}</span>`);
    return `<span class="lbls">${per.join("") || '<span class="lbl">not fitted yet</span>'}</span>`;
  }
  const name = METHODS.find(m => m[0] === k)?.[1] || k, last = {};
  for (const e of H.events) if (e.tech === "floor" && e.f.cams) last[e.f.cams[1]] = e;
  const per = Object.entries(last).map(([to, e]) => { const m = e.f[k];
    const s = fitStatus(e, k).s;
    return `<span class="lbl">into ${esc(to)}: ${s}</span>`; });
  return `<span class="lbls"><span class="lbl"><em>${esc(name)}</em></span>${per.join("") || '<span class="lbl">not fitted yet</span>'}</span>`;
}
function applyLayers() {
  for (const [k, g] of Object.entries(G)) g.visible = layerOn("map", k);
  panels.map.legend.innerHTML = legendHTML("map");
  for (const c of st.cams) { panels[c].legend.innerHTML = legendHTML("cam"); requestImage(c, true); drawCam(c); }
  if (layerOn("map", "photo")) updateFloorPhoto(); else floorMesh.visible = false;
  updateFloorFit();
}

// ------------------------------------------------------------------ 3D / top-down map
const mapP = makePanel("map", "Map");
panels.map = mapP;
const viewSeg = el(`<span class="seg small"><button data-v="3d">3D</button><button data-v="top">Top-down</button></span>`);
mapP.tools.prepend(viewSeg);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.setClearColor(0x0a0d10);
mapP.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
const persp = new THREE.PerspectiveCamera(50, 1, 0.01, 50);
persp.up.set(0, 0, 1); persp.position.set(-1.5, -2.5, 2.5);
const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 50);
ortho.up.set(0, 1, 0); ortho.position.set(0, 0, 10);
const ctlP = new OrbitControls(persp, renderer.domElement);
const ctlO = new OrbitControls(ortho, renderer.domElement);
ctlO.enableRotate = false; ctlO.screenSpacePanning = true; ctlO.zoomToCursor = true;
ctlO.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.0); sun.position.set(2, -3, 5); scene.add(sun);
const G = {};
for (const l of MAP_LAYERS) { G[l.key] = new THREE.Group(); scene.add(G[l.key]); }
const robotG = new THREE.Group(); scene.add(robotG);
function activeCam() { return st.mapView === "top" ? ortho : persp; }
function setMapView(v) {
  st.mapView = v; localStorage.setItem("hq.mapView", v);
  for (const b of viewSeg.children) b.classList.toggle("on", b.dataset.v === v);
  ctlP.enabled = v === "3d"; ctlO.enabled = v === "top"; resizeMap();
  mapP.hint.textContent = (v === "top" ? "Drag to pan, scroll to zoom." : "Drag to rotate, right-drag to pan, scroll to zoom.") +
    " Click the floor to send the robot there; right-click to stop it.";
}
for (const b of viewSeg.children) b.onclick = () => setMapView(b.dataset.v);
let regionSize = 3;
function resizeMap() {
  const r = mapP.body.getBoundingClientRect();
  if (r.width < 2 || r.height < 2) return;
  renderer.setSize(r.width, r.height, false);
  renderer.domElement.style.width = "100%"; renderer.domElement.style.height = "100%";
  persp.aspect = r.width / r.height; persp.updateProjectionMatrix();
  const half = regionSize * 0.6, a = r.width / r.height;
  ortho.left = -half * a; ortho.right = half * a; ortho.top = half; ortho.bottom = -half; ortho.updateProjectionMatrix();
}
new ResizeObserver(() => resizeMap()).observe(mapP.body);
let frames = 0, fpsT = performance.now();
renderer.setAnimationLoop(() => {
  renderer.render(scene, activeCam()); frames++;
  const now = performance.now(); if (now - fpsT > 1000) { st.renderFps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; }
});

const clear = g => { while (g.children.length) { const o = g.children.pop(); o.geometry?.dispose?.(); if (o.material?.map) o.material.map.dispose(); } };
const M4 = new THREE.Matrix4(), Q0 = new THREE.Quaternion(), V = (x, y, z) => new THREE.Vector3(x, y, z);
const unitBox = new THREE.BoxGeometry(1, 1, 1), unitTile = new THREE.PlaneGeometry(1, 1), unitSphere = new THREE.SphereGeometry(1, 12, 8);
const mats = {
  hull: new THREE.MeshStandardMaterial({ color: 0x4f8cff, transparent: true, opacity: 0.5, side: THREE.DoubleSide, depthWrite: false }),
  hullEdge: new THREE.LineBasicMaterial({ color: 0x9fc0ff, transparent: true, opacity: 0.8 }),
  fog: new THREE.MeshBasicMaterial({ color: 0xb8c2cc, transparent: true, opacity: 0.12, depthWrite: false }),
  unseen: new THREE.MeshBasicMaterial({ color: 0x3a3350, transparent: true, opacity: 0.55, depthWrite: false }),
  tint: new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.32, depthWrite: false }),
  heat: new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.3, depthWrite: false }),
  heatBlocked: new THREE.MeshBasicMaterial({ color: 0xff3355, transparent: true, opacity: 0.38, depthWrite: false }),
  heatEdge: new THREE.LineBasicMaterial({ color: 0xff3355, transparent: true, opacity: 0.9 }),
  wall: new THREE.MeshStandardMaterial({ transparent: true, opacity: 0.9 }),
  halo: new THREE.MeshBasicMaterial({ color: 0xffd24a, transparent: true, opacity: 0.1, depthWrite: false }),
  haloCut: new THREE.MeshBasicMaterial({ color: 0xff9f43, transparent: true, opacity: 0.22, depthWrite: false }),
  line: new THREE.LineBasicMaterial({ color: 0xffe58a, depthTest: false, transparent: true }),
  blanketSolid: new THREE.MeshStandardMaterial({ color: 0xf0a030, transparent: true, opacity: 0.45, side: THREE.DoubleSide, depthWrite: false }),
  blanketFog: new THREE.MeshBasicMaterial({ color: 0xd9dee4, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }),
  blanketEdge: new THREE.LineBasicMaterial({ color: 0xffc46b, transparent: true, opacity: 0.6, depthWrite: false }),
  blanketWrap: new THREE.LineBasicMaterial({ color: 0x2ec4b6, transparent: true, depthTest: false, depthWrite: false }),
  blanketSpike: new THREE.LineBasicMaterial({ color: 0xff3b4e, transparent: true, depthTest: false, depthWrite: false }),
  path: new THREE.LineBasicMaterial({ color: 0xff4fd8, depthTest: false }),
  goal: new THREE.MeshBasicMaterial({ color: 0xff4fd8, side: THREE.DoubleSide }),
  robot: new THREE.MeshStandardMaterial({ color: 0x38d39f }),
  clear: new THREE.LineBasicMaterial({ color: 0x38d39f, transparent: true, opacity: 0.6 }),
  cam: new THREE.LineBasicMaterial({ color: 0xaab4c0 }),
  beam: new THREE.LineBasicMaterial({ color: 0xff7a59 }),
};
const instanced = (geo, mat, items, place, colour) => {
  const im = new THREE.InstancedMesh(geo, mat, items.length);
  const c = new THREE.Color();
  items.forEach((it, n) => { im.setMatrixAt(n, place(it)); if (colour) { colour(it, c); im.setColorAt(n, c); } });
  return im;
};
const cellXY = (sp, k) => { const i = Math.floor(k / sp.ny), j = k % sp.ny; return [sp.lo[0] + (i + 0.5) * sp.cell, sp.lo[1] + (j + 0.5) * sp.cell]; };

let staticVersion = -1, centred = false;
function buildStatic(S) {
  clear(G.grid); clear(G.cams);
  const [lo, hi] = S.region;
  const cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2, size = Math.max(hi[0] - lo[0], hi[1] - lo[1]);
  regionSize = size;
  const n = Math.ceil(size * 10), grid = new THREE.GridHelper(n / 10, n, 0x3a4552, 0x20262e);
  grid.rotation.x = Math.PI / 2; grid.position.set(cx, cy, 0); G.grid.add(grid);
  G.grid.add(new THREE.Box3Helper(new THREE.Box3(V(...lo), V(...hi)), 0x4a5562));
  G.grid.add(new THREE.AxesHelper(0.2));
  for (const c of S.cameras) {
    const R = c.R, K = c.K, [w, h] = c.size, C = V(...c.centre);
    const corner = (u, v) => {
      const x = (u - K[0][2]) / K[0][0], y = (v - K[1][2]) / K[1][1];
      const d = V(R[0][0] * x + R[1][0] * y + R[2][0], R[0][1] * x + R[1][1] * y + R[2][1], R[0][2] * x + R[1][2] * y + R[2][2]);
      return C.clone().add(d.multiplyScalar(0.3 / d.length()));
    };
    const p = [corner(0, 0), corner(w, 0), corner(w, h), corner(0, h)];
    G.cams.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([C, p[0], C, p[1], C, p[2], C, p[3], p[0], p[1], p[1], p[2], p[2], p[3], p[3], p[0]]), mats.cam));
  }
  if (!centred) {
    ctlP.target.set(cx, cy, 0); ctlP.update();
    ortho.position.set(cx, cy, 10); ctlO.target.set(cx, cy, 0); ctlO.update(); centred = true;
  }
  staticVersion = S.static_version ?? 0; resizeMap();
}

function buildDynamic(S) {
  for (const k of ["obstacles", "corners", "halos", "edges", "blankets", "fog", "unseen", "free", "hazard", "tofwall", "beam", "changes", "path", "replan", "clear"]) clear(G[k]);
  // with the pictures on the floor underneath, the layers over them are thinner, so what
  // is there shows through (unseen floor: 55% -> 25%; fog: 12% -> 6%)
  const photo = layerOn("map", "photo");
  mats.unseen.opacity = photo ? 0.25 : 0.55; mats.fog.opacity = photo ? 0.06 : 0.12;
  clear(robotG);
  const sp = S.space;
  if (sp) {
    const fog = [], unseen = [], tint = [];
    for (let k = 0; k < sp.nx * sp.ny; k++) {
      const [x, y] = cellXY(sp, k);
      if (sp.unseen[k]) unseen.push([x, y]); else if (sp.h[k] > 0) fog.push([x, y, sp.h[k]]);
      if (sp.src && (sp.src[k] & 6)) tint.push([x, y, sp.src[k]]);
    }
    if (fog.length) { const im = instanced(unitBox, mats.fog, fog, ([x, y, h]) => M4.compose(V(x, y, h / 2), Q0, V(sp.cell, sp.cell, h))); im.renderOrder = 1; G.fog.add(im); }
    if (unseen.length) G.unseen.add(instanced(unitTile, mats.unseen, unseen, ([x, y]) => M4.compose(V(x, y, 0.002), Q0, V(sp.cell, sp.cell, 1))));
    const body = new THREE.Color(0x38d39f), beam = new THREE.Color(0xffb38a);
    if (tint.length) G.free.add(instanced(unitTile, mats.tint, tint, ([x, y]) => M4.compose(V(x, y, 0.003), Q0, V(sp.cell, sp.cell, 1)),
      ([, , b], c) => c.copy((b & 2) && (b & 4) ? body.clone().lerp(beam, 0.5) : (b & 2) ? body : beam)));
    const hz = S.hazard;
    if (hz && hz.p?.length === sp.nx * sp.ny) {
      // see-through (the pictures on the floor show what is there): pale orange for a low
      // chance, red where blocked facing any way, a red outline where blocked facing some ways
      const blocked = new Set(hz.blocked || []), tiles = [], red = new THREE.Color(0xff3355);
      hz.p.forEach((p, k) => { if (p > 0.1 && !blocked.has(k)) tiles.push([...cellXY(sp, k), p]); });
      const lo = new THREE.Color(0xffc27a), mid = new THREE.Color(0xff7a1a);
      if (tiles.length) G.hazard.add(instanced(unitTile, mats.heat, tiles, ([x, y]) => M4.compose(V(x, y, 0.005), Q0, V(sp.cell * 0.96, sp.cell * 0.96, 1)),
        ([, , p], c) => c.copy(lo).lerp(mid, Math.min(1, p * 2))));
      const bl = [...blocked].map(k => cellXY(sp, k));
      if (bl.length) G.hazard.add(instanced(unitTile, mats.heatBlocked, bl, ([x, y]) => M4.compose(V(x, y, 0.006), Q0, V(sp.cell * 0.96, sp.cell * 0.96, 1))));
      const edge = [];
      for (const [x, y] of [...bl, ...(hz.some_headings || []).map(k => cellXY(sp, k))]) {
        const h = sp.cell * 0.46;
        edge.push(V(x - h, y - h, 0.007), V(x + h, y - h, 0.007), V(x + h, y - h, 0.007), V(x + h, y + h, 0.007),
                  V(x + h, y + h, 0.007), V(x - h, y + h, 0.007), V(x - h, y + h, 0.007), V(x - h, y - h, 0.007));
      }
      if (edge.length) G.hazard.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(edge), mats.heatEdge));
    }
  }
  const tc = (S.tof_cells || []).filter(c => c[3] > 0.02);
  if (tc.length) {
    const dim = new THREE.Color(0x4a2219), hi = new THREE.Color(0xff5a36);
    G.tofwall.add(instanced(unitBox, mats.wall, tc, ([x, y, z]) => M4.compose(V(x, y, z / 2), Q0, V(0.018, 0.018, z)),
      ([, , , p], c) => c.copy(dim).lerp(hi, Math.min(1, 0.2 + p))));
  }
  const pos = [], col = [], cc = new THREE.Color();
  for (const ch of S.changes || []) { cc.set(ch.colour); for (const [x, y, z] of ch.pts) { pos.push(x, y, z + 0.01); col.push(cc.r, cc.g, cc.b); } }
  if (pos.length) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    const p = new THREE.Points(g, new THREE.PointsMaterial({ size: 6, sizeAttenuation: false, vertexColors: true, depthTest: false }));
    p.renderOrder = 12; G.changes.add(p);
  }
  const pts = S.points || [];
  if (pts.length) {
    const ppos = [], pcol = [], lo = new THREE.Color(0x5c5330), hi = new THREE.Color(0xffd24a), c = new THREE.Color();
    for (const [x, y, z, conf] of pts) { ppos.push(x, y, z); c.copy(lo).lerp(hi, conf); pcol.push(c.r, c.g, c.b); }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(ppos, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(pcol, 3));
    const p = new THREE.Points(g, new THREE.PointsMaterial({ size: 8, sizeAttenuation: false, vertexColors: true, depthTest: false }));
    p.renderOrder = 10; G.corners.add(p);
    const halos = pts.filter(q => haloOf(q).r > 0.005), mk = q => { const h = haloOf(q), r = Math.min(h.r, 0.5); return M4.compose(V(...h.c), Q0, V(r, r, r)); };
    const cutH = halos.filter(q => haloOf(q).cut > 0.05), whole = halos.filter(q => !(haloOf(q).cut > 0.05));
    if (whole.length) G.halos.add(instanced(unitSphere, mats.halo, whole, mk));
    if (cutH.length) G.halos.add(instanced(unitSphere, mats.haloCut, cutH, mk));
  }
  for (const m of S.meshes || []) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(m.v.flat(), 3)); g.setIndex(m.f.flat()); g.computeVertexNormals();
    G.obstacles.add(new THREE.Mesh(g, mats.hull), new THREE.LineSegments(new THREE.EdgesGeometry(g, 20), mats.hullEdge));
  }
  if (S.lines?.length) {
    const lp = S.lines.flatMap(([a, b]) => [V(...a), V(...b)]);
    const segs = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(lp), mats.line); segs.renderOrder = 20; G.edges.add(segs);
  }
  // blankets fired from the robot (hq run --blankets): solid and fog volumes, then the 3D edges
  // they wrap (teal) and the spikes that poke through (red). Lines are transparent-pass and drawn
  // last: an opaque line is drawn before every see-through layer, which then painted over it.
  for (const m of S.blankets?.meshes || []) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(m.v.flat(), 3)); g.setIndex(m.f.flat()); g.computeVertexNormals();
    const solid = m.k === "solid", mesh = new THREE.Mesh(g, solid ? mats.blanketSolid : mats.blanketFog);
    mesh.renderOrder = solid ? 6 : 5; G.blankets.add(mesh);
    if (solid) { const e = new THREE.LineSegments(new THREE.EdgesGeometry(g, 25), mats.blanketEdge); e.renderOrder = 7; G.blankets.add(e); }
  }
  for (const [k, mat] of [["wrap", mats.blanketWrap], ["spike", mats.blanketSpike]]) {
    const ls = (S.blankets?.lines || []).filter(l => l.k === k);
    if (!ls.length) continue;
    const segs = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(ls.flatMap(l => [V(...l.p[0]), V(...l.p[1])])), mat);
    segs.renderOrder = 20; G.blankets.add(segs);
  }
  if (S.tof?.beam) {
    const [a, b] = S.tof.beam;
    G.beam.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([V(...a), V(...b)]), mats.beam));
    const hit = new THREE.Mesh(new THREE.SphereGeometry(0.012, 12, 8), new THREE.MeshBasicMaterial({ color: 0xff7a59 })); hit.position.set(...b); G.beam.add(hit);
  }
  const d = S.drive;
  if (d?.goal) { const g = new THREE.Mesh(new THREE.RingGeometry(0.04, 0.06, 32), mats.goal); g.position.set(d.goal[0], d.goal[1], 0.006); G.path.add(g); }
  if (d?.path?.length > 1) { const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(d.path.map(([x, y]) => V(x, y, 0.012))), mats.path); l.renderOrder = 11; G.path.add(l); }
  const rp = shownDecision(S);
  if (rp?.old_path?.length > 1) {
    const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(rp.old_path.map(([x, y]) => V(x, y, 0.011))),
      new THREE.LineDashedMaterial({ color: 0x9aa4ae, dashSize: 0.03, gapSize: 0.02, depthTest: false }));
    l.computeLineDistances(); l.renderOrder = 11; G.replan.add(l);
    for (const c of rp.culprits || []) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.03, 0.042, 24), new THREE.MeshBasicMaterial({ color: 0xff9f43, side: THREE.DoubleSide, depthTest: false }));
      ring.position.set(c.xy[0], c.xy[1], 0.013); ring.renderOrder = 12; G.replan.add(ring);
    }
  }
  if (S.robot) {
    const [x, y] = S.robot.pos, [L, W, H] = S.robot_body_m, [bx, by] = S.robot.centre || S.robot.pos;   // body centre: ahead of and to starboard of the marker
    const body = new THREE.Mesh(new THREE.BoxGeometry(L, W, H), mats.robot); body.position.set(bx, by, H / 2); body.rotation.z = S.robot.yaw; robotG.add(body);
    robotG.add(new THREE.ArrowHelper(V(Math.cos(S.robot.yaw), Math.sin(S.robot.yaw), 0), V(x, y, H + 0.02), 0.25, 0x38d39f));
    // the circle a turn on the spot sweeps, about the learnt turning point (drive.sweep)
    const sw = S.drive?.sweep, yw = S.robot.yaw, [pa, pb] = sw?.pivot || [0, 0];
    const cx = x + pa * Math.cos(yw) - pb * Math.sin(yw), cy = y + pa * Math.sin(yw) + pb * Math.cos(yw);
    const r = sw?.r ?? 0.5 * Math.hypot(L, W), ring = [];
    for (let a = 0; a <= 64; a++) ring.push(V(cx + r * Math.cos(a / 32 * Math.PI), cy + r * Math.sin(a / 32 * Math.PI), 0.008));
    G.clear.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ring), mats.clear));
  }
}

// floor photo (lazy: HQ draws it only while asked for)
const floorMat = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, opacity: 0.85 });
const floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), floorMat);
floorMesh.visible = false; floorMesh.renderOrder = -1; G.photo.add(floorMesh);
let floorLoading = false;
const texLoader = new THREE.TextureLoader();
function updateFloorPhoto() {
  const fi = st.S?.floor_img;
  if (!fi || floorLoading) return;
  floorLoading = true;
  texLoader.load(`/img/floor.png?v=${Date.now()}`, tex => {
    tex.colorSpace = THREE.SRGBColorSpace; floorMat.map?.dispose(); floorMat.map = tex; floorMat.needsUpdate = true;
    const [x0, y0] = fi.lo, [x1, y1] = fi.hi;
    floorMesh.scale.set(x1 - x0, y1 - y0, 1); floorMesh.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0.001);
    floorMesh.visible = true; floorLoading = false;
  }, undefined, () => { floorLoading = false; });
}

// floor-mapping layers on the map: one textured plane per method, loaded when shown and
// when a newer fit arrives
const ffMesh = {};
for (const l of MAP_LAYERS.filter(l => l.group === "floorfit")) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide }));
  m.visible = false; m.renderOrder = 0; G[l.key].add(m); ffMesh[l.key] = m;
}
function updateFloorFit() {
  const L = MAP_LAYERS.find(l => l.group === "floorfit" && layerOn("map", l.key));
  if (!L) return;
  let e = null; for (const x of H.events) if (x.tech === "floor" && x.f.floor_box) e = x;
  const m = ffMesh[L.key];
  if (!e) { m.visible = false; return; }
  const url = `/img/floorfit_map_${L.key.slice(3)}.png?v=${e.f.t_img}`;
  if (m.userData.url === url) return;
  m.userData.url = url;
  texLoader.load(url, tex => {
    if (m.userData.url !== url) return;
    tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.NearestFilter;
    m.material.map?.dispose(); m.material.map = tex; m.material.needsUpdate = true;
    const [[x0, y0], [x1, y1]] = e.f.floor_box;
    m.scale.set(x1 - x0, y1 - y0, 1); m.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0.003); m.visible = true;
    panels.map.legend.innerHTML = legendHTML("map");
  }, undefined, () => { m.visible = false; m.userData.url = null; });
}

// map: click = goal, right-click = stop, hover = what is under the cursor
const ray = new THREE.Raycaster(), floorPlane = new THREE.Plane(V(0, 0, 1), 0);
function floorAt(e) {
  const r = renderer.domElement.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1), activeCam());
  return ray.ray.intersectPlane(floorPlane, new THREE.Vector3());
}
let down = null;
renderer.domElement.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY, e.button]; });
renderer.domElement.addEventListener("contextmenu", e => e.preventDefault());
renderer.domElement.addEventListener("pointerup", e => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) { down = null; return; }
  const b = down[2]; down = null;
  if (b === 2) { postGoal({ clear: true }); return; }
  if (b !== 0) return;
  const hit = floorAt(e); if (hit) postGoal({ x: hit.x, y: hit.y });
});
renderer.domElement.addEventListener("pointermove", e => {
  const hit = floorAt(e); mapP.readout.innerHTML = hit ? chips(floorFacts(hit.x, hit.y)) : "";
});
renderer.domElement.addEventListener("pointerleave", () => { mapP.readout.innerHTML = ""; });
function floorFacts(x, y) {
  const S = st.S, sp = S?.space, out = [`x ${x.toFixed(2)} m`, `y ${y.toFixed(2)} m`];
  if (!sp) return out;
  const i = Math.floor((x - sp.lo[0]) / sp.cell), j = Math.floor((y - sp.lo[1]) / sp.cell);
  if (i < 0 || j < 0 || i >= sp.nx || j >= sp.ny) return [...out, "outside the map"];
  const k = i * sp.ny + j;
  const src = sp.src?.[k] ?? 0, why = [src & 1 && "cameras", src & 2 && "robot body", src & 4 && "ToF"].filter(Boolean).join(" + ");
  out.push((sp.unseen[k] ? "unseen" : sp.h[k] > 0 ? `unknown up to ${sp.h[k].toFixed(2)} m` : "proven empty") + (why ? ` by ${why}` : ""));
  if (S.hazard?.p) out.push(`collision chance ${pct(S.hazard.p[k])}${(S.hazard.blocked || []).includes(k) ? " (blocked)" : ""}`);
  return out;
}
function postGoal(body) {
  fetch("/goal", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => {});
}
$("#stop").onclick = () => fetch("/stop", { method: "POST" }).catch(() => {});

// ------------------------------------------------------------------ camera panels
const camState = {};
function ensureCams(names) {
  let changed = false;
  for (const n of names || []) {
    if (panels[n]) continue;
    const P = makePanel(n, n.replace(/^cam/, "Camera "));
    const cv = document.createElement("canvas"); P.body.prepend(cv); P.canvas = cv;
    panels[n] = P; st.cams.push(n); changed = true;
    camState[n] = { img: null, loading: false, wantT: null, shownT: null, src: null, edgesFor: null, edges: [] };
    new ResizeObserver(() => drawCam(n)).observe(P.body);
    cv.addEventListener("pointermove", e => { P.readout.innerHTML = describeCamPixel(n, e); });
    cv.addEventListener("pointerleave", () => { P.readout.innerHTML = ""; });
    cv.addEventListener("contextmenu", e => { e.preventDefault(); postGoal({ clear: true }); });
    cv.addEventListener("click", e => { const w = camToFloor(n, e); if (w) postGoal({ x: w[0], y: w[1] }); });
    P.legend.innerHTML = legendHTML("cam");
    P.hint.textContent = "Click the floor to send the robot there; right-click to stop it.";
  }
  if (changed) placePanels();
}
function camOf(name) { return (st.S?.cameras || []).find(c => c.name === name); }
function requestImage(name, force) {
  const cs = camState[name], S = st.S;
  if (!cs || !S?.t) return;
  const useHQ = layerOn("cam", "hq");
  const url = `/img/${name}${useHQ ? "" : "_plain"}.jpg?t=${S.t}`;
  if (!force && cs.wantT === S.t && cs.useHQ === useHQ) return;
  cs.wantT = S.t; cs.useHQ = useHQ; cs.nextUrl = url;
  if (cs.loading) return;                       // the one in flight finishes first; then the newest
  const load = () => {
    const u = cs.nextUrl, im = new Image(); cs.loading = true; cs.nextUrl = null;
    im.onload = () => { cs.img = im; cs.imgHQ = u.includes("_plain") ? false : true; cs.loading = false; cs.shownT = st.S?.t; drawCam(name); if (cs.nextUrl) load(); };
    im.onerror = () => { cs.loading = false; if (cs.nextUrl) load(); };
    im.src = u;
  };
  load();
}
function fit(P, cs) {
  const r = P.body.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  const W = Math.max(1, Math.round(r.width * dpr)), H = Math.max(1, Math.round(r.height * dpr));
  const iw = cs.img?.naturalWidth || 800, ih = cs.img?.naturalHeight || 600;
  const s = Math.min(W / iw, H / ih);
  return { W, H, s, ox: (W - iw * s) / 2, oy: (H - ih * s) / 2, dpr, iw, ih };
}
function projector(c, F) {
  if (!c) return null;
  const R = c.R, K = c.K, C = c.centre;
  return (X) => {
    const d0 = X[0] - C[0], d1 = X[1] - C[1], d2 = X[2] - C[2];
    const x = R[0][0] * d0 + R[0][1] * d1 + R[0][2] * d2, y = R[1][0] * d0 + R[1][1] * d1 + R[1][2] * d2, z = R[2][0] * d0 + R[2][1] * d1 + R[2][2] * d2;
    if (z < 0.03) return null;
    return [F.ox + (K[0][0] * x / z + K[0][2]) * F.s, F.oy + (K[1][1] * y / z + K[1][2]) * F.s, z];
  };
}
function meshEdges(m) {             // feature edges (faces meeting at > 20 deg), like THREE.EdgesGeometry
  const v = m.v, nrm = m.f.map(([a, b, c]) => {
    const u = [v[b][0] - v[a][0], v[b][1] - v[a][1], v[b][2] - v[a][2]], w = [v[c][0] - v[a][0], v[c][1] - v[a][1], v[c][2] - v[a][2]];
    const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], l = Math.hypot(...n) || 1;
    return n.map(q => q / l);
  });
  const E = new Map();
  m.f.forEach((tri, fi) => { for (let e = 0; e < 3; e++) { const a = tri[e], b = tri[(e + 1) % 3], k = a < b ? `${a},${b}` : `${b},${a}`; (E.get(k) || E.set(k, []).get(k)).push(fi); } });
  const out = [];
  for (const [k, fs] of E) {
    if (fs.length === 2) { const [p, q] = fs.map(i => nrm[i]); if (p[0] * q[0] + p[1] * q[1] + p[2] * q[2] > Math.cos(20 * Math.PI / 180)) continue; }
    const [a, b] = k.split(",").map(Number); out.push([v[a], v[b]]);
  }
  return out;
}
function drawCam(name) {
  const P = panels[name], cs = camState[name], S = st.S;
  if (!P || !cs) return;
  const cv = P.canvas, F = fit(P, cs);
  if (cv.width !== F.W || cv.height !== F.H) { cv.width = F.W; cv.height = F.H; }
  const g = cv.getContext("2d");
  g.fillStyle = "#0a0d10"; g.fillRect(0, 0, F.W, F.H);
  if (!cs.img) { P.msg.textContent = "waiting for the first picture…"; return; }
  P.msg.textContent = "";
  g.drawImage(cs.img, F.ox, F.oy, F.iw * F.s, F.ih * F.s);
  if (cs.imgHQ || !S) return;                   // HQ's own picture is already annotated
  g.save(); g.beginPath(); g.rect(F.ox, F.oy, F.iw * F.s, F.ih * F.s); g.clip();   // overlays stay on the picture
  drawOverlays(g, F, name, S, cs);
  g.restore();
}
function drawOverlays(g, F, name, S, cs) {
  const c = camOf(name), pr = projector(c, F), d2 = S.cam2d?.[name] || {};
  const lw = Math.max(1, F.dpr * 1.2), px = q => [F.ox + q[0] * F.s, F.oy + q[1] * F.s];
  const line = (pts, colour, w = lw, dash = null, close = false) => {
    const q = pts.map(pr); if (q.some(p => !p)) return;
    g.beginPath(); g.moveTo(q[0][0], q[0][1]); for (const p of q.slice(1)) g.lineTo(p[0], p[1]); if (close) g.closePath();
    g.strokeStyle = colour; g.lineWidth = w; g.setLineDash(dash || []); g.stroke(); g.setLineDash([]);
  };
  const caption = drawFloorFit(g, F, name, cs);   // the layer under the rest, its caption over it
  if (pr && layerOn("cam", "grid") && S.region) {
    const [lo, hi] = S.region, step = 0.25;
    for (let x = Math.ceil(lo[0] / step) * step; x <= hi[0]; x += step) line([[x, lo[1], 0], [x, hi[1], 0]].map(a => a), x === 0 ? "rgba(255,255,255,.55)" : "rgba(255,255,255,.18)", lw * 0.8);
    for (let y = Math.ceil(lo[1] / step) * step; y <= hi[1]; y += step) line([[lo[0], y, 0], [hi[0], y, 0]], y === 0 ? "rgba(255,255,255,.55)" : "rgba(255,255,255,.18)", lw * 0.8);
  }
  if (layerOn("cam", "detections")) {
    g.fillStyle = "rgba(91,224,255,.75)";
    for (const q of d2.corners || []) { const [x, y] = px(q); g.fillRect(x - lw, y - lw, 2 * lw, 2 * lw); }
    g.strokeStyle = "#5be0ff"; g.lineWidth = lw;
    for (const q of d2.matched || []) { const [x, y] = px(q); g.beginPath(); g.arc(x, y, 4.5 * F.dpr, 0, 7); g.stroke(); }
  }
  if (pr && layerOn("cam", "obstacles")) {
    if (cs.edgesFor !== S.t) { cs.edges = (S.meshes || []).flatMap(meshEdges); cs.edgesFor = S.t; }
    for (const [a, b] of cs.edges) line([a, b], "#6fa0ff", lw * 1.6);
  }
  if (pr && layerOn("cam", "points")) {
    for (const q of S.points || []) {
      const p = pr(q); if (!p) continue;
      const a = 0.25 + 0.75 * q[3];
      g.fillStyle = `rgba(255,210,74,${a})`; g.beginPath(); g.arc(p[0], p[1], 3 * F.dpr, 0, 7); g.fill();
      const h = haloOf(q), ph = h.r > 0.005 && q[3] > 0.5 ? pr(h.c) : null;
      if (ph) { const r = h.r * c.K[0][0] / ph[2] * F.s; g.strokeStyle = h.cut > 0.05 ? "rgba(255,159,67,.8)" : "rgba(255,170,60,.35)"; g.lineWidth = lw; g.beginPath(); g.arc(ph[0], ph[1], r, 0, 7); g.stroke(); }
    }
  }
  if (pr && layerOn("cam", "tof")) {
    for (const t of (S.tof_cells || []).filter(t => t[3] > 0.02)) line([[t[0], t[1], 0], [t[0], t[1], t[2]]], `rgba(255,90,54,${Math.min(1, 0.25 + t[3])})`, lw * 2);
    if (S.tof?.beam) { line(S.tof.beam, "#ff7a59", lw * 2); const p = pr(S.tof.beam[1]); if (p) { g.fillStyle = "#ff7a59"; g.beginPath(); g.arc(p[0], p[1], 4 * F.dpr, 0, 7); g.fill(); } }
  }
  if (pr && layerOn("cam", "path") && S.drive) {
    if (S.drive.path?.length > 1) line(S.drive.path.map(([x, y]) => [x, y, 0]), "#ff4fd8", lw * 2.2);
    if (S.drive.goal) { const [gx, gy] = S.drive.goal, ring = []; for (let a = 0; a < 24; a++) ring.push([gx + 0.05 * Math.cos(a / 12 * Math.PI), gy + 0.05 * Math.sin(a / 12 * Math.PI), 0]); line(ring, "#ff4fd8", lw * 2, null, true); }
  }
  if (pr && layerOn("cam", "robot") && S.robot) {
    const [x, y] = S.robot.pos, [bx, by] = S.robot.centre || S.robot.pos, yaw = S.robot.yaw, [L, W, H] = S.robot_body_m, cy = Math.cos(yaw), sy = Math.sin(yaw);
    const k = [[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]].map(([a, b]) => [bx + a * cy - b * sy, by + a * sy + b * cy]);
    const bot = k.map(([a, b]) => [a, b, 0]), top = k.map(([a, b]) => [a, b, H]);
    line(bot, "#38d39f", lw * 1.6, null, true); line(top, "#38d39f", lw * 1.6, null, true);
    for (let i = 0; i < 4; i++) line([bot[i], top[i]], "#38d39f", lw * 1.6);
    line([[x, y, H], [x + 0.2 * cy, y + 0.2 * sy, H]], "#38d39f", lw * 2.4);
  }
  if (layerOn("cam", "marker") && d2.marker) {
    const q = d2.marker.map(px); g.beginPath(); g.moveTo(...q[0]); for (const p of q.slice(1)) g.lineTo(...p); g.closePath();
    g.strokeStyle = "#7dffc8"; g.lineWidth = lw * 2; g.stroke();
  }
  caption?.();
}
// The floor-mapping layer: the newest fit into this camera, as the chosen method saw it.
// A small caption names the method and whether the map used it; the numbers are in the
// Techniques card.
function floorFitOf(name) {
  let e = null; for (const x of H.events) if (x.tech === "floor" && x.f.cams?.[1] === name) e = x;
  return e;
}
function drawFloorFit(g, F, name, cs) {
  const L = CAM_LAYERS.find(l => l.group === "floorfit" && layerOn("cam", l.key));
  if (!L) return;
  const e = floorFitOf(name), k = L.key === "ff_kept" ? e?.f.kept : L.key.slice(3), m = e && e.f[k];
  let note;
  if (!e) note = "not fitted yet";
  else if (!m || (m.res == null && !m.used)) note = !m ? "not run" : k === "sift" ? `failed: ${m.inliers} matches agreed, 25 needed` : `failed${m.why ? `: ${m.why}` : ""}`;
  else {
    const url = `/img/floorfit_${name}_${k}.png?v=${e.f.t_img}`;
    if (cs.ffUrl !== url) { cs.ffUrl = url; cs.ffImg = null; const im = new Image(); im.onload = () => { if (cs.ffUrl === url) { cs.ffImg = im; drawCam(name); } }; im.src = url; }
    if (cs.ffImg) g.drawImage(cs.ffImg, F.ox, F.oy, F.iw * F.s, F.ih * F.s);
    note = fitStatus(e, k).s;
  }
  return () => captionBox(g, F, L, k, e, note);
}
function captionBox(g, F, L, k, e, note) {
  const from = e?.f.cams?.[0], mname = METHODS.find(x => x[0] === k)?.[1] || "";
  const lines = L.key === "ff_kept" ? [`Floor mapping${from ? ` from ${from}` : ""}`, mname]
    : [`Floor mapping${from ? ` from ${from}` : ""}: ${L.label.replace("Floor mapping: ", "")}`, note];
  g.font = `${12 * F.dpr}px system-ui, sans-serif`; g.textBaseline = "middle";
  const lh = 17 * F.dpr, pad = 6 * F.dpr, x = F.ox + 6 * F.dpr, y = F.oy + 6 * F.dpr;
  if (g.measureText(lines[0]).width + 2 * pad > F.iw * F.s - 12 * F.dpr) lines[0] = L.key === "ff_kept" ? "Floor mapping" : L.label.replace("Floor mapping: ", "");   // small panel: the method alone
  const w = Math.min(F.iw * F.s - 12 * F.dpr, Math.max(...lines.map(t => g.measureText(t).width)) + 2 * pad);
  g.fillStyle = "rgba(10,13,16,.78)"; g.fillRect(x, y, w, lines.length * lh + pad);
  lines.forEach((t, i) => { g.fillStyle = i && e?.f.kept === k ? "#7ff0b0" : "#e6edf3"; g.fillText(t, x + pad, y + pad / 2 + (i + 0.5) * lh, w - 2 * pad); });
}
function camToFloor(name, e) {
  const cs = camState[name], c = camOf(name), P = panels[name];
  if (!cs?.img || !c || cs.imgHQ) return null;
  const r = P.canvas.getBoundingClientRect(), F = fit(P, cs);
  const u = ((e.clientX - r.left) * F.dpr - F.ox) / F.s, v = ((e.clientY - r.top) * F.dpr - F.oy) / F.s;
  if (u < 0 || v < 0 || u > F.iw || v > F.ih) return null;
  const K = c.K, R = c.R, x = (u - K[0][2]) / K[0][0], y = (v - K[1][2]) / K[1][1];
  const d = [R[0][0] * x + R[1][0] * y + R[2][0], R[0][1] * x + R[1][1] * y + R[2][1], R[0][2] * x + R[1][2] * y + R[2][2]];
  if (d[2] >= -1e-6) return null;
  const lam = -c.centre[2] / d[2];
  return [c.centre[0] + lam * d[0], c.centre[1] + lam * d[1], u, v];
}
function describeCamPixel(name, e) {
  const w = camToFloor(name, e);
  if (!w) return camOf(name) ? "" : "camera not placed yet: no floor position";
  return chips(`pixel ${w[2].toFixed(0)}, ${w[3].toFixed(0)}`, floorFacts(w[0], w[1]));
}

// ------------------------------------------------------------------ header pills
function pills() {
  const S = st.S, now = Date.now() / 1000, out = [];
  const since = st.gotAt ? now - st.gotAt : null, tick = S?.stats?.tick_s || 1;
  const hqCls = !st.lastPollOk || now - st.lastPollOk > 5 ? "bad" : since > Math.max(4, 3 * tick) ? "warn" : "ok";
  out.push(`<span class="pill ${hqCls}" title="Time since the dashboard last received a new map from HQ, and the browser↔HQ round trip"><i></i>HQ <span class="k">updated</span> ${ago(since)} <span class="k">rtt</span> ${st.rtt != null ? st.rtt.toFixed(0) + " ms" : "–"}</span>`);
  if (S) {
    const L = S.link;
    if (L) {
      const cls = L.age_s == null ? "bad" : L.age_s < 5 ? "ok" : L.age_s < 15 ? "warn" : "bad";
      out.push(`<span class="pill ${cls}" title="Robot command link (UDP): last reply and its round trip. HQ pings it every 2 s when idle"><i></i>Robot ${L.age_s == null ? "no reply yet" : L.age_s < 5 ? `<span class="k">link</span> ${L.rtt_ms} ms` : `silent ${ago(L.age_s)}`}</span>`);
    } else out.push(`<span class="pill"><i></i>Robot <span class="k">${S.mode?.replay ? "replay" : "not connected"}</span></span>`);
    for (const [n, c] of Object.entries(S.threads?.cams || {})) {
      const cls = c.age_s > 5 ? "bad" : c.fps < 0.4 ? "warn" : "ok";
      out.push(`<span class="pill ${cls}" title="Frames reaching HQ from this camera, and the age of the one used"><i></i>${esc(n)} ${f(c.fps, 1)} <span class="k">fps</span> ${ago(c.age_s)} <span class="k">old</span></span>`);
    }
    const lc = S.livecal, n = lc?.registered?.length || 0;
    out.push(`<span class="pill ${n >= 2 ? "ok" : n ? "warn" : "bad"}" title="Cameras that have placed themselves (no calibration: from the robot marker, the A4 sheet and corners they agree on)"><i></i>${n}/${(S.cam_imgs || []).length} <span class="k">cameras placed</span></span>`);
  }
  $("#pills").innerHTML = out.join("");
}

// ------------------------------------------------------------------ side panel
// ------------------------------------------------------------------ technique performance
// What each technique added to the map. Techniques that run all the time get line graphs
// over the run (one point a tick); those that run now and then get one row per use.
// History comes from /history.json?after=T, fetched incrementally every 2 s.
const H = { start: null, rows: [], events: [], lastT: 0, busy: false };
async function pollHistory() {
  if (H.busy) return;
  H.busy = true;
  try {
    const r = await (await fetch(`/history.json?after=${H.lastT}`, { cache: "no-store" })).json();
    if (r.start !== H.start) {          // first fetch, or HQ restarted: start again from 0
      const had = H.lastT > 0; H.start = r.start; H.rows = []; H.events = []; H.lastT = 0;
      if (had) return;
    }
    if (r.rows.length) { H.rows.push(...r.rows); if (H.rows.length > 3600) H.rows.splice(0, H.rows.length - 3600); }
    if (r.events.length) { H.events.push(...r.events); if (r.events.some(e => e.tech === "floor")) { updateFloorFit(); if (panels.map) panels.map.legend.innerHTML = legendHTML("map"); } }
    const last = Math.max(r.rows.at(-1)?.t ?? 0, r.events.at(-1)?.t ?? 0);
    if (last > H.lastT) H.lastT = last;
  } catch { /* HQ away: the pill says so */ } finally { H.busy = false; }
}
setInterval(pollHistory, 2000); pollHistory();

const nOf = key => r => r.n?.[key] ?? 0;
const CAM_COLOURS = ["#7aa2ff", "#e07ad8", "#8fd18f", "#f0a35e"];
// series: { label, c, get(row), dash }; agg: how ticks that share a pixel combine
const TECHS = [
  { name: "Camera self-placement", how: "bundle adjustment over robot-marker sightings, the A4 sheet and corners both cameras agree on",
    tables: S => [
      evTable("Cameras placed", ["placed"], [["camera", e => esc(e.f.cam)], ["± position", e => `${e.f.pos_cm ?? "–"} cm`], ["± angle", e => `${e.f.angle_deg ?? "–"}°`], ["keyframes", e => e.f.keyframes]]),
      evTable("Refits", ["refit"], [["keyframes", e => e.f.keyframes], ["residual", e => ok(e.f.rms_px) ? `${e.f.rms_px} px` : "–"],
        ...camNames(S).flatMap(k => [[`${k} moved`, e => e.f.cams?.[k] ? `${e.f.cams[k].moved_cm} cm` : "–"],
                                     [`${k} ±`, e => e.f.cams?.[k] ? `${e.f.cams[k].pos_cm ?? "–"} cm` : "–"]])])],
    charts: S => [{ title: "Camera position uncertainty", unit: "cm", agg: "last",
      series: camNames(S).map((k, i) => ({ label: k, c: CAM_COLOURS[i % 4], dash: i % 2 ? "4 3" : null, get: r => r.cam_cm?.[k] })) }] },
  { name: "A4 sheet", how: "ChArUco detection, then dense ECC against the rendered sheet",
    tables: () => [evTable(null, ["sheet"], [["squares seen", e => e.f.squares ?? "–"], ["corner pairs", e => e.f.corner_pairs]])] },
  { name: "Consensus search", how: "which corner pairs between the cameras one placement explains",
    tables: () => [evTable(null, ["consensus"], [["cameras", e => esc(e.f.pair)], ["pairs explained", e => e.f.corners], ["on the sheet", e => e.f.sheet],
      ["edges", e => e.f.edges], ["moved", e => `${e.f.moved_deg}°`], ["", e => e.f.ambiguous ? '<span class="tag warn">ambiguous</span>' : ""]])] },
  { name: "Floor mapping between the cameras", how: "where the floor in one picture lands in the other: a homography from the poses, then refined",
    mission: S => [fitChosen(), fitContribution()],
    tables: S => [fitPictures(), fitContribution(),
      evTable("Every fit", ["floor"], [["cameras", e => esc((e.f.cams || []).join(" → "))],
      ["poses only", e => fres(e.f.pose)],
      ["RANSAC on matched pairs", e => e.f.pairs ? fres(e.f.pairs, e.f.pairs.used === false && e.f.pairs.why ? esc(e.f.pairs.why) : `${e.f.pairs.inliers} of ${e.f.pairs.offered}`) : na()],
      ["SIFT + RANSAC on floor texture", e => e.f.sift ? fres(e.f.sift, `${e.f.sift.inliers} inliers`) : na()],
      ["direct alignment (ECC), judged on the sheet", e => e.f.direct ? fres(e.f.direct, `${e.f.direct.med0 != null ? `sheet ${e.f.direct.med0} → ${e.f.direct.med ?? "–"}` : ""}${e.f.direct.used ? `, moved ${e.f.direct.moved_px} px` : e.f.direct.why ? `, ${esc(e.f.direct.why)}` : ""}`) : na()],
      ["kept", e => `<b>${e.f.final_res ?? "–"}</b>`]], 4)],
    charts: () => [{ title: "Corners removed or weakened per tick, floor seen through them", unit: "", agg: "max", series: [{ label: "weakened", c: "#6ec6ff", get: nOf("cam_seen_through") }, { label: "removed", c: "#2f8fe0", dash: "4 3", get: nOf("cam_removed") }] },
      { title: "Corner candidates rejected as floor per tick", unit: "", agg: "max", series: [{ label: "rejected", c: "#9aa4ae", get: r => r.filt ? r.filt[0] - r.filt[1] : null }] }] },
  { name: "Corner matching between the cameras", how: "candidates on epipolar lines, then each filter in turn",
    tables: () => [filterTable()],
    charts: () => [{ title: "Corners accepted per tick", unit: "", agg: "max", series: [{ label: "accepted", c: "#ffd24a", get: r => r.filt?.[4] }] }] },
  { name: "Robot marker localisation", how: "ray through the marker centre meets the plane at the marker's height",
    now: S => { const seen = H.rows.length ? H.rows.filter(r => r.views > 0).length / H.rows.length : null;
      return seen != null ? `<span class="muted small">seen in ${pct(seen)} of ticks</span>` : ""; },
    charts: () => [{ title: "Robot position uncertainty", unit: "mm", agg: "last", series: [{ label: "robot", c: "#38d39f", get: r => r.rsig_mm }] }] },
  { name: "Robot body and ToF beam cut the uncertainty", how: "Monte Carlo over camera-pose hypotheses: corners can't sit where the robot proved space empty",
    tables: S => [clipTable(S)],
    charts: S => [
      { title: "Camera position uncertainty, with the robot's evidence", unit: "cm", agg: "last",
        series: camNames(S).flatMap((k, i) => [{ label: `${k} cameras alone`, c: CAM_COLOURS[i % 4], dash: "4 3", get: r => r.clip?.cam0_cm?.[k] }, { label: `${k} with robot evidence`, c: CAM_COLOURS[i % 4], get: r => r.clip?.cam_cm?.[k] }]) },
      { title: "Corners whose uncertainty was cut", unit: "", agg: "last", series: [{ label: "corners", c: "#ff9f43", get: r => r.clip?.cut }] }] },
  { name: "Time-of-flight wall map", how: "each reading one thing somewhere on its arc (2/3 real by Laplace's rule), moved off cells later beams pass through; one vote per distinct pose",
    charts: () => [{ title: "Wall cells", unit: "", agg: "last", series: [{ label: "likely (>50%)", c: "#ff5a36", get: r => r.tof_likely }, { label: "firm (>80%)", c: "#ffb38a", dash: "4 3", get: r => r.tof_firm }] }] },
  { name: "Planner", how: "A* on length ÷ chance the way is clear",
    charts: () => [{ title: "Planned path length", unit: "m", agg: "last", series: [{ label: "path", c: "#ff4fd8", get: r => r.path_m }] }] },
];
// The newest fit in each direction: each method's numbers, which one the map used, and a
// button that shows what it calls floor and standing as a layer on the receiving camera.
function fitPictures() {
  const fits = {}; for (const e of H.events) if (e.tech === "floor") fits[(e.f.cams || []).join(" → ")] = e;
  const dirs = Object.entries(fits);
  if (!dirs.length) return `<div class="muted small">not fitted yet</div>`;
  return dirs.map(([dir, e]) => { const to = e.f.cams?.[1];
    return `<div class="sub-h">Latest fit, ${esc(dir)} <span class="faint">${new Date(e.t * 1000).toLocaleTimeString()}</span></div>
    <div class="tscroll"><table class="events"><tr><th>method</th><th>disagreement</th><th>floor</th><th>standing</th><th>fit</th><th>map</th><th></th></tr>
    ${METHODS.map(([k, name, d]) => { const m = e.f[k], kept = e.f.kept === k, failed = !m || (m.res == null && !m.used);
      const fitTxt = !m ? "not run" : k === "pairs" ? (failed && m.why ? esc(m.why) : `${m.inliers} of ${m.offered} inliers`) : k === "sift" ? `${m.inliers} inlier${m.inliers === 1 ? "" : "s"}${failed ? ", 25 needed" : ""}` : k === "direct" ? `sheet ${m.med0 ?? "–"} → ${m.med ?? "–"}, moved ${m.moved_px ?? "–"} px` : "";
      const fs = fitStatus(e, k), status = fs.cls === "ok" ? '<span class="tag ok">used for the map</span>' : `<span class="faint">${esc(fs.s)}</span>`;
      return `<tr title="${esc(d)}"><td>${esc(name)}</td><td class="num">${failed ? "–" : m.res?.toFixed(3) ?? "–"}</td><td class="num">${failed ? "–" : pct(m.floor)}</td><td class="num">${failed ? "–" : pct(m.standing)}</td>
        <td class="num faint">${m ? fitTxt : ""}</td><td>${status}</td><td>${failed || !to ? "" : `<button class="mini" data-fitlayer="${k}" title="Show what this method calls floor and standing on the map and the camera views">${layerOn("map", `ff_${k}`) && layerOn("cam", `ff_${k}`) ? "hide" : "show"}</button>`}</td></tr>`; }).join("")}</table></div>`; }).join("");
}
// "show" turns the method's layer on in the map and the camera views alike
document.addEventListener("click", e => {
  const b = e.target.closest?.("[data-fitlayer]"); if (!b) return;
  const key = `ff_${b.dataset.fitlayer}`, on = !(layerOn("map", key) && layerOn("cam", key));
  setLayer("map", key, on); setLayer("cam", key, on); applyLayers(); renderSide();
});
// Mission view: only the mapping the map uses, per direction.
function fitChosen() {
  const fits = {}; for (const e of H.events) if (e.tech === "floor") fits[(e.f.cams || []).join(" → ")] = e;
  const dirs = Object.entries(fits);
  if (!dirs.length) return `<div class="muted small">not fitted yet</div>`;
  const on = layerOn("map", "ff_kept") && layerOn("cam", "ff_kept");
  return `<div class="tscroll"><table class="events"><tr><th>cameras</th><th>method used</th><th>disagreement</th><th>floor</th><th>standing</th><th>fitted</th></tr>
    ${dirs.map(([dir, e]) => { const k = e.f.kept, m = e.f[k] || {};
      return `<tr><td>${esc(dir)}</td><td>${esc(METHODS.find(x => x[0] === k)?.[1] || k)}</td><td class="num">${e.f.final_res ?? "–"}</td><td class="num">${pct(m.floor)}</td><td class="num">${pct(m.standing)}</td><td class="num">${new Date(e.t * 1000).toLocaleTimeString()}</td></tr>`; }).join("")}</table></div>
    <button class="mini" data-fitlayer="kept" title="Show what the mapping calls floor and standing on the map and the camera views">${on ? "hide" : "show on the map and cameras"}</button>`;
}
// What the kept mapping put on the map: it decides which pixels are floor, so it rejects corner
// candidates on the floor and removes corners a camera sees floor through.
function fitContribution() {
  const rows = H.rows; if (!rows.length) return "";
  const sum = f => rows.reduce((a, r) => a + (f(r) || 0), 0), last = rows.at(-1);
  const items = [["Corner candidates rejected as floor", r => r.filt ? r.filt[0] - r.filt[1] : 0], ["Corners weakened: floor seen through", nOf("cam_seen_through")], ["Corners removed: floor seen through", nOf("cam_removed")]];
  return `<div class="sub-h">What it put on the map</div><table class="events"><tr><th></th><th>last tick</th><th>whole run</th></tr>
    ${items.map(([n, g]) => `<tr><td>${esc(n)}</td><td class="num">${g(last) || 0}</td><td class="num">${sum(g).toLocaleString()}</td></tr>`).join("")}</table>`;
}
function camNames(S) { return Object.keys(S.livecal?.sigma || {}); }
const na = () => '<span class="faint">not run</span>';
function fres(x, extra) {           // one method's result in the floor-mapping table
  const r = x?.res != null ? x.res.toFixed(3) : "";
  return x?.used === false ? `<span class="faint">${r ? r + " " : ""}not kept${extra ? `<br>${extra}` : ""}</span>` : `${r}${extra ? `<br><span class="faint">${extra}</span>` : ""}`;
}
// One table per kind of use: time first, then that kind's own columns.
function evTable(title, kinds, cols, limit = 5) {
  const ev = H.events.filter(e => kinds.includes(e.tech));
  const head = title ? `<div class="sub-h">${esc(title)}</div>` : "";
  if (!ev.length) return `${head}<div class="muted small">not used yet</div>`;
  const shown = ev.slice(-limit).reverse();
  return `${head}<div class="tscroll"><table class="events"><tr><th>time</th>${cols.map(([h]) => `<th>${esc(h)}</th>`).join("")}</tr>
    ${shown.map(e => `<tr><td class="num">${new Date(e.t * 1000).toLocaleTimeString()}</td>${cols.map(([, g]) => `<td class="num">${g(e) ?? "–"}</td>`).join("")}</tr>`).join("")}</table></div>
    ${ev.length > limit ? `<div class="faint small">${ev.length - limit} earlier not shown</div>` : ""}`;
}
const FILTERS = [["Epipolar candidates", "on each other's epipolar line, inside the room"], ["Floor residual", "not floor in both views"],
  ["Edge directions", "edges leaving the corner agree (vertical or horizontal in 3D)"], ["Plane-warped NCC", "patches correlate > 0.6"], ["Mutual best", "each other's best partner"]];
function filterTable() {
  const rows = H.rows.filter(r => r.filt);
  if (!rows.length) return `<div class="muted small">not run yet</div>`;
  const tot = FILTERS.map((_, i) => rows.reduce((a, r) => a + (r.filt[i] || 0), 0)), last = rows.at(-1).filt;
  return `<div class="tscroll"><table class="events"><tr><th>stage</th><th>keeps</th><th>last tick</th><th>whole run</th><th>of previous</th></tr>
    ${FILTERS.map(([n, d], i) => `<tr><td>${esc(n)}</td><td class="faint">${esc(d)}</td><td class="num">${last[i]}</td><td class="num">${tot[i].toLocaleString()}</td><td class="num">${i && tot[i - 1] ? pct1(tot[i] / tot[i - 1]) : ""}</td></tr>`).join("")}</table></div>
    <div class="sub-h">What it put on the map</div><table class="events"><tr><th></th><th>last tick</th><th>whole run</th></tr>
      ${[["New corners", "cam_new"], ["Corners matched again (firmer)", "cam_again"]].map(([n, k]) => `<tr><td>${n}</td><td class="num">${H.rows.at(-1).n?.[k] ?? 0}</td><td class="num">${H.rows.reduce((a, r) => a + (r.n?.[k] || 0), 0).toLocaleString()}</td></tr>`).join("")}</table>
    <div class="faint small">${rows.length} ticks</div>`;
}
function clipTable(S) {
  const c = S.clip;
  if (!c) return `<div class="muted small">needs the robot seen by a placed camera pair</div>`;
  return `<div class="tscroll"><table class="events"><tr><th>camera</th><th>± position, cameras alone</th><th>with robot evidence</th><th>± angle, alone</th><th>with</th></tr>
    ${Object.entries(c.cams).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v.before_cm} cm</td><td class="num"><b>${v.after_cm} cm</b></td><td class="num">${v.before_deg}°</td><td class="num"><b>${v.after_deg}°</b></td></tr>`).join("")}</table></div>
    <table class="kv" style="margin-top:6px">
      <tr><td>Corners cut</td><td class="v">${c.cut} of ${c.corners}<span class="src">mean ${pct1(c.mass_cut)} of each sphere removed</span></td></tr>
      <tr><td>Proven-empty shapes</td><td class="v">${c.shapes}<span class="src">robot body and ToF beam, last 20 s</span></td></tr>
      <tr><td>Pose hypotheses left</td><td class="v">${c.ess} of ${c.n}<span class="src">effective number after weighting</span></td></tr>
    </table>`;
}

// A line graph: time across (the whole run so far), one y axis, 2 px lines, gaps where a
// value is missing. Ticks that share a pixel are combined (agg), so spikes stay visible.
const niceCeil = v => { const p = 10 ** Math.floor(Math.log10(v)), m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; };
const CHARTS = {}; let chartSeq = 0, hover = null;
const CW = 340, CH = 74, PL = 30, PR = 6, PT = 6, PB = 14;
function lineChart(spec) {
  const rows = H.rows; if (rows.length < 2) return `<div class="chart-empty">collecting data</div>`;
  const id = `ch${chartSeq++}`, t0 = rows[0].t, t1 = rows.at(-1).t, span = Math.max(t1 - t0, 1);
  const nb = Math.min(CW - PL - PR, rows.length), bx = [], bt = [], vals = spec.series.map(() => []);
  let bi = -1;
  for (const r of rows) {
    const b = Math.min(nb - 1, Math.floor((r.t - t0) / span * nb));
    if (b !== bi) { bi = b; bx.push(b); bt.push(r.t); spec.series.forEach((_, k) => vals[k].push(null)); }
    spec.series.forEach((s, k) => {
      const v = s.get(r); if (!ok(v)) return;
      const a = vals[k], cur = a[a.length - 1];
      a[a.length - 1] = cur == null ? +v : spec.agg === "max" ? Math.max(cur, +v) : +v;
    });
    bt[bt.length - 1] = r.t;
  }
  let dmax = 0, any = false; for (const a of vals) for (const v of a) if (v != null) { any = true; if (v > dmax) dmax = v; }
  if (!any) return `<div class="chart-empty">${esc(spec.title)}: not used yet</div>`;
  if (dmax === 0) return `<div class="chart-empty">${esc(spec.title)}: nothing added yet</div>`;
  const ymax = spec.unit === "%" ? Math.min(100, niceCeil(dmax)) : niceCeil(dmax);
  const X = i => PL + (nb > 1 ? bx[i] / (nb - 1) : 0) * (CW - PL - PR), Y = v => PT + (1 - v / ymax) * (CH - PT - PB);
  const paths = vals.map((a, k) => {
    let d = "", pen = false;
    a.forEach((v, i) => { if (v == null) { pen = false; return; } d += `${pen ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; });
    const s = spec.series[k];
    return `<path d="${d}" fill="none" stroke="${s.c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/>`;
  }).join("");
  const fmt = v => (Number.isInteger(v) ? String(v) : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : String(+v.toFixed(2))) + (spec.unit === "%" ? "%" : "");
  const top = ymax;
  CHARTS[id] = { spec, bt, vals, X, Y, fmt };
  const legend = spec.series.length > 1 ? `<div class="chart-legend">${spec.series.map(s => `<span><svg width="18" height="6"><line x1="1" y1="3" x2="17" y2="3" stroke="${s.c}" stroke-width="2"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/></svg>${esc(s.label)}</span>`).join("")}</div>` : "";
  return `<div class="chart"><div class="chart-title">${esc(spec.title)}${spec.unit && spec.unit !== "%" ? ` <span class="faint">(${esc(spec.unit)})</span>` : ""}</div>${legend}
  <svg class="lc" data-chart="${id}" viewBox="0 0 ${CW} ${CH}" width="100%" preserveAspectRatio="xMinYMin meet">
    <line x1="${PL}" y1="${Y(0)}" x2="${CW - PR}" y2="${Y(0)}" class="ax"/><line x1="${PL}" y1="${Y(top)}" x2="${CW - PR}" y2="${Y(top)}" class="gr"/>
    <text x="${PL - 4}" y="${Y(top) + 3}" text-anchor="end">${fmt(top)}</text><text x="${PL - 4}" y="${Y(0) + 3}" text-anchor="end">0</text>
    <text x="${PL}" y="${CH - 2}">${ago(t1 - t0)} ago</text><text x="${CW - PR}" y="${CH - 2}" text-anchor="end">now</text>
    ${paths}<line class="xh" x1="-10" x2="-10" y1="${PT}" y2="${CH - PB}"/><rect class="hit" x="${PL}" y="0" width="${CW - PL - PR}" height="${CH}"/>
  </svg></div>`;
}
const tip = document.body.appendChild(el(`<div class="chart-tip"></div>`));
function showHover(svg, clientX) {
  const C = CHARTS[svg.dataset.chart]; if (!C) return;
  const r = svg.getBoundingClientRect(), x = (clientX - r.left) / r.width * CW;
  let best = 0; for (let i = 0; i < C.bt.length; i++) if (Math.abs(C.X(i) - x) < Math.abs(C.X(best) - x)) best = i;
  const xh = svg.querySelector(".xh"); xh.setAttribute("x1", C.X(best)); xh.setAttribute("x2", C.X(best));
  const now = H.rows.at(-1)?.t ?? C.bt.at(-1);
  tip.innerHTML = `<div class="faint">${new Date(C.bt[best] * 1000).toLocaleTimeString()} (${ago(now - C.bt[best])} ago)</div>` +
    C.spec.series.map((s, k) => `<div><i style="background:${s.c}"></i>${esc(s.label)} <b>${C.vals[k][best] == null ? "–" : C.fmt(C.vals[k][best]) + (C.spec.unit && C.spec.unit !== "%" ? " " + C.spec.unit : "")}</b></div>`).join("");
  tip.style.display = "block";
  const tx = r.left + C.X(best) / CW * r.width;
  tip.style.left = `${Math.min(innerWidth - tip.offsetWidth - 8, Math.max(8, tx - tip.offsetWidth / 2))}px`;
  tip.style.top = `${r.top - tip.offsetHeight - 6}px`;
}
document.addEventListener("pointermove", e => {
  const svg = e.target.closest?.("svg.lc");
  if (!svg) { if (hover) { hover = null; tip.style.display = "none"; } return; }
  hover = { idx: [...document.querySelectorAll("svg.lc")].indexOf(svg), x: e.clientX }; showHover(svg, e.clientX);
});
function reHover() { // the side panel re-renders each scene: put the crosshair back
  if (!hover) return; const svg = document.querySelectorAll("svg.lc")[hover.idx]; if (svg) showHover(svg, hover.x); else tip.style.display = "none";
}
function techCard(S) {
  for (const k in CHARTS) delete CHARTS[k]; chartSeq = 0;
  return `<div class="card"><h3>Techniques <span class="sub">what each added</span></h3>
    <div class="techs">${TECHS.map((T, i) => `<div class="techp" id="tech-${i}"><div class="techp-h" data-fold="tech:${esc(T.name)}"><b>${esc(T.name)}</b></div>
      <div class="techp-how">${esc(T.how)}</div>
      ${T.now ? `<div class="techp-now">${T.now(S)}</div>` : ""}
      ${(st.mode !== "dev" && T.mission ? T.mission(S) : T.tables ? T.tables(S) : []).join("")}
      ${(T.charts ? T.charts(S) : []).filter(c => c.series.length).map(lineChart).join("")}</div>`).join("")}</div></div>`;
}
// ---- Loop timing as a contents page: each stage a bundle of methods (hq/spans.py) ----
const fms = v => !ok(v) ? "–" : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2);
const pctS = v => v == null ? "–" : `${Math.round(100 * v)}%`;
function perN(c) {                      // how the time grows with the work done (fitted over the last ticks)
  const q = c.per_n; if (!q) return "";
  const u = q.n_med >= 1000 ? 1000 : q.n_med >= 100 ? 100 : q.n_med >= 10 ? 10 : 1;
  const v = q.ms_per * u;
  return `<span title="least-squares fit over the last ticks: ${fms(q.base_ms)} ms + ${q.ms_per} ms per item; r = ${q.r}; ${q.n_last} items this tick">${v >= 0 ? "+" : ""}${fms(v)} ms / ${u}${Math.abs(q.r) < 0.5 ? ' <span class="faint">(weak)</span>' : ""}</span>`;
}
// One node of the timing tree: its name on its own line, then its numbers, each with its label
// above it (a table squeezed the names to a few characters in a narrow pane). A node with methods
// under it folds (click its name); stages start folded, so the tree reads as a contents page.
function timingNode(c, path, depth, maxv) {
  const kids = c.children || [], key = `lt:${path}`;
  const cell = (lbl, v, tip) => `<div class="lt-v"${tip ? ` title="${esc(tip)}"` : ""}><span class="lt-l">${lbl}</span><span class="num">${v}</span></div>`;
  const head = `<div class="lt-name"${kids.length ? ` data-fold="${esc(key)}"` : ""} title="${c.calls != null ? `${c.calls} call${c.calls === 1 ? "" : "s"} this tick` : ""}">${esc(c.name)}${kids.length ? ` <span class="faint">(${kids.length})</span>` : ""}</div>
    <div class="lt-bar"><span class="bar"><span style="width:${100 * Math.min(1, c.med / maxv)}%"></span><span class="p90" style="width:${100 * Math.max(0, Math.min(1, c.p90 / maxv) - Math.min(1, c.med / maxv))}%"></span></span></div>
    <div class="lt-vals">${cell("now", fms(c.last))}${cell("median", fms(c.med))}${cell("p90", fms(c.p90))}${cell("of tick", pctS(c.share), "median share of the median tick")}${cell("of swing", pctS(c.var_share), "share of the tick-to-tick variation it explains: cov(method, tick) / var(tick)")}${c.per_n ? cell("per work", perN(c), "fitted ms per item of work it did (corners, points, cells, nodes)") : ""}</div>`;
  return `<div class="lt-node lt-d${Math.min(depth, 3)}">${head}${kids.length ? `<div class="lt-kids">${kids.map((k, i) => timingNode(k, `${path}/${k.name}`, depth + 1, maxv)).join("")}</div>` : ""}</div>`;
}
function timingCard(S) {
  const T = S.stats?.timing_tree;
  if (!T) return `<div class="card"><h3>Loop timing</h3><div class="muted small">collecting ticks</div></div>`;
  const maxv = Math.max(...T.stages.map(s => s.p90), 1);
  const top = [...T.stages].sort((a, b) => (b.var_share ?? 0) - (a.var_share ?? 0))[0];
  return `<div class="card"><h3>Loop timing <span class="sub">median ${fms(T.tick.med)} ms, 90% under ${fms(T.tick.p90)} ms, over ${T.ticks} ticks</span></h3>
    ${top?.var_share != null ? `<div class="muted small" style="margin-bottom:6px">Most of the tick-to-tick swing: <b>${esc(top.name)}</b> (${pctS(top.var_share)}).</div>` : ""}
    <div class="lt-tree">${T.stages.map(st_ => timingNode(st_, st_.name, 0, maxv)).join("")}</div>
    <div class="faint small" style="margin-top:6px">ms. Click a stage to open its methods. Bar: median, lighter to the 90th percentile. "of swing" adds up to 100% over the stages: a stage with a small median can still be what makes ticks slow.</div></div>`;
}

// ---- Why the plan changed (planner.PlanLog) ----
function shownDecision(S) {
  const ds = (S.drive?.decisions || []).filter(x => x.kind === "re-plan");
  return ds.find(x => x.n === st.replanSel) || ds.at(-1);
}
document.addEventListener("click", e => {
  const b = e.target.closest?.("[data-replan]"); if (!b) return;
  st.replanSel = +b.dataset.replan; if (st.S) { buildDynamic(st.S); renderSide(); }
});
const srcName = { tof: "ToF", objects: "camera obstacles", fog: "unknown space" };
// One line for why a re-plan happened (the full sentence is the tooltip).
function shortWhy(x) {
  if (x.kind !== "re-plan") return esc(x.kind);
  const o = x.old || {}, c = x.culprits?.[0];
  const main = c ? Object.entries(c.sources).sort((a, b) => (b[1][1] - b[1][0]) - (a[1][1] - a[1][0]))[0] : null;
  const by = main && main[1][1] - main[1][0] > 0.005 ? `, mostly ${srcName[main[0]]}` : "";
  return o.blocked_at ? `old way blocked at (${f(o.blocked_at[0])}, ${f(o.blocked_at[1])})${by}`
    : `old way ${o.cost_then ?? "–"} → ${o.cost_now ?? "–"}, new one cheaper${by}`;
}
function planCard(S) {
  const d = S.drive; if (!d) return "";
  const ds = d.decisions || [], sel = shownDecision(S), now = S.t;
  const turnTxt = ok(d.turn_m_per_rad) ? `Turning costs ${(d.turn_m_per_rad * 100).toFixed(0)} cm of clear floor per radian beyond the 25° steering absorbs, ${d.moves && d.moves.turn >= 3 && d.moves.forward >= 3 ? `measured from the robot's own bursts (${d.moves.turn} turns, ${d.moves.forward} forward)` : `from the body width until 3 turns and 3 forward bursts are measured`}.` : "";
  const about = `Every tick the planner chooses afresh on the new map. When its way leaves the old one, the old way (from where the robot is now) is re-costed on the new map and the two are compared: cost = metres ÷ chance of getting through, plus the turn at the start. ${turnTxt}`;
  const way = (n, w, old) => `<tr><td>${n}</td><td>${old ? `${w.cost_then ?? "–"} → <b>${w.cost_now}</b>` : `<b>${w.cost}</b>`}</td><td>${w.length}</td><td>${w.turn_deg}°</td><td${old && w.blocked_at ? ' class="warnc" title="blocked here"' : ""}>${pct(w.max_p)}</td></tr>`;
  const ev = c => [...(c.tof_cells || []).slice(0, 2).map(t => `<span title="a ${t.d_mm ?? "–"} mm reading ${t.age_s != null ? ago(t.age_s) + " ago" : ""}: ${pct(t.p)} real, ${pct(t.within)} of its ${t.cells}-cell arc within reach (nearest ${Math.round(t.dist_m * 100)} cm), ${t.misses} beams through it since">ToF ${t.d_mm ?? "–"} mm, ${t.age_s != null ? ago(t.age_s) : "–"} ago, ${pct(t.p)} real, ${pct(t.within)} of arc in reach</span>`),
    ...(c.objects || []).map(o => `obstacle (${f(o.xy[0])}, ${f(o.xy[1])}) ${pct(o.p)} real ±${Math.round(o.sigma * 100)} cm`)].join("<br>");
  const culprit = c => { const ch = Object.entries(c.sources).filter(([, v]) => Math.abs(v[1] - v[0]) > 0.005);
    return `<div><span class="xy">(${f(c.xy[0])}, ${f(c.xy[1])}) ${c.turning ? "turning" : c.heading_deg != null ? `facing ${c.heading_deg}°` : ""}</span>
      ${pct(c.p_then)} → <b>${pct(c.p_now)}</b>
      ${ch.length ? ch.map(([k, v]) => `<span class="src-${k}">${srcName[k]} ${pct(v[0])}→${pct(v[1])}</span>`).join(" ") : '<span class="faint">no source changed here</span>'}
      ${ev(c) ? `<div class="ev">${ev(c)}</div>` : ""}</div>`; };
  return `<div class="card"><h3>Planner decisions <span class="sub" title="${esc(about)}">why the plan changed ⓘ</span></h3>
    ${sel ? `<div class="dec-head"><b>${new Date(sel.t * 1000).toLocaleTimeString()}</b><span>${ago(now - sel.t)} ago</span><span>robot (${f(sel.robot[0])}, ${f(sel.robot[1])}) ${sel.robot[2]}°</span><span>ToF ${sel.tof_mm ?? "–"} mm</span><span title="unknown space taken as this likely occupied">fog ${pct(sel.prior)}</span></div>
      <div class="dec-why" title="${esc(sel.reason || "")}">${shortWhy(sel)}</div>
      <table class="ways"><tr><th>way</th><th>cost</th><th>m</th><th>turn</th><th>worst</th></tr>${way("old", sel.old, true)}${way("new", sel.new, false)}</table>
      ${sel.culprits?.length ? `<div class="fold-sec"><div class="sub-h" data-fold="plan:where">Where the old way got dearer (${sel.culprits.length})</div><div class="culprits">${sel.culprits.map(culprit).join("")}</div></div>`
        : `<div class="faint small" style="margin-top:4px">Nothing on the old way got dearer: from where the robot is now, the new way is cheaper.</div>`}`
      : `<div class="faint small" style="margin-top:6px">No change of plan yet.</div>`}
    ${ds.length ? `<div class="fold-sec"><div class="sub-h" data-fold="plan:recent">Recent (${ds.length})</div><div class="dec-list">${[...ds].reverse().map(x => `<div${x === sel ? ' class="sel"' : ""}><span class="num faint">${new Date(x.t * 1000).toLocaleTimeString()}</span><span>${esc(x.kind)}</span><span class="r" title="${esc(x.reason || "")}">${shortWhy(x)}</span><span>${x.kind === "re-plan" ? `<button class="mini" data-replan="${x.n}">${x === sel ? "on map" : "show"}</button>` : ""}</span></div>`).join("")}</div></div>` : ""}
  </div>`;
}

// The robot has stopped trying: say so, why, and what to do, where it can't be missed.
function stuckBanner(d) {
  const s = d?.status || "";
  if (!d?.goal || !/no way through|boxed in|goal is \(probably\) occupied|outside the mapped area/.test(s)) return "";
  const what = /boxed in/.test(s) ? "Stopped: boxed in, no room to turn or back off"
    : /occupied/.test(s) ? "Stopped: the goal looks occupied"
    : /outside/.test(s) ? "Stopped: " + s.replace(/^waiting: /, "")
    : "Stopped: no way to the goal";
  const why = /no way through/.test(s) ? "Every route is blocked on the map (red: over 50% likely to hit something). It keeps re-planning each tick and moves again as soon as a way opens."
    : "It keeps checking each tick.";
  return `<div class="stuck"><b>${esc(what)}</b><div class="why">${esc(why)} Click a new goal, or right-click to cancel.</div></div>`;
}
// The "cameras may move" assumption (livecal.may_move), switchable here: off, placement
// evidence adds up and the poses settle; on, each pass replaces the last and a camera that
// disagrees is re-placed. Switch it on before moving a camera.
let mayMovePending = null;      // {v, t}: what was just clicked, until HQ reports it (or 5 s)
function camSwitch(lc) {
  if (lc.may_move == null) return "";
  if (mayMovePending && (lc.may_move === mayMovePending.v || Date.now() - mayMovePending.t > 5000)) mayMovePending = null;
  const on = mayMovePending ? mayMovePending.v : !!lc.may_move;
  return `<div class="camswitch"><label><input type="checkbox" data-maymove ${on ? "checked" : ""}> Cameras may move</label>
    <span class="muted">${on ? "each placement pass replaces the last; a camera that disagrees is re-placed"
                              : "taken as still: placement evidence adds up and the poses settle. Tick this before moving a camera."}</span>
    ${lc.move_warning ? `<div class="status-line warn">${esc(lc.move_warning)}</div>` : ""}</div>`;
}
document.addEventListener("change", e => {
  const b = e.target.closest?.("[data-maymove]"); if (!b) return;
  mayMovePending = { v: b.checked, t: Date.now() };
  fetch("/cameras", { method: "POST", headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({ may_move: b.checked }) }).catch(() => {});
});
// ---- What the planner plans around (POST /sources), and a button that makes the 3D map show
// just that: the sources it uses and what it made of them (collision chance, path) ----
const SOURCES = [
  ["corners", "Camera obstacles (corners)", "blue solids: clusters of corners both cameras matched", ["obstacles"]],
  ["blankets", "Blankets (from the robot)", "solid, fog at even odds, spikes, floor outside the room", ["blankets"]],
  ["tof", "Time-of-flight readings", "each reading one thing somewhere on its arc", ["tofwall", "beam"]],
  ["unknown", "Unknown-space guess", "columns nothing has seen, as likely occupied as the seen ones (off with blankets: their fog stands for it)", ["fog", "unseen"]],
];
const PLANNER_ALWAYS = ["hazard", "path", "replan", "clear", "free", "cams", "grid"];   // what the planner made of it, and context
// where the blankets are: the background edge map (about a minute a run) and what was fired
function blanketProgress(S) {
  const b = S.blankets, ps = S.plan_sources;
  if (!b || !ps?.can_blankets) return "";
  const have = b.edge_map != null, last = b.last_job_s ?? 60;
  let bar = "";
  if (b.job_s != null) {
    const f = Math.min(b.job_s / last, 0.97);
    bar = `<div class="lt-bar"><div class="bar"><div style="width:${(100 * f).toFixed(0)}%"></div></div></div>
      <div class="muted">Edge map ${have ? b.edge_map + 1 : 1} running: ${b.job_s} s of about ${last} s${b.last_job_s == null ? " (first run: a guess)" : ""}</div>`;
  } else if (b.loading) bar = `<div class="muted">Edge map done; loading…</div>`;
  else bar = `<div class="muted">${esc(b.status || "")}${b.frames != null && b.frames < 8 ? ` · ${b.frames}/8 still frames for the next` : ""}</div>`;
  const now = have ? `<div><b>Edge map ${b.edge_map}</b> (${Math.round(b.map_age_s / 60)} min old): ${b.objects} objects, ${b.solid_l} L solid, ${b.fog_l} L fog, ${b.spikes} spikes</div>`
    : `<div class="status-line warn">No blankets yet${ps.blankets && !ps.unknown ? ": until they come the planner keeps its unknown-space guess on" : ""}. Wait for the first edge map before sending the robot anywhere.</div>`;
  return `<div class="blanket-prog">${now}${bar}</div>`;
}
let srcPending = null;          // {src, t}: what was just clicked, until HQ reports it (or 5 s)
function sourcesCard(S) {
  const ps = S.plan_sources; if (!ps) return "";
  if (srcPending && (SOURCES.every(([k]) => !(k in srcPending.src) || ps[k] === srcPending.src[k]) || Date.now() - srcPending.t > 5000)) srcPending = null;
  const v = k => srcPending && k in srcPending.src ? srcPending.src[k] : !!ps[k];
  return `<div class="card"><h3>Planner sources <span class="sub">what the plan avoids</span></h3>
    <div class="srcs">${SOURCES.map(([k, lbl, d]) => { const dis = k === "blankets" && !ps.can_blankets;
      return `<label class="src-row${dis ? " dis" : ""}"><input type="checkbox" data-src="${k}" ${v(k) ? "checked" : ""} ${dis ? "disabled" : ""}>
        <span><b>${esc(lbl)}</b><span class="muted">${esc(dis ? "start HQ with --blankets to use these" : d)}</span></span></label>`; }).join("")}</div>
    ${blanketProgress(S)}
    <button class="btn" id="src-sync" title="Turn the 3D map's layers to exactly these sources plus what the planner made of them (collision chance, path, last change of plan, turning circle, space the robot proved empty); everything else off">Show only what the planner uses</button></div>`;
}
document.addEventListener("change", e => {
  const b = e.target.closest?.("[data-src]"); if (!b) return;
  srcPending = { src: { ...(srcPending?.src || {}), [b.dataset.src]: b.checked }, t: Date.now() };
  fetch("/sources", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ [b.dataset.src]: b.checked }) }).catch(() => {});
});
document.addEventListener("click", e => {
  if (!e.target.closest?.("#src-sync")) return;
  const ps = st.S?.plan_sources || {};
  const want = new Set(PLANNER_ALWAYS);
  for (const [k, , , layers] of SOURCES) if (srcPending?.src?.[k] ?? ps[k]) layers.forEach(l => want.add(l));
  for (const l of MAP_LAYERS) setLayer("map", l.key, want.has(l.key));
  applyLayers();
});
function sideMission(S) {
  const d = S.drive, r = S.robot, lc = S.livecal || {}, m = S.metrics || {}, sp = S.space;
  const dist = d?.goal && r ? Math.hypot(d.goal[0] - r.pos[0], d.goal[1] - r.pos[1]) : null;
  const status = d?.status || (S.mode?.replay ? "replay: no robot to drive" : "no robot connected");
  const cls = /arrived/.test(status) ? "ok" : /stop|boxed|not seen|waiting|blocked|no way/i.test(status) ? "warn" : d?.goal ? "ok" : "";
  const sig = lc.sigma || {};
  const accRows = [
    ["Robot position", r ? `(${f(r.pos[0])}, ${f(r.pos[1])}) m` : "not seen", r && ok(r.sigma_m) ? `± ${(r.sigma_m * 1000).toFixed(1)} mm from marker corner noise (0.5 px)` : ""],
    ["Robot heading", r ? deg(r.yaw) : "–", r ? `${r.views} camera view${r.views > 1 ? "s" : ""}` : ""],
    ["Reprojection error", ok(lc.rms_px) ? `${f(lc.rms_px, 2)} px` : "–", `rms over ${lc.keyframes ?? 0} keyframes`],
    ["Obstacle vs robot", ok(m.point_sigma_rel_m) ? `± ${(m.point_sigma_rel_m * 100).toFixed(1)} cm` : "–", "Monte Carlo over camera poses (shared error cancels)"],
    ["Obstacle, absolute", ok(m.point_sigma_abs_m) ? `± ${(m.point_sigma_abs_m * 100).toFixed(1)} cm` : "–", "what the map's blur shows"],
    ["ToF range", "± 3% of range", "VL53L0X, 25° field of view"],
  ];
  return `
  <div class="card"><h3>Mission <span class="sub">${S.mode?.replay ? "replay" : "live"}</span></h3>
    <div class="kpis">
      <div class="kpi"><div class="v">${ok(dist) ? dist.toFixed(2) : "–"}<small>m</small></div><div class="l">to goal</div></div>
      <div class="kpi"><div class="v">${ok(d?.length_m) ? d.length_m.toFixed(2) : "–"}<small>m</small></div><div class="l">planned path</div></div>
      <div class="kpi"><div class="v">${S.tof?.d_mm ?? "–"}<small>mm</small></div><div class="l">ToF ahead</div></div>
    </div>
    ${stuckBanner(d) || `<div class="status-line ${cls}">${esc(status)}${d?.plan ? `<br><span class="muted">${esc(d.plan)}</span>` : ""}</div>`}
    <div class="muted" style="margin-top:8px;font-size:12px">Click the floor in the map or a camera picture to send the robot there; right-click or <b>STOP</b> to stop.</div>
    ${camSwitch(lc)}
  </div>
  ${sourcesCard(S)}
  ${planCard(S)}
  <div class="card"><h3>Accuracy <span class="sub">± one standard deviation</span></h3>
    <table class="kv">${accRows.map(([k, v, s]) => `<tr><td>${esc(k)}</td><td class="v">${esc(v)}${s ? `<span class="src">${esc(s)}</span>` : ""}</td></tr>`).join("")}</table>
    <div class="sub-h">Camera placement <span class="faint">(bundle-adjustment covariance)</span></div>
    <table class="events"><tr><th>camera</th><th>± position</th><th>± angle</th><th>with robot evidence</th></tr>
      ${Object.entries(sig).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v ? v.pos_cm + " cm" : "not placed"}</td><td class="num">${v ? v.angle_deg + "°" : ""}</td><td class="num">${S.clip?.cams?.[k] ? `${S.clip.cams[k].after_cm} cm, ${S.clip.cams[k].after_deg}°` : "–"}</td></tr>`).join("")}</table>
  </div>
  <div class="card"><h3>Map</h3>
    <div class="kpis">
      <div class="kpi"><div class="v">${(S.meshes || []).length}</div><div class="l">obstacles</div></div>
      <div class="kpi"><div class="v">${(S.points || []).length}</div><div class="l">corner points</div></div>
      <div class="kpi"><div class="v">${m.tof_cells_likely ?? 0}</div><div class="l">ToF wall cells</div></div>
    </div>
  </div>
  ${techCard(S)}
  ${timingCard(S)}
  <div class="card"><h3>System</h3>
    <table class="kv">
      <tr><td>Map update every</td><td class="v">${ok(S.stats?.tick_s) ? S.stats.tick_s.toFixed(1) + " s" : "–"}<span class="src">processing ${S.stats?.proc_ms ?? "–"} ms</span></td></tr>
      ${Object.entries(S.stats?.fps || {}).map(([k, v]) => `<tr><td>${esc(k)} frames</td><td class="v">${v} fps</td></tr>`).join("")}
      <tr><td>Dashboard</td><td class="v">${st.renderFps.toFixed(0)} fps<span class="src">runs apart from HQ's loop</span></td></tr>
    </table>
  </div>`;
}
function sideDev(S) {
  const L = S.link, th = S.threads || {}, lc = S.livecal || {}, cons = lc.scene?.consensus || {};
  const hz = S.hazard;
  return `
  ${sourcesCard(S)}
  ${timingCard(S)}
  ${planCard(S)}
  ${techCard(S)}
  <div class="card"><h3>Threads and links</h3>
    <table class="kv">
      <tr><td>Scene fit (camera placement)</td><td class="v">${th.scene_fit ? '<span class="tag warn">fitting</span>' : '<span class="tag ok">idle</span>'}<span class="src">own thread; the loop keeps the old poses meanwhile</span></td></tr>
      <tr><td>HTTP server</td><td class="v">${th.http_requests ?? "–"} requests<span class="src">own threads; serves the latest snapshot only</span></td></tr>
      <tr><td>Robot link</td><td class="v">${L ? `${chips(esc(L.host), L.age_s == null ? "no reply yet" : `last reply ${ago(L.age_s)} ago`, `rtt ${L.rtt_ms ?? "–"} ms`)}<span class="src">${chips(`${L.sent} sent`, `${L.lost} unanswered`, `up ${L.uptime_s ?? "–"} s`, esc((L.flags || []).join(", ") || "idle"), L.tof_mm != null && `ToF ${L.tof_mm} mm`)}</span>` : "none"}</td></tr>
      <tr><td>Browser ↔ HQ</td><td class="v">${chips(`rtt ${st.rtt != null ? st.rtt.toFixed(0) : "–"} ms`, `${st.fails} failed polls`)}<span class="src">rendering ${st.renderFps.toFixed(0)} fps, apart from polling</span></td></tr>
      <tr><td>Frame skew</td><td class="v">${S.stats?.frame_skew_ms ?? "–"} ms<span class="src">between the two cameras' pictures</span></td></tr>
    </table>
  </div>
  <div class="card"><h3>Camera streams</h3>
    <table class="events"><tr><th>camera</th><th>frames</th><th>frame used</th><th>segments</th></tr>
      ${Object.entries(th.cams || {}).map(([k, c], i) => `<tr><td>${esc(k)}</td><td class="num">${f(c.fps, 2)} fps</td><td class="num">${ago(c.age_s)} old</td><td class="num">${S.cam2d?.[k]?.segments ?? "–"}</td></tr>`).join("")}</table>
  </div>
  <div class="card"><h3>Map changes this tick <span class="sub">by method</span></h3>
    <div class="changes">${(S.changes || []).length ? S.changes.map(c => `<div><i style="background:${c.colour}"></i>${c.sign === "+" ? "＋" : "×"} ${esc(c.label)}<span class="n">${c.n}</span></div>`).join("") : '<span class="muted">none</span>'}</div>
    ${S.change_log?.length ? `<div class="muted" style="font-size:12px;margin-top:8px">Last ${S.change_log.length} ticks</div><div style="margin-top:4px">${chips(Object.entries(S.change_log.reduce((a, e) => { for (const [k, v] of Object.entries(e.n)) a[k] = (a[k] || 0) + v; return a; }, {})).map(([k, v]) => `${esc(k)} ${v}`))}</div>` : ""}
  </div>
  <div class="card"><h3>Planner <span class="sub">${hz ? `unknown taken as ${pct(hz.prior)} occupied` : "robot not seen"}</span></h3>
    ${S.drive?.plan ? `<div class="status-line">${esc(S.drive.plan)}</div>` : ""}
    ${hz?.objects?.length ? `<table class="grid" style="margin-top:8px"><tr><th>obstacle at</th><th>height</th><th>±σ rel.</th><th>p seen</th><th>p clipped</th></tr>
      ${hz.objects.map(o => `<tr><td>${f(o.xy[0])}, ${f(o.xy[1])}</td><td>${f(o.h)} m</td><td>${(o.sigma * 100).toFixed(1)} cm</td><td>${f(o.p)}</td><td>${f(o.p_clipped)}</td></tr>`).join("")}</table>
      <div class="muted" style="font-size:12px;margin-top:6px">p clipped: chance it is real once the positions that overlap proven-empty space are ruled out (Bayes).</div>` : '<div class="muted">no obstacles</div>'}
  </div>
  <div class="card"><h3>Camera placement</h3>
    <table class="kv">
      <tr><td>Placed</td><td class="v">${esc((lc.registered || []).join(", ") || "none")}</td></tr>
      <tr><td>Keyframes</td><td class="v">${lc.keyframes ?? "–"} (${lc.moving_keyframes ?? 0} moving)</td></tr>
      <tr><td>Evidence</td><td class="v">${lc.evidence ? chips(Object.entries(lc.evidence).map(([k, v]) => `${esc(k)} ${v}`)) : "–"}</td></tr>
      <tr><td>Sheet squares seen</td><td class="v">${esc((lc.scene?.sheet || []).join(" / "))}</td></tr>
    </table>
    ${Object.keys(cons).length ? `<div class="sub-h">Consensus, latest</div><table class="events"><tr><th>cameras</th><th>pairs</th><th>sheet</th><th>edges</th><th>vanishing pts</th><th>moved</th><th>runner-up</th></tr>
      ${Object.entries(cons).map(([k, c]) => c ? `<tr><td>${esc(k)}</td><td class="num">${c.corners}</td><td class="num">${c.sheet}</td><td class="num">${c.edges}</td><td class="num">${c.vps}</td><td class="num">${c.moved_deg}°</td><td class="num">${c.rival ? esc(c.rival) : "none"}${c.ambiguous ? ' <span class="tag warn">ambiguous</span>' : ""}</td></tr>` : "").join("")}</table>` : ""}
  </div>
  <div class="card"><h3>Time-of-flight</h3>
    <table class="kv">
      <tr><td>Last reading</td><td class="v">${S.tof?.d_mm ?? "–"} mm ${S.tof?.status === 0 ? "" : '<span class="tag warn">invalid</span>'}<span class="src">${chips(`${ago(S.tof?.age_s)} old`, `${S.tof?.count ?? 0} received`)}</span></td></tr>
      <tr><td>Wall cells</td><td class="v">${chips(`${S.metrics?.tof_cells_likely ?? 0} likely`, `${S.metrics?.tof_cells_firm ?? 0} firm`)}</td></tr>
      <tr><td>Poses counted</td><td class="v">${S.tof_obs?.counted ?? 0} (${S.tof_obs?.repeats ?? 0} repeats ignored)</td></tr>
    </table>
  </div>
  <div class="card"><h3>Console <span class="sub">what HQ printed</span></h3><div id="console"></div></div>
  <div class="card"><h3>Raw data</h3>
    <div>${chips(Object.entries(S).map(([k, v]) => `${esc(k)} <span class="faint">${(JSON.stringify(v) || "").length.toLocaleString()} B</span>`))}</div>
    <div style="margin-top:8px">${chips('<a href="/scene.json" target="_blank">scene.json</a>', '<a href="/log.json" target="_blank">log.json</a>')}</div>
  </div>`;
}
let consoleHTML = "";
// Folding: any element with data-fold folds its parent. Remembered per key; these start folded.
const FOLD_DEFAULT = new Set(["mission:Accuracy", "mission:Map", "mission:Techniques", "mission:Loop timing", "mission:System",
  "dev:Techniques", "dev:Map changes this tick", "dev:Camera streams", "dev:Raw data", "plan:recent"]);
const folds = JSON.parse(localStorage.getItem("hq.fold") || "{}");
const isFolded = k => k in folds ? folds[k] : FOLD_DEFAULT.has(k) || k.startsWith("tech:") || k.startsWith("lt:");
function applyFolds(root) { root.querySelectorAll("[data-fold]").forEach(h => h.parentElement.classList.toggle("folded", isFolded(h.dataset.fold))); }
document.addEventListener("click", e => {
  const h = e.target.closest?.("[data-fold]"); if (!h || e.target.closest("button, a, input")) return;
  folds[h.dataset.fold] = !isFolded(h.dataset.fold); localStorage.setItem("hq.fold", JSON.stringify(folds));
  h.parentElement.classList.toggle("folded", folds[h.dataset.fold]);
});

// ------------------------------------------------------------------ resizable layout
// Three gutters: the side pane's width, the large view's height, the split of the two small
// views. Sizes in px, kept in localStorage; double-click a gutter to go back to the default.
(() => {
  const root = document.documentElement, main = document.querySelector("main");
  const saved = JSON.parse(localStorage.getItem("hq.layout") || "{}");
  const set = (k, v) => { if (v == null) { root.style.removeProperty(k); delete saved[k]; } else { root.style.setProperty(k, `${Math.round(v)}px`); saved[k] = Math.round(v); }
    localStorage.setItem("hq.layout", JSON.stringify(saved)); };
  for (const [k, v] of Object.entries(saved)) root.style.setProperty(k, `${v}px`);
  const drag = (id, onMove, key) => {
    const g = document.getElementById(id); if (!g) return;
    g.addEventListener("pointerdown", e => {
      e.preventDefault(); g.setPointerCapture(e.pointerId); g.classList.add("drag"); document.body.classList.add("resizing");
      const mv = ev => onMove(ev, main.getBoundingClientRect());
      const up = () => { g.classList.remove("drag"); document.body.classList.remove("resizing"); g.removeEventListener("pointermove", mv); g.removeEventListener("pointerup", up); };
      g.addEventListener("pointermove", mv); g.addEventListener("pointerup", up);
    });
    g.addEventListener("dblclick", () => set(key, null));
  };
  const pad = 10, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  drag("g-side", (e, r) => set("--side-w", clamp(r.right - pad - e.clientX - 5, 240, r.width - 340)), "--side-w");
  drag("g-rows", (e, r) => set("--top-h", clamp(e.clientY - r.top - pad - 5, 120, r.height - 2 * pad - 110)), "--top-h");
  drag("g-strip", (e) => { const s = document.getElementById("strip").getBoundingClientRect();
    set("--strip-a", clamp(e.clientX - s.left - 5, 120, s.width - 130)); }, "--strip-a");
})();
// The pane is rewritten on every update, so a click that spans a rewrite lands on an element
// that no longer exists and is lost (8 Dec 2026: the "cameras may move" switch ignored clicks).
// While a button is held down in the pane, the rewrite waits; it runs on release.
let sidePress = false;
document.addEventListener("pointerdown", e => { if (e.target.closest?.("#side")) sidePress = true; }, true);
addEventListener("pointerup", () => { if (sidePress) { sidePress = false; setTimeout(renderSide, 0); } }, true);
function renderSide() {
  if (sidePress) return;
  const S = st.S, side = $("#side");
  if (!S?.t) { side.innerHTML = `<div class="card"><h3>Waiting for HQ</h3><div class="muted">Start it with <span class="mono">python -m hq run</span>; this page fills in as soon as the first frames arrive.</div></div>`; return; }
  const top = side.scrollTop, con = $("#console"), conTop = con?.scrollTop, conAtEnd = con ? con.scrollTop + con.clientHeight >= con.scrollHeight - 4 : true;
  side.innerHTML = st.mode === "dev" ? sideDev(S) : sideMission(S);
  side.querySelectorAll(".card > h3").forEach(h => { h.dataset.fold = `${st.mode}:${h.childNodes[0]?.textContent.trim() || ""}`; });
  applyFolds(side);
  side.scrollTop = top;
  const c2 = $("#console");
  if (c2) { c2.innerHTML = consoleHTML; c2.scrollTop = conAtEnd ? c2.scrollHeight : conTop; }
  reHover();
}
let logBusy = false;
async function pollLog() {
  if (st.mode !== "dev" || logBusy) return;
  logBusy = true;
  try {
    const L = await (await fetch("/log.json", { cache: "no-store" })).json();
    consoleHTML = L.slice(-150).map(([t, s]) => `<span class="t">${new Date(t * 1000).toLocaleTimeString()}</span> ${esc(s)}`).join("\n");
    const c = $("#console");
    if (c) { const end = c.scrollTop + c.clientHeight >= c.scrollHeight - 4; c.innerHTML = consoleHTML; if (end) c.scrollTop = c.scrollHeight; }
  } catch { /* HQ away: the pill says so */ } finally { logBusy = false; }
}
setInterval(pollLog, 2000);

// ------------------------------------------------------------------ panel meta lines
function metas() {
  const S = st.S; if (!S) return;
  const sp = S.space, [lo, hi] = S.region || [[0, 0], [0, 0]];
  mapP.meta.innerHTML = S.region ? chips(`${(hi[0] - lo[0]).toFixed(1)} × ${(hi[1] - lo[1]).toFixed(1)} m`, sp && `${sp.cell * 100} cm cells`) : "waiting for the cameras to place themselves";
  mapP.msg.textContent = S.region ? "" : "No map yet: the cameras place themselves once they see the robot's marker.";
  for (const n of st.cams) {
    const P = panels[n], sg = S.livecal?.sigma?.[n], d2 = S.cam2d?.[n] || {};
    P.meta.innerHTML = chips(sg ? `placed ±${sg.pos_cm} cm ±${sg.angle_deg}°` : "not placed yet", `${f(d2.fps, 1)} fps`, `frame ${ago(d2.frame_age_s)} old`, d2.marker ? "robot seen" : "robot not seen", layerOn("cam", "hq") && "HQ's picture");
  }
}

// ------------------------------------------------------------------ networking
let inflight = false;
async function poll() {
  if (inflight) return;
  inflight = true;
  const ctrl = new AbortController(), to = setTimeout(() => ctrl.abort(), 4000), t0 = performance.now();
  try {
    const r = await fetch(`/scene.json${st.sceneT != null ? `?since=${st.sceneT}` : ""}`, { cache: "no-store", signal: ctrl.signal });
    st.rtt = performance.now() - t0; st.lastPollOk = Date.now() / 1000;
    if (r.status === 200) onScene(await r.json());
  } catch { st.fails++; } finally { clearTimeout(to); inflight = false; }
}
function onScene(S) {
  if (!S.t) { st.S = S; renderSide(); return; }
  st.S = S; st.sceneT = S.t; st.gotAt = Date.now() / 1000;
  ensureCams(S.cam_imgs);
  if (S.region && (S.static_version ?? 0) !== staticVersion) buildStatic(S);
  else if (!S.region && staticVersion !== -1) { clear(G.grid); clear(G.cams); staticVersion = -1; centred = false; }   // HQ restarted
  buildDynamic(S); applyLayersQuiet();
  for (const c of st.cams) requestImage(c);
  if (layerOn("map", "photo")) updateFloorPhoto();
  metas(); renderSide();
}
function applyLayersQuiet() { for (const [k, g] of Object.entries(G)) g.visible = layerOn("map", k); }
setInterval(poll, 250);
setInterval(pills, 500);
poll();

// ------------------------------------------------------------------ mode switch
function setMode(m) {
  st.mode = m; localStorage.setItem("hq.mode", m);
  for (const b of $("#mode").children) b.classList.toggle("on", b.dataset.mode === m);
  applyLayers(); metas(); renderSide(); if (m === "dev") pollLog();
}
for (const b of $("#mode").children) b.onclick = () => setMode(b.dataset.mode);
setMapView(st.mapView);
placePanels();
setMode(st.mode);
addEventListener("keydown", e => {
  if (e.target.closest?.("input,textarea")) return;
  if (e.key === "m") setMode(st.mode === "dev" ? "mission" : "dev");
  if (e.key === "t") setMapView(st.mapView === "top" ? "3d" : "top");
  if (e.key === "Escape") closeMenu();
});

// ---------- replay bar (hq replay): pause, play, seek. Talks to the replay clock directly
// (POST /replay), not through the loop, which skips its ticks while paused. ----------
{
  const bar = document.getElementById("replay"), seek = document.getElementById("rp-seek"),
    play = document.getElementById("rp-play"), time_ = document.getElementById("rp-time");
  let st = null, dragging = false;
  const mmss = t => { t = Math.max(0, Math.round(t)); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; };
  const show = s => {
    if (!s) return;
    st = s; bar.hidden = false;
    const dur = s.dur ?? 0, t = Math.min(s.t, dur);
    seek.max = String(dur);
    if (!dragging) seek.value = String(t);
    play.innerHTML = s.paused ? "&#x25B6;" : "&#x23F8;";
    play.title = s.paused ? "Play" : "Pause";
    time_.textContent = `${mmss(dragging ? +seek.value : t)} / ${mmss(dur)}${s.speed !== 1 ? `  ${s.speed}x` : ""}${s.paused ? "  paused" : ""}`;
  };
  const send = body => fetch("/replay", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then(r => r.ok ? r.json() : null).then(show).catch(() => {});
  const pollReplay = () => fetch("/replay.json").then(r => r.ok ? r.json() : null).then(s => { if (s) show(s); else bar.hidden = true; }).catch(() => {});
  play.onclick = () => send({ action: st?.paused ? "play" : "pause" });
  document.getElementById("rp-back").onclick = () => send({ action: "seek", t: (st?.t ?? 0) - 10 });
  document.getElementById("rp-fwd").onclick = () => send({ action: "seek", t: (st?.t ?? 0) + 10 });
  seek.addEventListener("input", () => { dragging = true; if (st) show(st); });
  seek.addEventListener("change", () => { dragging = false; send({ action: "seek", t: +seek.value }); });
  setInterval(pollReplay, 500); pollReplay();
}
