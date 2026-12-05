"""Synthetic check of robot-stop bundle adjustment and robot pose fusion.
Run from the HQ folder:  python -m tests.robotcal_sim"""
import numpy as np, cv2, json
from hq.geometry import Camera
from hq.markers import aruco, robot_detector, detect_robot, robot_pose
from hq.robotcal import solve, stop_corners_world
from tests.synthetic import look_at, K, W, H

cfg = json.load(open("config.json"))
r = cfg["robot"]; s = r["marker_mm"] / 1000; h = r["marker_height_mm"] / 1000
mk = aruco.generateImageMarker(aruco.getPredefinedDictionary(getattr(aruco, r["dictionary"])), r["marker_id"], 600)
mk = cv2.copyMakeBorder(mk, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
full = s * 800 / 600

def render(cam, xyyaw, rng):
    c4 = stop_corners_world(xyyaw, full, h)          # include quiet zone
    uv, _ = cam.project(c4)
    SS = 4                                            # supersample, then area-average down
    src = np.array([[-.5, -.5], [799.5, -.5], [799.5, 799.5], [-.5, 799.5]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, ((uv + 0.5) * SS - 0.5).astype(np.float32))
    f = cv2.warpPerspective(mk, Hm, (W * SS, H * SS), flags=cv2.INTER_LINEAR, borderValue=150)
    f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA).astype(float)
    return np.clip(cv2.GaussianBlur(f, (0, 0), 0.7) + rng.normal(0, 4, f.shape), 0, 255).astype(np.uint8)

rng = np.random.default_rng(1)
# world frame = stop 0. Place true cameras relative to that.
true = []
for eye in ((-1.2, -1.4, 2.0), (2.6, -1.0, 1.9)):
    R, t = look_at(eye, (0.7, 0.6, 0)); true.append(Camera("c", K, np.zeros(5), (W, H), R, t))
stops_true = [np.zeros(3)] + [np.array([rng.uniform(0.0, 1.4), rng.uniform(0.0, 1.3), rng.uniform(-np.pi, np.pi)]) for _ in range(24)]
det = robot_detector(cfg)
obs = []
for st in stops_true:
    obs.append([detect_robot(det, cfg, render(c, st, rng)) for c in true])
assert all(x is not None for x in obs[0]), "stop 0 defines the frame; it must be seen by all cameras"
ok = [o for o in obs if all(x is not None for x in o)]
print(f"stops seen by both cameras: {len(ok)}/{len(obs)}")
cams = [Camera("c", K, np.zeros(5), (W, H)) for _ in true]
import sys
use_h = "--no-heights" not in sys.argv
heights = [tc.centre[2] + rng.normal(0, 0.01) for tc in true] if use_h else None
print("camera height priors:", "on (true + 1 cm noise)" if use_h else "off")
out = solve(cams, ok, s, h, heights)
print(f"BA reprojection RMS {out['rms_before']:.2f} -> {out['rms_after']:.2f} px, corner bias {out['corner_bias_px']:.2f} px")
# Express ground truth in the solver's convention: origin at stop 1, +x toward stop 2.
okidx = [i for i, o in enumerate(obs) if all(x is not None for x in o)]
a = np.arctan2(stops_true[okidx[1]][1], stops_true[okidx[1]][0])
Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
def to_frame(st): return np.r_[Rz[:2, :2].T @ st[:2], st[2] - a]
stops_true = [to_frame(st) for st in stops_true]
true_render = true
true = [Camera("c", K, np.zeros(5), (W, H), tc.R @ Rz, tc.t) for tc in true]
for c, tc in zip(cams, true):
    rot = np.degrees(np.arccos(np.clip((np.trace(c.R @ tc.R.T) - 1) / 2, -1, 1)))
    print(f"camera centre error {np.linalg.norm(c.centre - tc.centre)*1000:.0f} mm, rotation error {rot:.2f} deg")

# robot pose accuracy with calibrated cameras at fresh positions
errs, yerrs, single = [], [], []
for _ in range(20):
    st = to_frame(np.array([rng.uniform(0, 1.4), rng.uniform(0, 1.3), rng.uniform(-np.pi, np.pi)]))
    cr = [detect_robot(det, cfg, render(c, st, rng)) for c in true]   # true is now in solver frame
    rp = robot_pose(cfg, cams, cr)
    if rp is None: continue
    errs.append(np.linalg.norm(rp[0][:2] - st[:2])); yerrs.append(abs((rp[1] - st[2] + np.pi) % (2*np.pi) - np.pi))
    if cr[0] is not None:
        single.append(np.linalg.norm(robot_pose(cfg, cams[:1], cr[:1])[0][:2] - st[:2]))
print(f"robot position error: median {np.median(errs)*1000:.1f} mm, max {np.max(errs)*1000:.1f} mm; "
      f"yaw median {np.degrees(np.median(yerrs)):.2f} deg; single-view median {np.median(single)*1000:.1f} mm")
est=out['stops']; tru=np.array([stops_true[i] for i in okidx])
print('stop err mm', np.round(np.linalg.norm(est[:,:2]-tru[:,:2],axis=1)*1000))
print('scale est/true (stop spread):', np.linalg.norm(est[:,:2]-est[:,:2].mean(0),axis=1).sum()/np.linalg.norm(tru[:,:2]-tru[:,:2].mean(0),axis=1).sum())
for c,tc in zip(cams,true): print('centre est',np.round(c.centre,3),'true',np.round(tc.centre,3))
# The world frame is anchored to stop 1's marker; a ~1 deg error in that one
# marker's yaw rotates the whole map. Remove that gauge (2D rigid fit) to see
# the map's internal consistency, which is what navigation depends on.
A, B = est[:, :2], tru[:, :2]
ca, cb = A.mean(0), B.mean(0)
U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
Rg = (U @ Vt).T
aligned = (A - ca) @ Rg.T + cb
print(f"gauge-aligned stop error: median {np.median(np.linalg.norm(aligned - B, axis=1))*1000:.1f} mm, "
      f"frame yaw offset {np.degrees(np.arctan2(Rg[1,0], Rg[0,0])):.2f} deg")
