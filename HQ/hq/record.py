"""Recording a run (`hq run --record`) and turning it into video (`hq video`).

recordings/<YYYYmmdd_HHMMSS>/
  <cam>/raw_000123.jpg       undistorted camera frame
  <cam>/dbg_000123.jpg       the same with the foreground mask (red) and edges (green)
  scene.jsonl                one line per tick: time, robot pose, obstacles, edges, ToF,
                             camera poses (they change with live registration), timings
  cameras.json               intrinsics of each camera

`python -m hq video recordings/<dir>` writes, per camera, an MP4 of the debug frames with
the robot's path so far drawn in, plus side_by_side.mp4 of all cameras.
"""
import glob
import json
import os
import queue
import threading
import time

import cv2
import numpy as np


class Recorder:
    """Writes frames on a background thread so the 2 Hz loop isn't slowed by disk."""

    def __init__(self, root, cams, quality=85):
        self.dir = os.path.join(root, "recordings", time.strftime("%Y%m%d_%H%M%S"))
        for c in cams:
            os.makedirs(os.path.join(self.dir, c.name), exist_ok=True)
        json.dump([dict(name=c.name, K=c.K.tolist(), size=list(c.size)) for c in cams],
                  open(os.path.join(self.dir, "cameras.json"), "w"), indent=1)
        self.scene = open(os.path.join(self.dir, "scene.jsonl"), "a", buffering=1)
        self.q = queue.Queue(maxsize=40)
        self.quality = quality
        self.n = 0
        self.dropped = 0
        threading.Thread(target=self._writer, daemon=True, name="recorder").start()

    def add(self, cams, raws, dbgs, scene):
        i = self.n
        self.n += 1
        self.scene.write(json.dumps(dict(i=i, **scene)) + "\n")
        try:
            self.q.put_nowait((i, [c.name for c in cams], raws, dbgs))
        except queue.Full:                       # disk too slow: keep the data, skip the images
            self.dropped += 1

    def _writer(self):
        p = [cv2.IMWRITE_JPEG_QUALITY, self.quality]
        while True:
            i, names, raws, dbgs = self.q.get()
            for n, r, d in zip(names, raws, dbgs):
                cv2.imwrite(os.path.join(self.dir, n, f"raw_{i:06d}.jpg"), r, p)
                cv2.imwrite(os.path.join(self.dir, n, f"dbg_{i:06d}.jpg"), d, p)

    def close(self):
        t = time.time()
        while not self.q.empty() and time.time() - t < 10:
            time.sleep(0.1)
        time.sleep(0.3)
        self.scene.close()
        print(f"recorded {self.n} ticks to {self.dir}" + (f" ({self.dropped} without images)" if self.dropped else ""))


def debug_overlay(img, mask, segs):
    vis = img.copy()
    vis[mask > 0] = (0.5 * vis[mask > 0] + [0, 0, 127]).astype(np.uint8)
    for a, b in segs:
        cv2.line(vis, tuple(np.int32(a)), tuple(np.int32(b)), (0, 255, 0), 2)
    return vis


def _project(cam, X):
    R, t, K = np.array(cam["R"]), np.array(cam["t"]), np.array(cam["K"])
    Xc = (R @ np.atleast_2d(X).T).T + t
    uv = (K @ Xc.T).T
    return uv[:, :2] / uv[:, 2:3], Xc[:, 2]


def make_video(rec_dir, fps=None, kind="dbg"):
    """MP4 per camera from the recorded frames, the robot's path drawn in, and a side-by-side."""
    lines = [json.loads(l) for l in open(os.path.join(rec_dir, "scene.jsonl")) if l.strip()]
    if not lines:
        raise SystemExit(f"{rec_dir}/scene.jsonl is empty")
    names = [c["name"] for c in json.load(open(os.path.join(rec_dir, "cameras.json")))]
    if fps is None:                              # real time: ticks per second actually recorded
        span = lines[-1]["t"] - lines[0]["t"]
        fps = max(1.0, (len(lines) - 1) / span) if span > 0 else 2.0
    writers, path = {}, []
    out = []
    for rec in lines:
        if rec.get("robot"):
            path.append(rec["robot"]["pos"])
        tiles = []
        for n in names:
            f = os.path.join(rec_dir, n, f"{kind}_{rec['i']:06d}.jpg")
            img = cv2.imread(f) if os.path.exists(f) else None
            if img is None:
                continue
            cam = next((c for c in rec.get("cameras", []) if c["name"] == n), None)
            if cam is not None and len(path) >= 2:
                uv, z = _project(cam, np.array(path))
                pts = uv[z > 0].astype(np.int32)
                cv2.polylines(img, [pts], False, (255, 200, 0), 2)
            label = f"{n}  t={rec['t'] - lines[0]['t']:6.1f} s"
            if rec.get("robot"):
                x, y = rec["robot"]["pos"][:2]
                label += f"  robot ({x:+.2f}, {y:+.2f}) m"
            label += f"  obstacles {len(rec.get('meshes', []))}"
            cv2.putText(img, label, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(img, label, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            if n not in writers:
                p = os.path.join(rec_dir, f"{n}.mp4")
                writers[n] = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (img.shape[1], img.shape[0]))
                out.append(p)
            writers[n].write(img)
            tiles.append(img)
        if len(tiles) >= 2:
            h = min(t.shape[0] for t in tiles)
            row = np.hstack([cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles])
            if "side" not in writers:
                p = os.path.join(rec_dir, "side_by_side.mp4")
                writers["side"] = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                  (row.shape[1], row.shape[0]))
                out.append(p)
            writers["side"].write(row)
    for w in writers.values():
        w.release()
    for p in out:
        print("wrote", p)
    print(f"{len(lines)} ticks at {fps:.1f} fps ({len(lines) / fps:.0f} s)")
    return out


def latest_recording(root):
    dirs = sorted(glob.glob(os.path.join(root, "recordings", "*")))
    if not dirs:
        raise SystemExit("No recordings yet: run `python -m hq run --record`.")
    return dirs[-1]
