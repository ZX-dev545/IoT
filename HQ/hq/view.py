"""Live view of every camera side by side, for aiming them.

Shows each feed (undistorted when the camera is calibrated), a centre cross, the
robot marker outlined in green when it's detected, and how big it is in pixels:
under ~15 px it won't decode reliably, so aim/move the camera closer.
Q or ESC quits.
"""
import json
import os
import time

import cv2
import numpy as np

from .camstream import open_streams
from .geometry import Camera
from .markers import robot_detector, detect_robot


def view(cfg):
    streams = open_streams(cfg)
    cams = {}
    for c in cfg["cameras"]:
        p = os.path.join(cfg["calib_dir"], f"{c['name']}.json")
        if os.path.exists(p):
            cams[c["name"]] = Camera.from_dict(json.load(open(p)))
    det = robot_detector(cfg)
    print("Live view. Q or ESC to quit.")
    while True:
        tiles = []
        for s in streams:
            f, t = s.latest()
            if f is None:
                f = np.zeros((600, 800, 3), np.uint8)
                cv2.putText(f, f"{s.name}: waiting for {s.host}", (20, 300),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                tiles.append(f)
                continue
            cam = cams.get(s.name)
            img = cam.undistort(f) if cam is not None and (f.shape[1], f.shape[0]) == cam.size else f.copy()
            h, w = img.shape[:2]
            cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 40, 1)
            cr = detect_robot(det, cfg, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            label = f"{s.name}  {s.fps:.1f} fps"
            if cr is not None:
                cv2.polylines(img, [cr.astype(np.int32)], True, (0, 255, 0), 2)
                side = np.mean(np.linalg.norm(cr - np.roll(cr, 1, axis=0), axis=1))
                label += f"  marker {side:.0f} px" + ("  (small)" if side < 15 else "")
            else:
                label += "  no marker"
            if time.time() - t > 2.0:
                label += "  NO SIGNAL"
            cv2.putText(img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
            cv2.putText(img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            tiles.append(img)
        hmin = min(t.shape[0] for t in tiles)
        row = np.hstack([cv2.resize(t, (int(t.shape[1] * hmin / t.shape[0]), hmin)) for t in tiles])
        cv2.imshow("cameras", row)
        k = cv2.waitKey(50) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty("cameras", cv2.WND_PROP_VISIBLE) < 1:
            break
    for s in streams:
        s.stop()
    cv2.destroyAllWindows()
