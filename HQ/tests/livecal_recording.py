"""Replay a recorded `hq run --record` session through live registration (hq/livecal.py).

Uses the recorded (undistorted) frames and their frame times, so a failed live run can be
re-run offline with changed registration code. Prints every registration event and, at
the end, the keyframes, residuals and reported camera-pose uncertainty.

Run from the HQ folder:  python -m tests.livecal_recording recordings/<run>
"""
import json
import os
import sys

import cv2

from hq.__main__ import load_config
from hq.calibrate import load_cameras
from hq.geometry import Camera
from hq.livecal import LiveCal
from hq.markers import robot_detector, detect_robot


def main(run):
    cfg = load_config("config.json")
    ref = load_cameras(cfg, need_pose=False)
    cams = [Camera(c.name, c.K, c.dist, c.size) for c in ref]
    events = []
    lc = LiveCal(cfg, cams, log=lambda m: events.append(m) or print("   ", m))
    det = robot_detector(cfg)
    ticks = [json.loads(l) for l in open(os.path.join(run, "scene.jsonl"))]
    both = 0
    for tk in ticks:
        corners = []
        for c in cams:
            p = os.path.join(run, c.name, f"raw_{tk['i']:06d}.jpg")
            im = cv2.imread(p)
            corners.append(None if im is None else detect_robot(det, cfg, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)))
        both += all(x is not None for x in corners)
        lc.update(corners, tk["frame_t"], now=tk["t"])
    st = lc.status()
    restarts = sum("restarting" in e for e in events)
    rejected = sum("doesn't fit" in e for e in events)
    print(f"\n{len(ticks)} ticks, robot seen by both cameras in {both}; "
          f"{st['keyframes']} keyframes ({st['moving_keyframes']} moving) at the end; "
          f"{restarts} map restarts, {rejected} rejected placements")
    print(f"registered {st['registered']}, rms {st['rms_px']} px, fit/noise {lc.chi and round(lc.chi, 2)}; "
          f"uncertainty {st['sigma']}")
    for c in cams:
        if c.name in st["registered"]:
            print(f"  {c.name} at {c.centre.round(2)} m")


if __name__ == "__main__":
    main(sys.argv[1])
