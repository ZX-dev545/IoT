"""HQ command line.

  python -m hq markers                 write printable board + robot marker PDFs
  python -m hq intrinsics cam1         calibrate one camera's lens (repeat per camera)
  python -m hq extrinsics              drive the robot to ~10 stops seen by all cameras
  python -m hq extrinsics --board      alternative: A3 board on the floor (cameras < 2 m away)
  python -m hq background              floor clear of obstacles and robot
  python -m hq run [--debug]           live loop + 3D viewer at http://localhost:8000
  python -m hq drive                   drive the robot from the keyboard (needs robot.host)
  python -m hq flash-robot [--usb COM] build firmware/Robot, flash over Wi-Fi (or USB)
  python -m hq flash-cam --usb COM     build ../CamStream/CameraWebServer, flash a camera over USB
  python -m hq serial COM12            reset a board on the MB base and show its serial output
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path):
    cfg = json.load(open(path))
    cfg["calib_dir"] = os.path.join(HERE, cfg.get("calib_dir", "calib"))
    cfg["root"] = HERE
    return cfg


def main():
    ap = argparse.ArgumentParser(prog="python -m hq", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("markers")
    p = sub.add_parser("intrinsics"); p.add_argument("camera")
    p = sub.add_parser("extrinsics"); p.add_argument("--board", action="store_true")
    p.add_argument("--marker-height", type=float, metavar="MM",
                   help="marker height above the floor for this run (0: sheet lying on the floor)")
    p.add_argument("--resolve", action="store_true", help="re-solve the stops saved last time")
    sub.add_parser("view")
    sub.add_parser("background")
    p = sub.add_parser("run"); p.add_argument("--debug", action="store_true")
    p.add_argument("--windows", action="store_true",
                   help="also open HQ's OpenCV windows (camera pictures, map, 3D); they are drawn by the "
                        "processing loop and slow it down. The dashboard in the browser is the main view")
    p.add_argument("--no-windows", action="store_true", help=argparse.SUPPRESS)   # the default now
    p.add_argument("--fixed", action="store_true", help="use the saved extrinsics instead of live registration")
    p.add_argument("--record", action="store_true", help="save frames and scene data to recordings/")
    p.add_argument("--cameras-may-move", action="store_true",
                   help="expect cameras to be moved during the run (default: taken as still; switchable in the dashboard)")
    p.add_argument("--no-robot", action="store_true",
                   help="robot powered off: the cameras still see its (printed) marker, but nothing drives")
    p.add_argument("--blankets", action="store_true",
                   help="also plan around blankets fired from the robot on a background 3D edge map (blankets.py)")
    p.add_argument("--hull", action="store_true",
                   help="older silhouette visual hull instead of the dynamic obstacle map (needs `hq background`)")
    p = sub.add_parser("replay", help="a recorded run through the current code, in the viewer")
    p.add_argument("dir", nargs="?", help="a recordings/ folder (default: latest)")
    p.add_argument("--speed", type=float, default=1.0, help="times faster than the run (default 1)")
    p.add_argument("--start", type=float, default=0.0, metavar="MIN", help="start this many minutes in")
    p.add_argument("--blankets", action="store_true",
                   help="also plan around blankets fired from the robot on a background 3D edge map (blankets.py)")
    p.add_argument("--poses", metavar="JSON", help="camera poses (R, t, sigma per camera) instead of live registration")
    p.add_argument("--windows", action="store_true", help="also open HQ's OpenCV windows (slower)")
    p.add_argument("--cameras-may-move", action="store_true",
                   help="treat the cameras as possibly moving (default: still)")
    p = sub.add_parser("video"); p.add_argument("dir", nargs="?", help="a recordings/ folder (default: latest)")
    p.add_argument("--fps", type=float); p.add_argument("--raw", action="store_true", help="plain frames, no mask overlay")
    sub.add_parser("drive")
    p = sub.add_parser("flash-robot"); p.add_argument("--usb", metavar="COMx")
    p = sub.add_parser("flash-cam"); p.add_argument("--usb", metavar="COMx", required=True)
    p = sub.add_parser("serial"); p.add_argument("port")
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--no-reset", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.cmd == "markers":
        from .markers import write_printables
        for path in write_printables(cfg, os.path.join(HERE, "printables")):
            print("wrote", path)
        print("Print at 100% / actual size, then measure a board square and the robot marker "
              "with a ruler and correct config.json if they differ.")
    elif a.cmd == "intrinsics":
        from .calibrate import intrinsics
        intrinsics(cfg, a.camera)
    elif a.cmd == "extrinsics":
        if a.board:
            from .calibrate import extrinsics_board
            extrinsics_board(cfg)
        else:
            from .robotcal import collect_and_solve
            collect_and_solve(cfg, marker_height_mm=a.marker_height, resolve=a.resolve)
    elif a.cmd == "view":
        from .view import view
        view(cfg)
    elif a.cmd == "background":
        from .calibrate import background
        background(cfg)
    elif a.cmd == "run":
        from .app import run
        if a.no_robot:
            cfg["robot"]["host"] = None
        run(cfg, debug=a.debug, fixed=a.fixed, record=a.record, hull=a.hull, windows=a.windows and not a.no_windows,
            cameras_may_move=a.cameras_may_move, blankets=a.blankets)
    elif a.cmd == "replay":
        from .app import run
        from .replay import latest_recording
        run(cfg, replay=a.dir or latest_recording(cfg["root"]), speed=a.speed, start_s=60 * a.start,
            poses=a.poses, windows=a.windows, cameras_may_move=a.cameras_may_move, blankets=a.blankets)
    elif a.cmd == "video":
        from .record import make_video, latest_recording
        make_video(a.dir or latest_recording(cfg["root"]), fps=a.fps, kind="raw" if a.raw else "dbg")
    elif a.cmd == "drive":
        from .robotlink import teleop
        teleop(cfg)
    elif a.cmd == "flash-robot":
        from .flash import flash_robot
        flash_robot(cfg, usb=a.usb)
    elif a.cmd == "serial":
        from .serialmon import monitor
        monitor(a.port, a.seconds, reset=not a.no_reset)
    elif a.cmd == "flash-cam":
        from .flash import flash_camera
        flash_camera(cfg, usb=a.usb)


if __name__ == "__main__":
    main()
