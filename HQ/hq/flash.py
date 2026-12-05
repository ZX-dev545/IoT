"""Build firmware/Robot and flash it, over Wi-Fi (default) or USB.

  python -m hq flash-robot              compile, then upload over Wi-Fi to robot.host (ArduinoOTA)
  python -m hq flash-robot --usb COM12  compile, then upload over USB (board on the MB base,
                                        ToF sensor unplugged)

Uses the arduino-cli bundled with Arduino IDE 2 and the ESP32 core's espota tool.
"""
import glob
import os
import re
import shutil
import subprocess

FQBN = "esp32:esp32:esp32cam"


def _arduino_cli():
    found = shutil.which("arduino-cli")
    if found:
        return found
    for base in (os.path.expandvars(r"%LOCALAPPDATA%\Programs\Arduino IDE"), r"C:\Program Files\Arduino IDE"):
        p = os.path.join(base, r"resources\app\lib\backend\resources\arduino-cli.exe")
        if os.path.exists(p):
            return p
    raise SystemExit("arduino-cli not found: install Arduino IDE 2, or put arduino-cli on PATH.")


def _espota():
    hits = sorted(glob.glob(os.path.expandvars(
        r"%LOCALAPPDATA%\Arduino15\packages\esp32\hardware\esp32\*\tools\espota.exe")))
    if not hits:
        raise SystemExit("espota.exe not found: install the ESP32 core in the Arduino IDE Boards Manager.")
    return hits[-1]


def _ota_password(sketch):
    path = os.path.join(sketch, "secrets.h")
    m = re.search(r'#define\s+OTA_PASS\s+"([^"]*)"', open(path).read()) if os.path.exists(path) else None
    if not m:
        raise SystemExit(f"OTA_PASS missing from {path} (copy secrets.example.h).")
    return m.group(1)


def flash_camera(cfg, usb):
    """Fixed cameras: ../CamStream/CameraWebServer, over USB only (no OTA on the cameras)."""
    sketch = os.path.normpath(os.path.join(cfg["root"], "..", "CamStream", "CameraWebServer"))
    build = os.path.join(cfg["root"], "build", "camera")
    cli = _arduino_cli()
    print("compiling", sketch)
    subprocess.run([cli, "compile", "--fqbn", FQBN, "--build-path", build, sketch], check=True)
    subprocess.run([cli, "upload", "--fqbn", FQBN, "--port", usb, "--input-dir", build, sketch], check=True)
    print("done: the camera names itself cam1/cam2.local by its MAC address")


def flash_robot(cfg, usb=None):
    sketch = os.path.join(cfg["root"], "firmware", "Robot")
    build = os.path.join(cfg["root"], "build", "robot")
    cli = _arduino_cli()
    print("compiling", sketch)
    subprocess.run([cli, "compile", "--fqbn", FQBN, "--build-path", build, sketch], check=True)
    if usb:
        subprocess.run([cli, "upload", "--fqbn", FQBN, "--port", usb, "--input-dir", build, sketch],
                       check=True)
        return
    host = cfg["robot"].get("host")
    if not host:
        raise SystemExit("Set robot.host in config.json first, or use --usb COMx.")
    print(f"uploading over Wi-Fi to {host} (motors stop; the robot reboots when done)")
    r = subprocess.run([_espota(), "-i", host, "-p", "3232", "-a", _ota_password(sketch),
                        "-f", os.path.join(build, "Robot.ino.bin"), "-r"])
    if r.returncode:
        raise SystemExit("OTA upload failed. Is the robot on and running firmware with OTA "
                         "(flashed after 21 Nov 2026)? Otherwise flash once with --usb.")
