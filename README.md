# Seeing obstacles with two Wi-Fi cameras

Imperial College London, DESE71003 Sensing and Internet of Things coursework.

A small robot drives across a room while two ESP32-CAM cameras watch it over Wi-Fi.
A laptop program (HQ) tracks the robot's marker, works out where the cameras are,
and builds a 3D picture of the obstacles from what both cameras agree on.

| Folder | What's in it |
|---|---|
| [HQ/](HQ/) | The laptop program (Python), robot firmware, simulations and tests, calibration data. Start with [HQ/README.md](HQ/README.md). |
| [CamStream/](CamStream/) | Firmware for the fixed cameras (based on Espressif's CameraWebServer example), streaming 800x600 MJPEG. |

Wi-Fi credentials are not in the repo: copy each `secrets.example.h` to `secrets.h` and fill it in.
