# Seeing obstacles with two Wi-Fi cameras

Imperial College London, DESE71003 Sensing and Internet of Things coursework.

A small robot drives across a room while two ESP32-CAM cameras watch it over Wi-Fi.
A laptop program (HQ) tracks the robot's marker, works out where the cameras are,
and builds a 3D picture of the obstacles from what both cameras agree on. The robot
plans a route to a clicked goal along lines of equal hit chance between obstacles, and
its time-of-flight sensor corrects the map as it drives.

| Folder | What's in it |
|---|---|
| [HQ/](HQ/) | The laptop program (Python), robot firmware, simulations and tests, calibration data. Start with [HQ/README.md](HQ/README.md). |
| [CamStream/](CamStream/) | Firmware for the fixed cameras (based on Espressif's CameraWebServer example), streaming 800x600 MJPEG. |
| [presentation-video/](presentation-video/) | The coursework presentation video. |

Wi-Fi credentials are not in the repo: copy each `secrets.example.h` to `secrets.h` and fill it in.

## For examiners: running without hardware

Everything below runs on a laptop with Python 3.11, with no cameras or robot.

```
cd HQ
pip install -r requirements.txt
```

**Tests and simulations:**

```
python -m tests.synthetic        # obstacle and edge accuracy, two virtual cameras
python -m tests.robotcal_sim     # camera placement from robot sightings, and pose accuracy
python -m tests.tof_sim          # time-of-flight readings trimming the obstacle map
```

**The live dashboard on simulated cameras** (two terminals, both in `HQ/`):

```
python -m tests.fake_cams                          # terminal 1: fake MJPEG cameras
python -m hq --config tests/fake_config.json run   # terminal 2
```

Then open http://localhost:8000. The map, the camera views and the planner's layers are
chosen from the Layers menu on each view. Clicking the floor sets a goal.

The recordings of the real runs (camera frames and per-tick logs, several hundred MB each)
are not in the repo. The presentation video and the report show them.

## For users: running with the hardware

1. **Cameras.** Flash [CamStream/](CamStream/) to each ESP32-CAM (Board "AI Thinker
   ESP32-CAM", PSRAM on), with the Wi-Fi details in `secrets.h`. Mount the two cameras
   high up, both looking at the floor area.
2. **Robot.** Flash the robot firmware from HQ: `python -m hq flash-robot --usb COMx` the
   first time, then over Wi-Fi with `python -m hq flash-robot`. Details, wiring and the
   time-of-flight sensor are in [HQ/README.md](HQ/README.md).
3. **Run HQ** from `HQ/`:

   ```
   python -m hq run --blankets --record
   ```

   Open http://localhost:8000. Keep the robot switched off and still for the first few
   minutes, while HQ builds its 3D edge map of the room. The cameras place themselves from
   the robot's marker, with no calibration step. Then switch the robot on, click a goal on
   the floor, and right-click (or the STOP button) to stop.
4. **Afterwards.** Each run is saved in `HQ/recordings/<date_time>/`.
   - `python -m hq replay recordings/<run> --blankets` plays a run back through the current code, in the dashboard.
   - `python -m hq video recordings/<run>` makes a video of a run.

## Statement on the use of generative AI

Claude Opus 5.5 (Anthropic), used through [Claude Code](https://claude.com/claude-code),
assisted with this project: writing and debugging parts of the hub software, version
control of software, visualising data from the recorded logs, producing figures and
diagrams, and drafting outlines for the report, managing of references and citations,
appendices, and making language more concise. All design decisions, experiments,
hardware, and the final wording are the author's own; AI-generated figures are
attributed in their captions.
