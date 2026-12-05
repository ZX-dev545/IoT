# HQ: context for Claude Code

Last updated 18 Nov 2026. Handed over from a Claude (Cowork) session. The "Status" and "Next work" sections will go stale; the rest is durable.

## Project

Imperial DESE71003 *Sensing and Internet of Things* coursework (100% of the module). Goal: a robot drives from A to B in a room and avoids obstacles. Two fixed ESP32 cameras on Wi-Fi watch the room, and this laptop program ("HQ") does the computation.

Coursework constraints (from `../SIOT_2026-27_Guide_CourseworkOutline_v1.1.pdf`):
- **Deadline: 4pm, 10 Dec 2026.** One PDF: cover page plus 6 pages of main text (IEEE/ACM two-column preferred). The cover must link to a public **GitHub** repo of code and data, and a ≤5 min video.
- **Component 1, Sensing (40%):** about **a week** of time-series data from **≥2 heterogeneous sources**, with acquisition, networking, storage/API and basic time-series analysis.
- **Component 2, IoT (60%):** a prototype using that data (fusion, actuation), analysed for performance, scalability, efficiency, security and privacy. The marking explicitly credits using software to predict and emulate outcomes, so the simulations in `tests/` are worth reporting.
- £50 budget.

## Hardware

- **Fixed cameras (confirmed 18 Nov 2026):** AI-Thinker-style ESP32-CAMs on **ESP32-CAM-MB V1541** programmer bases, with an "HDF3M-811-V1 T" camera module (sensor probably OV3660; the serial log or the web UI will confirm). The earlier GOOUU ESP32-S3-CAM N16R8 boards are not used. Powered from USB power banks through the MB board.
- **Camera firmware:** `../CamStream/CameraWebServer` (Espressif example). Streams at fixed **SVGA 800×600** (`set_framesize(s, FRAMESIZE_SVGA)` in the `.ino`), because the calibration only holds at one resolution. `board_config.h` selects `CAMERA_MODEL_AI_THINKER`. Arduino IDE: Board "AI Thinker ESP32-CAM", PSRAM enabled; the sketch's `partitions.csv` (3.75 MB app) fits the 4 MB flash.
  - Stream: `http://<ip>:81/stream` (MJPEG).
  - Sensor settings: `http://<ip>/control?var=…&val=…`.
- **Wi-Fi credentials** are in `../CamStream/CameraWebServer/secrets.h`, git-ignored by that folder's `.gitignore`, with a `secrets.example.h` template. This is the same pattern as `firmware/RobotToF`. If CamStream is moved into the repo, keep `secrets.h` ignored.
- **Robot:** 2WD acrylic kit, an AI-Thinker ESP32-CAM (confirmed 20 Nov 2026), and a motor driver. It's driven by the kit's phone app; **HQ does not control it yet**. Motor driver on **GPIO 12, 13, 14, 15** plus 5V/GND. Wheel test 4 Dec 2026: 12/13 left, 14/15 right, both forward, no INVERT. Robot drives from HQ over Wi-Fi (home network and the Pixel hotspot).
  - **The fitted ToF sensor is a VL53L0X** ("VL53L0XV2" breakout, chip ID 0xEE), not a VL53L1X: ~2 m range in long-range mode, ~25° full field of view (config `sensor_half_angle_deg` 12.5). `firmware/Robot/tof_link.h` auto-detects either model (needs both Pololu libraries); out-of-range readings (8190) are sent with st=2. Working 4 Dec 2026: ~20 readings/s reach HQ on UDP 5005. The ToF simulation numbers in `tests/tof_sim.py` assumed a VL53L1X. `firmware/RobotToF` is still VL53L1X-only. The ESP32-CAM-MB is only used for flashing, not on the robot. Kit firmware backed up to `../robot_kit_backup.bin` (full 4 MB).
  - **ToF I2C on GPIO 2 (SDA) and 0 (SCL)**, powered from 3V3. Both strapping pins are safe because the pull-ups hold them high at boot; flash with the sensor unplugged. GPIO 0 is the camera clock, so the robot-camera stretch goal would need the sensor moved to 1/3. GPIO 4 rejected (flash LED), 16 (PSRAM).
  - **Time-of-flight:** VL53L0X (see below; originally planned as a VL53L1X), mounted about 170 mm up and tilted up 5°.
  - **Marker:** 90 mm ArUco on a card deck, 150 mm above the floor.
- **Robot power:** 1500 mAh 1S LiPo (583460, probably with its own protection board) → TP4056 module (likely with DW01A/8205A protection) → switch → adjustable buck-boost **set to 5.00 V** → ESP32-CAM **5V** pin, with 470–1000 µF across it. VL53L1X powered from the ESP32's 3V3 pin. Diagram: `docs/robot_power_wiring.svg`.
- **ESP32-CAM pins for I2C:** 13/14/15 are best. 2 works if the sensor is unplugged while flashing. Never use 0 (camera clock), 12 (boot strap) or 16 (PSRAM). Use 4 only if the flash LED is removed. Use 1/3 only if `Serial` isn't needed.
- `../Housing/` holds an ESP32-CAM enclosure (CadQuery `enclosure.py` plus STEP files) made outside this session.

## Code layout

```
hq/
  __main__.py   CLI: markers | intrinsics <cam> | extrinsics [--board] | background | run [--debug]
  camstream.py  one thread per camera reading MJPEG, keeps only the latest frame + arrival time
  geometry.py   Camera (pinhole after undistort), fundamental matrix, triangulate_segment
  markers.py    ChArUco boards, robot marker detection, robot_pose (ray ∩ plane z = h)
  calibrate.py  intrinsics (A4 ChArUco), extrinsics_board (A3 floor board), background
  robotcal.py   extrinsics from robot stops: bundle adjustment (scipy least_squares)
  hull.py       exact polyhedral visual hull with manifold3d
  edges.py      LSD segments, epipolar + colour matching, Hungarian assignment
  tof.py        UDP receiver + CSV log, sensor cone geometry, FreeSpace (union of carved cones)
  app.py        live loop at 2 Hz; foreground_mask, filter_parts, robot box handling
  server.py     http server: / (viewer), /scene.json, /static/*
  static/       Three.js viewer; three.js r160 bundled in static/vendor (works offline)
  robotlink.py  UDP command link to the robot (D/S/P text protocol, acks) + `drive` keyboard teleop
firmware/Robot/     robot sketch: Wi-Fi, UDP motor commands with per-command time limit, ToF stop.
                    Pins in robot_config.h (motor pins -1 = motors disabled). Own copy of tof_link.h
                    that sends readings to whoever last sent a command. ArduinoOTA (hostname
                    robot → robot.local, password OTA_PASS in secrets.h); partitions.csv gives two
                    1.9 MB app slots (the esp32cam default "huge app" has no OTA slot). "I" command
                    = remote I2C scan + ToF retry.
  flash.py      `flash-robot [--usb COMx]`: arduino-cli compile → build/robot, then espota or USB upload
firmware/RobotToF/  tof_link.h (VL53L1X → UDP JSON, FreeRTOS task, weak tof_on_too_close hook), test sketch
tests/          synthetic.py, robotcal_sim.py, tof_sim.py, fake_cams.py, fake_robot_tof.py,
                fake_robot.py (speaks the robot protocol, integrates a diff-drive pose)
docs/           architecture and power-wiring diagrams (SVG/PNG)
config.json     cameras (host, height_m), boards, robot, tof, region, ports
```

Run everything from `HQ/` as modules (`python -m hq …`, `python -m tests.…`). `load_config` resolves `calib_dir` and `root` relative to `HQ/`. The user runs **Windows**; the commands go in PowerShell or cmd.

## Conventions

- **World frame:** z up, z = 0 on the floor, metres.
  - Robot-stop calibration: origin under the marker at stop 1, +x toward stop 2.
  - Floor-board calibration: origin at the board's first inner corner (`BOARD_TO_WORLD = diag(1, -1, -1)`).
- **Camera:** `x_cam = R·X + t`, `P = K[R|t]`, with frames undistorted first (`Camera.undistort`), so all geometry is pinhole with K only.
- **Robot marker:** OpenCV corner order TL, TR, BR, BL maps to marker-frame (−x+y, +x+y, +x−y, −x−y), with z out of the face (up). `tof.mount_mm` is relative to the marker centre, in the robot frame (x forward, y left, z above the floor).
- **Calibration files:** `calib/<cam>.json` (K, dist, size, R, t) and `calib/<cam>_background.png`. Logs go to `logs/tof_*.csv`. Both are git-ignored.
- **Standalone SVG diagrams must use literal colour attributes**, not CSS variables. Windows viewers and Office render CSS variables as solid black.

## Key decisions and why (all numbers from simulation in `tests/`)

1. **Outside-in tracking, not SLAM.** Radio ranging was rejected. Wi-Fi's 20–40 MHz bandwidth resolves paths only to about c/2B = 3.75–7.5 m, and the ESP32-S3 has no coherent phase access.
2. **Robot position = ray through the marker centre ∩ the plane z = marker height.** Single-view PnP depth was 5–28 cm off; this is about 3 mm. Views are weighted by marker size in pixels.
3. **Camera poses come from robot stops, not a floor board.** The A3 board stops decoding beyond about 2 m. Bundle adjustment unknowns: both camera poses, each stop's (x, y, yaw), and one corner-shrink bias δ. Tape-measured camera heights are priors (σ = 1 cm) that fix scale. Blur pulls corners about 0.5 px inward on 12–20 px markers, inflating scale by about 5% without the priors. Result: cameras 4–6 mm, 0.1°; robot about 4 mm.
4. **Visual hull is exact.** Silhouette polygon → cone, made by extruding with linearly growing scale, intersected in manifold3d.
   - Robot pixels are marked foreground ("don't carve"), then the robot's box is subtracted. Marking them background carved away real obstacles.
   - Hull parts that don't touch the floor are dropped as ghosts.
   - Masks are closed hard, filled and grown 3 px, because a pixel missed in any view deletes real volume.
5. **Edges:** plane ∩ plane triangulation, with endpoint triangulation when the planes meet at under 12°. Matching uses exact epipolar-band overlap × best single-side colour, with one-to-one Hungarian assignment and ambiguity rejection.
6. **Time-of-flight carving:** the modelled cone is 6° half-angle, against about 7.5° real with the 4×4 ROI, and stops 30 mm short of the reading. This never removed real volume in simulation, but only cut bloat 4–6%. Its bigger value is the robot's local stop and a second logged time series.
7. **Mount the cameras about 2 m high.** At shallow angles, foreshortening squashes markers below the decodable size.

## Status

- Everything has been tested **only in simulation and against fake MJPEG cameras**. Nothing has run on real cameras, on Windows, or on the robot yet.
- `calib/` doesn't exist yet. No real calibration has been done.
- Results to quote (simulation):
  - two-view hull is about 1.9× true volume
  - edges 2–7 mm when matched correctly; 2 of 5 wrong pairs on a textured floor
  - pipeline 140–300 ms per frame

## Next work (in priority order)

1. **Live bring-up** with the user, following the 9-step checklist in `README.md`. Expect Windows-specific problems: firewall prompts for UDP 5005 and port 8000, `cv2.imshow` windows, CH340 drivers.
2. **Robot control from HQ — the core project goal is still missing.** Needed:
   - ~~a command channel to the robot firmware~~ done 20 Nov: `firmware/Robot` + `hq/robotlink.py`, tested against `tests/fake_robot.py` only. Motor GPIOs still unknown (user will trace them); camera IPs: cam1 .113, cam2 .102;
   - an occupancy grid from hull footprints, inflated by the robot's radius;
   - a planner (A* on the grid);
   - a closed-loop follower using the tracked pose.
   The fixed cameras' frame rate and the 2 Hz loop limit speed: plan for stop-and-go or slow driving.
3. **Component 1 data.** Only the time-of-flight CSV is logged so far. Also log robot pose and obstacle summaries with timestamps, and plan the week-long collection run.
4. **`python -m hq check`** (offered, not built): ping cameras, report resolution and fps, check calib files match the stream size, listen for time-of-flight packets.
5. **Close-up calibration stops** (offered, not built): let `robotcal.collect_and_solve` accept stops seen by one camera only, near that camera, so a large marker fixes scale.
6. **Stretch goal:** the robot's own camera as a third, moving view with pose known from the fixed cameras. It would remove ghosts and bloat, but needs the camera's offset on the robot calibrated, a floor-model segmentation, and stop-and-capture timing.

## Tests

```
python -m tests.synthetic                       # hull + edges
python -m tests.robotcal_sim                    # calibration + pose accuracy
python -m tests.tof_sim config.json ghost-prone # ToF carving (layouts: "two boxes", "ghost-prone")
python -m tests.fake_cams                       # terminal 1: fake cameras on :8181/:8182
python -m hq --config tests/fake_config.json run   # terminal 2: viewer at http://localhost:8010
python -m tests.fake_robot_tof                  # terminal 3: fake ToF packets (ignores the scene)
```

The project's design notes are also in the claude.ai Project "IoT" (`claude/hq-design-decisions.md`).
