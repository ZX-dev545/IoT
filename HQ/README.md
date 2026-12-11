# HQ: laptop-side 3D reconstruction and robot tracking

Two ESP32-CAMs (AI-Thinker, on ESP32-CAM-MB bases) stream MJPEG to the laptop. HQ calibrates them and then, in a loop:

1. tracks the robot from an ArUco marker on its top deck,
2. carves the obstacles as an exact polyhedral visual hull (silhouette cones intersected with manifold3d),
3. triangulates straight obstacle edges by intersecting back-projected planes,
4. serves a live 3D view at `http://localhost:8000`.

## Setup

```
pip install -r requirements.txt
```

In `config.json`, set each camera's `host` (its IP, as printed on the serial monitor) and `height_m`: the lens height above the floor, measured with a tape measure.

**Firmware:** `CameraWebServer.ino` streams at SVGA (800×600). Calibration only holds at the resolution it was done at, so don't change the frame size in the web UI afterwards. Copy `secrets.example.h` to `secrets.h` and fill in the Wi-Fi details. In the Arduino IDE choose Board "AI Thinker ESP32-CAM" and enable PSRAM, which gives double buffering and a smoother stream.

## Physical setup (these numbers come from simulation, see `tests/`)

- **Mount the cameras high, about 2 m, looking down.** At shallow angles, foreshortening squashes the markers until they can't be decoded. A camera 1.3 m high and 2.4 m away sees the floor at about 33°.
- **Robot marker: 90 mm, on a flat card deck** held on the kit's standoffs above the electronics. At f ≈ 616 px (SVGA, OV2640), a 45 mm marker covers about 9 px at 3 m, which is too few to decode. Set `marker_height_mm` to the deck's height above the floor.
- **Matte obstacles that contrast with the floor.** Segmentation compares each frame against an empty-floor background image. An obstacle the same brightness as the floor goes missing from the mask, and carving then deletes real volume.

## Workflow

```
python -m hq markers            # print PDFs at 100% / actual size; check sizes with a ruler
python -m hq intrinsics cam1    # wave the A4 board close to cam1 (15+ views, all over the image)
python -m hq intrinsics cam2
python -m hq extrinsics         # drive the robot to 8+ stops seen by both cameras, SPACE at each
python -m hq background         # floor clear of obstacles AND robot
python -m hq run --debug        # open http://localhost:8000
```

**Extrinsics** use the robot marker. Bundle adjustment solves both camera poses and every stop's (x, y, yaw) together. The marker height is fixed, and the camera heights act as ±1 cm constraints. Stop 1 is the world origin, and stop 2 sets the +x direction, so put them at least a metre apart. In simulation: cameras within 4–6 mm and 0.1°, robot position within about 4 mm.

Use `extrinsics --board` (the A3 floor board) only if both cameras are within about 2 m of it.

## Robot firmware and driving from HQ

`firmware/Robot/Robot.ino` (Board "AI Thinker ESP32-CAM") replaces the kit's phone-app firmware. It joins the Wi-Fi, takes wheel commands from HQ over UDP port 5006, and runs the time-of-flight sensor. Back up the kit firmware first if you may want the phone app again:

```
& "$env:LOCALAPPDATA\Arduino15\packages\esp32\tools\esptool_py\5.3.1\esptool.exe" --port COM12 --baud 921600 read-flash 0 0x400000 robot_kit_backup.bin
```

1. Copy `secrets.example.h` to `secrets.h` and fill in the Wi-Fi details.
2. In `robot_config.h`, set the four motor driver pins (`MOTOR_L_A` … `MOTOR_R_B`), plus `MOTOR_L_EN`/`MOTOR_R_EN` if the driver has separate speed pins wired to the ESP32. Until they're set the motors stay disabled, but everything else works, so the link can be tested first. Set `USE_TOF 0` if the VL53L1X isn't fitted or its library isn't installed.
3. Flash it the first time over USB, on the MB base with the ToF sensor unplugged: `python -m hq flash-robot --usb COM11` (your port). After that, update it over Wi-Fi with the board left on the robot: `python -m hq flash-robot`. Wi-Fi updates need the two-slot `partitions.csv` in the sketch folder and `OTA_PASS` in `secrets.h`.
4. The robot announces itself as `robot.local`, which is the default `robot.host` in `config.json`, so a changed IP doesn't matter. Then:

```
python -m hq drive        # w/s/a/d/q/e to move, space to stop, +/- speed, x to quit
```

If a wheel turns the wrong way, set `MOTOR_L_INVERT` or `MOTOR_R_INVERT`. If slow commands only hum, raise `MOTOR_MIN_DUTY`.

**Safety:** every drive command carries its own time limit (at most 1 s), and the robot stops when it runs out, so a dropped packet, a crashed laptop or a Wi-Fi drop all end in a stopped robot. The time-of-flight sensor stops forward motion on the robot itself when something is within 150 mm, without waiting for HQ; turning and reversing still work.

The protocol is in the comment at the top of `Robot.ino` and in `hq/robotlink.py`. Test without hardware:

```
python -m tests.fake_robot                              # terminal 1 (add --blocked to test the stop)
python -m hq --config tests/fake_config.json drive      # terminal 2
```

## Time-of-flight sensor on the robot (optional)

**Which sensor:** the robot firmware (`firmware/Robot`) detects a VL53L0X or a VL53L1X at start-up. Both share the I2C address 0x29 and the same breakout pins. Install both Pololu libraries, "VL53L0X" and "VL53L1X". The robot currently has a **VL53L0X**: about 2 m range in long-range mode, with a wider beam (about 25°) than the VL53L1X's 4×4 ROI (about 15°). Everything below that mentions the VL53L1X applies to either; the ranges and carving numbers are the VL53L1X's.

On the robot it's wired SDA → IO2, SCL → IO0, VCC → 3V3, GND → GND (IO12–IO15 are the motors). Check it from HQ: `python -m hq drive` shows the reading, and if the sensor isn't running it scans the I2C bus and reads the chip ID to say what's wrong.

The robot's VL53L1X sends each reading to HQ over UDP. HQ pairs each reading with the robot's pose and removes the empty cone in front of the sensor from the hull. Every reading is also logged to `logs/tof_*.csv`, giving a second time series for the Sensing component.

**Wiring (ESP32-CAM, AI-Thinker layout):** VIN → 3V3, GND → GND, SDA and SCL → two free GPIOs, set in `firmware/RobotToF/tof_link.h`.

| GPIO | Use for I2C? |
|---|---|
| 14, 15, 13 | **Best.** Free when the SD card isn't used. |
| 2 | Works, but unplug the sensor when flashing: the pull-up blocks download mode. |
| 12 | **No.** The pull-up at boot selects 1.8 V flash and the board won't start. |
| 4 | No, unless the flash LED is removed: the idle-high bus turns the LED fully on. |
| 1, 3 | Only if nothing is connected to the serial pins while running, and you give up `Serial`. |
| 0, 16 | **No.** Camera clock and PSRAM. |

**Firmware:** install the Pololu "VL53L1X" library, copy `secrets.example.h` to `secrets.h`, set `TOF_HQ_IP` to the laptop's IP, and flash `RobotToF.ino` to test. Then copy `tof_link.h` into the robot's main sketch and call `tof_begin()` after Wi-Fi connects. Define `tof_on_too_close()` to stop the motors when something is within 150 mm. That stop runs on the robot, so it doesn't wait for the laptop.

**Mounting:** front of the top deck, about 170 mm up, tilted up about 5°. Measure the offset from the marker centre into `tof.mount_mm` (x forward, y left, z above the floor), and set `tof.pitch_deg`. A low mount sees the floor within about 0.5 m, which limits its range. In `tests/tof_sim.py` the low mount was worse.

**What it changes (simulation):** trimming the hull with the sensor never removed real obstacle volume. It cut bloat by 4–6% along the robot's path, because it only clears what the beam passes through. It deletes a ghost only when it carves away the ghost's base.

The modelled cone (`model_half_angle_deg`, 6°) is deliberately narrower than the sensor's real field of view (about 7.5° with the 4×4 ROI), and each cone stops 30 mm short of the reading. Both choices keep it from carving into something the sensor didn't see.

## Known limits of two views

- **Hulls are larger than the objects.** Two silhouette cones meet in a diamond-like prism. A cylinder seen from 45° comes out about twice its true volume.
- **Ghost objects.** N obstacles can produce up to N² cone crossings. Crossings that don't touch the floor are discarded, and the rest show as extra obstacles. A third camera removes them.
- **Edge matching.** The epipolar constraint plus colour either side of the edge still leaves wrong pairs: 2 of 5 on the textured test floor in `tests/synthetic.py`, with the correct ones within 2–7 mm. Edges whose two back-projected planes meet at under 12° use endpoint triangulation instead.

## Tests (no hardware)

```
python -m tests.synthetic        # hull + edge accuracy, two virtual cameras
python -m tests.robotcal_sim     # robot-stop calibration and pose accuracy
python -m tests.fake_cams        # fake MJPEG cameras; then:
python -m hq --config tests/fake_config.json run
python -m tests.fake_robot_tof   # fake time-of-flight packets alongside the above
python -m tests.tof_sim          # does carving trim the hull without removing real volume?
```
