// Robot settings. Fill in the motor pins once you've traced the wiring;
// until then they're -1 and the motors stay disabled (Wi-Fi, commands and the
// time-of-flight sensor still work, so the link to HQ can be tested first).
#pragma once

// ---------- motor driver pins ----------
// Two inputs per motor, as on L9110S / DRV8833 / L298N (IN1-IN4) / TB6612 (AIN1, AIN2...).
// The kit wires the driver to 12, 13, 14, 15. Wheel test on 4 Dec 2026: 12/13 = left,
// 14/15 = right, both forward with INVERT 0. That test only checked "forward": the first
// HQ-planned drive (7 Dec 2026) turned clockwise when told to turn anticlockwise (marker
// seen from above), so the sides are the other way round: 14/15 = left, 12/13 = right.
// If the motor wiring is ever changed: if "w" spins the robot, swap the L and R pairs; if
// a wheel runs backwards, set its INVERT; if it turns the wrong way, swap the pairs.
#define MOTOR_L_A   14   // left motor, input A  (e.g. IN1)
#define MOTOR_L_B   15   // left motor, input B  (e.g. IN2)
#define MOTOR_R_A   12   // right motor, input A (e.g. IN3)
#define MOTOR_R_B   13   // right motor, input B (e.g. IN4)

// Separate speed (enable) pins, only if the driver has them and they're wired
// to the ESP32: L298N ENA/ENB (jumpers removed) or TB6612 PWMA/PWMB. Otherwise -1,
// and speed is set by PWM on the A/B inputs instead.
#define MOTOR_L_EN  -1
#define MOTOR_R_EN  -1
#define MOTOR_STBY  -1   // TB6612 STBY pin, if wired; -1 if none

// Flip a motor's direction if "forward" drives it backwards (1 = flip).
#define MOTOR_L_INVERT 0
#define MOTOR_R_INVERT 0

// Smallest duty (0..1) that actually turns the wheels. Commands below this are
// raised to it, so slow commands don't just hum. Tune on the floor.
#define MOTOR_MIN_DUTY 0.35f
#define MOTOR_PWM_HZ   2000

// AI-Thinker ESP32-CAM pin notes (no SD card, no camera running in this sketch):
//   good: 13, 14, 15, 2 (but 2 must not be pulled high while flashing)
//   4: drives the flash LED as well, so it lights when that output is on
//   12: must be LOW at boot (selects flash voltage). A driver input with a
//       pull-up there stops the board booting
//   0: must be HIGH at boot. 1/3: serial TX/RX, so Serial is lost
//   16: PSRAM. Avoid
// The time-of-flight sensor needs two more pins (TOF_SDA / TOF_SCL below).

// ---------- time-of-flight sensor ----------
#ifndef USE_TOF
#define USE_TOF     1     // 0 to build without the VL53L1X (and its library)
#endif
// 12-15 are the motors, so the sensor uses 2 and 0. Both strapping pins only matter
// when LOW at boot; the breakout's I2C pull-ups hold them HIGH, so the robot boots
// normally. Flash this board on the MB base with the sensor unplugged. GPIO 0 is the
// camera clock, which this sketch doesn't use (the robot-camera stretch goal would
// need it back: move the sensor to 1/3 then, and give up Serial).
#define TOF_SDA     2
#define TOF_SCL     0
#define TOF_STOP_MM 150   // closer than this: stop, and refuse forward motion
#define TOF_CLEAR_MM 180  // forward motion allowed again above this

// ---------- network ----------
#define CMD_PORT    5006            // robot listens here for HQ's commands
#define TOF_HQ_IP   "192.168.1.49"  // laptop IP, used until the first command arrives;
                                    // after that readings go to whoever sent it
#define TOF_HQ_PORT 5005            // must match tof.udp_port in HQ config.json

// ---------- safety ----------
#define MAX_CMD_MS  1000   // longest a single drive command may run
#define STATUS_LED  33     // on-board red LED (active low), not broken out
