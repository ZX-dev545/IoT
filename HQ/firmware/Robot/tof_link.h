// Time-of-flight -> UDP to HQ, plus a local "too close" hook.
// Robot copy of firmware/RobotToF/tof_link.h, with two differences:
//  - the HQ address can change at run time (tof_set_hq), so readings follow whichever
//    laptop is sending commands instead of a hard-coded IP;
//  - it detects the sensor model at start-up and drives either a VL53L1X or a VL53L0X.
//    They share the address 0x29 and the same breakout pins; the fitted one (4 Dec 2026)
//    is a VL53L0X.
//
// Libraries (Arduino Library Manager): "VL53L1X" and "VL53L0X", both by Pololu.
#pragma once
#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <VL53L1X.h>
#include <VL53L0X.h>

#ifndef TOF_SDA
#define TOF_SDA 15
#endif
#ifndef TOF_SCL
#define TOF_SCL 14
#endif
#ifndef TOF_HQ_IP
#define TOF_HQ_IP "192.168.1.49"
#endif
#ifndef TOF_HQ_PORT
#define TOF_HQ_PORT 5005
#endif
#ifndef TOF_STOP_MM
#define TOF_STOP_MM 150
#endif

// Define this in the sketch to stop the motors (optional). Runs on the sensor task:
// keep it short. Declared weak, not defined here, so the sketch's definition in the
// same file doesn't clash; it's null if the sketch doesn't define it.
void tof_on_too_close(uint16_t mm) __attribute__((weak));

enum TofModel : uint8_t { TOF_NONE = 0, TOF_L1X = 1, TOF_L0X = 2 };

static VL53L1X tof_l1;
static VL53L0X tof_l0;
static TofModel tof_model = TOF_NONE;
static WiFiUDP tof_udp;
static volatile uint16_t tof_last_mm = 0;
static volatile uint8_t tof_last_status = 255;   // 0 valid, 2 out of range, 254 timeout, 255 none yet
static volatile uint32_t tof_last_ms = 0;
static volatile uint32_t tof_hq_raw = 0;         // IPv4 as uint32, so it's safe across tasks

inline void tof_set_hq(IPAddress ip) { tof_hq_raw = (uint32_t)ip; }

// VL53L0X: register 0xC0 (8-bit index) reads 0xEE. VL53L1X answers differently.
static TofModel tof_detect() {
  Wire.beginTransmission(0x29);
  if (Wire.endTransmission() != 0) return TOF_NONE;
  Wire.beginTransmission(0x29);
  Wire.write(0xC0);
  if (Wire.endTransmission(false) == 0 && Wire.requestFrom(0x29, 1) == 1 && Wire.read() == 0xEE)
    return TOF_L0X;
  return TOF_L1X;
}

static void tof_task(void *) {
  uint32_t seq = 0;
  char msg[112];
  for (;;) {
    uint16_t mm;
    uint8_t st;
    float sig = 0;
    if (tof_model == TOF_L1X) {
      mm = tof_l1.read();                          // blocks until the next measurement (~20 Hz)
      st = tof_l1.timeoutOccurred() ? 254 : (uint8_t)tof_l1.ranging_data.range_status;
      sig = tof_l1.ranging_data.peak_signal_count_rate_MCPS;
    } else {
      mm = tof_l0.readRangeContinuousMillimeters(); // blocks (~20 Hz with a 50 ms budget)
      if (tof_l0.timeoutOccurred()) st = 254;
      else if (mm >= 8190) st = 2;                  // the library's "nothing in range"
      else st = 0;
    }
    tof_last_mm = mm;
    tof_last_status = st;
    tof_last_ms = millis();
    if (st == 0 && mm < TOF_STOP_MM && tof_on_too_close) tof_on_too_close(mm);
    int n = snprintf(msg, sizeof msg,
                     "{\"seq\":%lu,\"t\":%lu,\"d\":%u,\"st\":%u,\"sig\":%.2f,\"model\":\"%s\"}",
                     (unsigned long)seq++, (unsigned long)millis(), mm, st, sig,
                     tof_model == TOF_L1X ? "VL53L1X" : "VL53L0X");
    if (WiFi.status() == WL_CONNECTED) {
      tof_udp.beginPacket(IPAddress(tof_hq_raw), TOF_HQ_PORT);
      tof_udp.write((const uint8_t *)msg, n);
      tof_udp.endPacket();
    }
  }
}

// Returns false if no sensor is found or it won't start (check wiring and pins).
bool tof_begin() {
  IPAddress ip;
  ip.fromString(TOF_HQ_IP);
  tof_set_hq(ip);
  Wire.begin(TOF_SDA, TOF_SCL, 100000);   // 100 kHz: tolerant of long jumper wires
  TofModel m = tof_detect();
  bool ok = false;
  if (m == TOF_L0X) {
    tof_l0.setBus(&Wire);
    tof_l0.setTimeout(500);
    if (tof_l0.init()) {
      // Long-range profile from the Pololu examples: ~2 m indoors instead of ~1.2 m.
      tof_l0.setSignalRateLimit(0.1);
      tof_l0.setVcselPulsePeriod(VL53L0X::VcselPeriodPreRange, 18);
      tof_l0.setVcselPulsePeriod(VL53L0X::VcselPeriodFinalRange, 14);
      tof_l0.setMeasurementTimingBudget(50000);   // 50 ms -> 20 Hz
      tof_l0.startContinuous();
      ok = true;
    }
  } else if (m == TOF_L1X) {
    tof_l1.setBus(&Wire);
    tof_l1.setTimeout(500);
    if (tof_l1.init()) {
      tof_l1.setDistanceMode(VL53L1X::Long);       // up to ~4 m indoors
      tof_l1.setMeasurementTimingBudget(50000);    // 50 ms -> 20 Hz
      tof_l1.setROISize(4, 4);                     // narrowest cone, ~15 deg full angle
      tof_l1.startContinuous(50);
      ok = true;
    }
  }
  if (!ok) {
    Serial.println(m == TOF_NONE ? "ToF: nothing at 0x29 (check SDA/SCL pins, 3V3 and GND)"
                                 : "ToF: sensor at 0x29 didn't start");
    return false;
  }
  tof_model = m;
  tof_udp.begin(0);
  xTaskCreatePinnedToCore(tof_task, "tof", 4096, nullptr, 1, nullptr, 1);
  Serial.printf("%s running, sending to %s:%d\n", m == TOF_L1X ? "VL53L1X" : "VL53L0X",
                TOF_HQ_IP, TOF_HQ_PORT);
  return true;
}
