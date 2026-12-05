// VL53L1X time-of-flight -> UDP to HQ, plus a local "too close" hook.
// Drop this file next to your robot sketch, then in setup() AFTER WiFi connects:
//     tof_begin();
// Optional: define tof_on_too_close() in your sketch to stop the motors.
//
// Library: "VL53L1X" by Pololu (Arduino Library Manager).
#pragma once
#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <VL53L1X.h>

// ---------- settings: CHANGE THESE ----------
#ifndef TOF_SDA
#define TOF_SDA 15          // see README: pick two free GPIOs, never 0, 12 or 16
#endif
#ifndef TOF_SCL
#define TOF_SCL 14
#endif
#ifndef TOF_HQ_IP
#define TOF_HQ_IP "192.168.1.50"   // the laptop's IP on the same Wi-Fi
#endif
#ifndef TOF_HQ_PORT
#define TOF_HQ_PORT 5005           // must match "udp_port" in HQ config.json
#endif
#ifndef TOF_STOP_MM
#define TOF_STOP_MM 150            // call tof_on_too_close() below this range
#endif
// --------------------------------------------

// Override in your sketch (same signature) to stop the motors. Runs on the
// sensor task, so keep it short: set a flag or write the motor pins low.
// Declared weak, not defined here: a definition here would clash with the sketch's
// in the same file. It's null if the sketch doesn't define it.
void tof_on_too_close(uint16_t mm) __attribute__((weak));

static VL53L1X tof_sensor;
static WiFiUDP tof_udp;
static volatile uint16_t tof_last_mm = 0;
static volatile uint8_t tof_last_status = 255;

static void tof_task(void *) {
  uint32_t seq = 0;
  char msg[96];
  for (;;) {
    uint16_t mm = tof_sensor.read();                 // blocks until the next measurement (~20 Hz)
    uint8_t st = tof_sensor.timeoutOccurred() ? 254 : (uint8_t)tof_sensor.ranging_data.range_status;
    tof_last_mm = mm;
    tof_last_status = st;
    if (st == 0 && mm < TOF_STOP_MM && tof_on_too_close) tof_on_too_close(mm);
    int n = snprintf(msg, sizeof msg, "{\"seq\":%lu,\"t\":%lu,\"d\":%u,\"st\":%u,\"sig\":%.2f}",
                     (unsigned long)seq++, (unsigned long)millis(), mm, st,
                     tof_sensor.ranging_data.peak_signal_count_rate_MCPS);
    if (WiFi.status() == WL_CONNECTED) {
      tof_udp.beginPacket(TOF_HQ_IP, TOF_HQ_PORT);
      tof_udp.write((const uint8_t *)msg, n);
      tof_udp.endPacket();
    }
  }
}

// Returns false if the sensor isn't found (check wiring and pins).
bool tof_begin() {
  Wire.begin(TOF_SDA, TOF_SCL, 400000);
  tof_sensor.setBus(&Wire);
  tof_sensor.setTimeout(500);
  if (!tof_sensor.init()) {
    Serial.println("VL53L1X not found: check SDA/SCL pins, 3V3 and GND");
    return false;
  }
  tof_sensor.setDistanceMode(VL53L1X::Long);           // up to ~4 m indoors
  tof_sensor.setMeasurementTimingBudget(50000);        // 50 ms -> 20 Hz
  tof_sensor.setROISize(4, 4);                         // narrowest cone, ~15 deg full angle
  tof_sensor.startContinuous(50);
  tof_udp.begin(0);
  xTaskCreatePinnedToCore(tof_task, "tof", 4096, nullptr, 1, nullptr, 1);
  Serial.printf("VL53L1X running, sending to %s:%d\n", TOF_HQ_IP, TOF_HQ_PORT);
  return true;
}
