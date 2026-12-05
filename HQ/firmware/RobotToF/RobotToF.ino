// Stand-alone test: Wi-Fi + VL53L1X, streaming readings to HQ.
// Once it works, copy tof_link.h into your robot's car sketch and call tof_begin()
// after Wi-Fi connects; define tof_on_too_close() there to stop the motors.

#include "secrets.h"        // create this file (not committed): #define WIFI_SSID "...", WIFI_PASS "..."
#define TOF_SDA 15
#define TOF_SCL 14
#define TOF_HQ_IP "192.168.1.50"
#include "tof_link.h"

void tof_on_too_close(uint16_t mm) {
  // Example: stop motors here. Replace with your kit's motor-off code.
  // digitalWrite(MOTOR_IN1, LOW); ...
}

void setup() {
  Serial.begin(115200);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  WiFi.setSleep(false);
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  Serial.printf("\nWi-Fi connected, robot IP %s\n", WiFi.localIP().toString().c_str());
  if (!tof_begin()) {
    // I2C scan to help find a wiring problem
    for (uint8_t a = 1; a < 127; a++) {
      Wire.beginTransmission(a);
      if (Wire.endTransmission() == 0) Serial.printf("I2C device at 0x%02X\n", a);
    }
  }
}

void loop() {
  static uint32_t last = 0;
  if (millis() - last > 1000) {
    last = millis();
    Serial.printf("range %u mm, status %u\n", tof_last_mm, tof_last_status);
  }
  delay(10);
}
