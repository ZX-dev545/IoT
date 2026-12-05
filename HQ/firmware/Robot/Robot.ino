// Robot firmware: HQ drives the motors over UDP; the VL53L1X stops it locally.
//
// Board: "AI Thinker ESP32-CAM". Settings in robot_config.h, Wi-Fi in secrets.h
// (copy secrets.example.h). Motors stay off until the pins in robot_config.h are set.
//
// Protocol (UDP, plain text, one command per packet, port CMD_PORT):
//   D <seq> <left> <right> <ms>   wheel speeds -1..1 (+ = forward), run for ms (<= MAX_CMD_MS)
//   S <seq>                       stop now
//   P <seq>                       ping: no change, just reply
//   I <seq>                       I2C diagnosis: if the ToF isn't running, retry it and scan
//                                 the bus. Reply: I <seq> <tof 0/1> <addresses, hex, or ->
// Every other packet gets a reply to the sender's address and port:
//   A <seq> <flags> <tof_mm> <tof_status> <uptime_ms>
//
// Firmware updates over Wi-Fi (ArduinoOTA, port 3232, password OTA_PASS in secrets.h),
// so the board doesn't have to come off the robot. Motors stop when an update starts.
//   flags: 1 motors configured, 2 blocked (obstacle closer than TOF_STOP_MM),
//          4 this command refused (forward motion while blocked), 8 ToF sensor running
// The motors stop by themselves when a command's time runs out, so a lost
// packet, a crashed laptop or a Wi-Fi drop all end in a stopped robot.

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <ArduinoOTA.h>
#include <WiFiMulti.h>
#include "secrets.h"
#ifndef WIFI2_SSID          // optional second network, e.g. a phone hotspot
#define WIFI2_SSID ""
#define WIFI2_PASS ""
#endif
#ifndef OTA_PASS
#error "Add #define OTA_PASS \"...\" to secrets.h (see secrets.example.h)"
#endif
#include "robot_config.h"
#if USE_TOF
#include "tof_link.h"
#endif

#if !defined(ESP_ARDUINO_VERSION_MAJOR) || ESP_ARDUINO_VERSION_MAJOR < 3
#error "Needs the ESP32 Arduino core 3.x (Boards Manager: esp32 by Espressif)"
#endif

#define MOTORS_CONFIGURED (MOTOR_L_A >= 0 && MOTOR_L_B >= 0 && MOTOR_R_A >= 0 && MOTOR_R_B >= 0)
#if !MOTORS_CONFIGURED
#warning "Motor pins not set in robot_config.h: motors disabled"
#endif

static WiFiUDP cmd_udp;
static WiFiMulti wifi_multi;
static volatile float cur_l = 0, cur_r = 0;   // what the motors are doing now
static uint32_t run_until = 0;                // millis() when the current command ends
static bool moving = false;
static bool blocked = false;
static bool tof_ok = false;
static uint32_t last_seq = 0;
static bool have_seq = false;

// ---------------- motors ----------------
static const uint32_t PWM_BITS = 10, PWM_MAX = (1u << PWM_BITS) - 1;

static void pwm_pin(int pin) {
  if (pin >= 0) ledcAttach(pin, MOTOR_PWM_HZ, PWM_BITS);
}

static uint32_t duty_for(float v) {
  float a = fabsf(v);
  if (a < 0.01f) return 0;
  if (a > 1.0f) a = 1.0f;
  return (uint32_t)((MOTOR_MIN_DUTY + (1.0f - MOTOR_MIN_DUTY) * a) * PWM_MAX);
}

static void set_motor(int pa, int pb, int pen, bool invert, float v) {
  if (pa < 0 || pb < 0) return;
  if (invert) v = -v;
  uint32_t d = duty_for(v);
  if (pen >= 0) {                      // direction on A/B, speed on EN
    digitalWrite(pa, v > 0 && d ? HIGH : LOW);
    digitalWrite(pb, v < 0 && d ? HIGH : LOW);
    ledcWrite(pen, d);
  } else {                             // speed by PWM on whichever input is "on"
    ledcWrite(pa, v > 0 ? d : 0);
    ledcWrite(pb, v < 0 ? d : 0);
  }
}

static void motors_set(float l, float r) {
  cur_l = l;
  cur_r = r;
  set_motor(MOTOR_L_A, MOTOR_L_B, MOTOR_L_EN, MOTOR_L_INVERT, l);
  set_motor(MOTOR_R_A, MOTOR_R_B, MOTOR_R_EN, MOTOR_R_INVERT, r);
}

static void motors_stop() {
  motors_set(0, 0);
  moving = false;
}

static void motors_begin() {
#if MOTORS_CONFIGURED
  if (MOTOR_L_EN >= 0) { pinMode(MOTOR_L_A, OUTPUT); pinMode(MOTOR_L_B, OUTPUT); pwm_pin(MOTOR_L_EN); }
  else { pwm_pin(MOTOR_L_A); pwm_pin(MOTOR_L_B); }
  if (MOTOR_R_EN >= 0) { pinMode(MOTOR_R_A, OUTPUT); pinMode(MOTOR_R_B, OUTPUT); pwm_pin(MOTOR_R_EN); }
  else { pwm_pin(MOTOR_R_A); pwm_pin(MOTOR_R_B); }
  if (MOTOR_STBY >= 0) { pinMode(MOTOR_STBY, OUTPUT); digitalWrite(MOTOR_STBY, HIGH); }
#endif
  motors_stop();
}

// Called from the ToF task the moment something is too close.
void tof_on_too_close(uint16_t mm) {
  if (cur_l + cur_r > 0) motors_set(0, 0);   // only cut forward motion; turning away still works
}

// ---------------- commands ----------------
static void reply(uint32_t seq, uint8_t extra) {
  uint8_t flags = extra | (MOTORS_CONFIGURED ? 1 : 0) | (blocked ? 2 : 0) | (tof_ok ? 8 : 0);
  int mm = -1, st = 255;
#if USE_TOF
  if (tof_ok) { mm = tof_last_mm; st = tof_last_status; }
#endif
  char out[64];
  int n = snprintf(out, sizeof out, "A %lu %u %d %d %lu", (unsigned long)seq, flags, mm, st,
                   (unsigned long)millis());
  cmd_udp.beginPacket(cmd_udp.remoteIP(), cmd_udp.remotePort());
  cmd_udp.write((const uint8_t *)out, n);
  cmd_udp.endPacket();
}

// "I": retry the sensor if it isn't running, then list what answers on the I2C bus.
static void diag_reply(uint32_t seq) {
  char out[160];
  int n = snprintf(out, sizeof out, "I %lu ", (unsigned long)seq);
#if USE_TOF
  if (!tof_ok) {
    motors_stop();                    // the retry can block the loop for ~0.5 s
    tof_ok = tof_begin();
  }
  if (tof_ok) {
    n += snprintf(out + n, sizeof out - n, "1 29");   // don't scan: the ToF task owns the bus
  } else {
    n += snprintf(out + n, sizeof out - n, "0 ");
    int found = 0;
    for (uint8_t a = 1; a < 127 && n < (int)sizeof out - 4; a++) {
      Wire.beginTransmission(a);
      if (Wire.endTransmission() == 0) n += snprintf(out + n, sizeof out - n, found++ ? ",%02X" : "%02X", a);
    }
    if (!found) n += snprintf(out + n, sizeof out - n, "-");
    // Something at 0x29 that won't start: read both models' ID registers to tell
    // a VL53L1X (16-bit index 0x010F -> 0xEACC) from a VL53L0X (8-bit index 0xC0 -> 0xEE).
    Wire.beginTransmission(0x29);
    if (Wire.endTransmission() == 0) {
      int id1 = -1, id0 = -1;
      Wire.beginTransmission(0x29); Wire.write(0x01); Wire.write(0x0F);
      if (Wire.endTransmission(false) == 0 && Wire.requestFrom(0x29, 2) == 2) id1 = (Wire.read() << 8) | Wire.read();
      Wire.beginTransmission(0x29); Wire.write(0xC0);
      if (Wire.endTransmission(false) == 0 && Wire.requestFrom(0x29, 1) == 1) id0 = Wire.read();
      n += snprintf(out + n, sizeof out - n, " id1x=%04X id0x=%02X", id1 & 0xFFFF, id0 & 0xFF);
    }
  }
#else
  n += snprintf(out + n, sizeof out - n, "0 disabled");
#endif
  cmd_udp.beginPacket(cmd_udp.remoteIP(), cmd_udp.remotePort());
  cmd_udp.write((const uint8_t *)out, n);
  cmd_udp.endPacket();
}

static void handle_packet() {
  char buf[96];
  int n = cmd_udp.read(buf, sizeof buf - 1);
  if (n <= 0) return;
  buf[n] = 0;
#if USE_TOF
  tof_set_hq(cmd_udp.remoteIP());     // send readings to whoever is driving
#endif
  char op = 0;
  unsigned long seq = 0;
  float l = 0, r = 0;
  long ms = 0;
  int got = sscanf(buf, "%c %lu %f %f %ld", &op, &seq, &l, &r, &ms);
  if (got < 2) return;

  // Drop late, out-of-order packets. A big jump backwards means HQ restarted: accept it.
  int32_t age = (int32_t)(last_seq - seq);
  bool stale = have_seq && age >= 0 && age < 1000;
  if (!stale) { last_seq = seq; have_seq = true; }

  if (op == 'I') { diag_reply(seq); return; }

  uint8_t extra = 0;
  if (op == 'S') {
    motors_stop();                    // stop is always honoured, stale or not
  } else if (op == 'D' && got == 5 && !stale) {
    l = constrain(l, -1.0f, 1.0f);
    r = constrain(r, -1.0f, 1.0f);
    ms = constrain(ms, 0L, (long)MAX_CMD_MS);
    if (blocked && l + r > 0) {
      motors_stop();
      extra = 4;
    } else if (ms == 0 || (fabsf(l) < 0.01f && fabsf(r) < 0.01f)) {
      motors_stop();
    } else {
      motors_set(l, r);
      run_until = millis() + ms;
      moving = true;
    }
  }
  reply(seq, extra);
}

// ---------------- main ----------------
void setup() {
  Serial.begin(115200);
  motors_begin();                     // outputs defined (and off) before anything else
#if MOTOR_L_A != 4 && MOTOR_L_B != 4 && MOTOR_R_A != 4 && MOTOR_R_B != 4 && \
    MOTOR_L_EN != 4 && MOTOR_R_EN != 4 && MOTOR_STBY != 4 && TOF_SDA != 4 && TOF_SCL != 4
  pinMode(4, OUTPUT); digitalWrite(4, LOW);   // flash LED off (it can glow when floating)
#endif
  pinMode(STATUS_LED, OUTPUT); digitalWrite(STATUS_LED, HIGH);   // off (active low)

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);               // power saving adds 100+ ms latency to commands
  wifi_multi.addAP(WIFI_SSID, WIFI_PASS);
  if (strlen(WIFI2_SSID)) wifi_multi.addAP(WIFI2_SSID, WIFI2_PASS);
  Serial.print("WiFi connecting");
  while (wifi_multi.run(5000) != WL_CONNECTED) {   // whichever known network is in range
    Serial.print(".");
    digitalWrite(STATUS_LED, !digitalRead(STATUS_LED));
  }
  Serial.printf("\nWiFi connected to %s", WiFi.SSID().c_str());
  digitalWrite(STATUS_LED, LOW);      // solid on: connected
  cmd_udp.begin(CMD_PORT);

  ArduinoOTA.setHostname("robot");    // also answers as robot.local
  ArduinoOTA.setPassword(OTA_PASS);
  ArduinoOTA.onStart([] { motors_stop(); });
  ArduinoOTA.begin();
#if USE_TOF
  tof_ok = tof_begin();
#endif
  Serial.printf("\nRobot ready at %s, UDP port %d. Motors %s, ToF %s\n",
                WiFi.localIP().toString().c_str(), CMD_PORT,
                MOTORS_CONFIGURED ? "configured" : "DISABLED (set pins in robot_config.h)",
                tof_ok ? "running" : "off");
}

void loop() {
  ArduinoOTA.handle();
  if (cmd_udp.parsePacket()) handle_packet();

  if (moving && (int32_t)(millis() - run_until) >= 0) motors_stop();   // command time is up

#if USE_TOF
  if (tof_ok) {
    bool fresh = millis() - tof_last_ms < 500;
    bool valid = fresh && tof_last_status == 0;
    if (valid && tof_last_mm < TOF_STOP_MM) blocked = true;
    else if (!fresh || (valid && tof_last_mm > TOF_CLEAR_MM)) blocked = false;
    if (blocked && cur_l + cur_r > 0) motors_stop();
  }
#endif

  static uint32_t last_print = 0;     // repeat the IP so a late serial monitor still sees it
  if (millis() - last_print > 5000) {
    last_print = millis();
    if (WiFi.status() != WL_CONNECTED) {
      motors_stop();                  // already stopped by the command timeout; be explicit
      wifi_multi.run(3000);           // rejoin whichever known network is in range
    }
    Serial.printf("robot %s:%d  wifi %s  blocked %d\n", WiFi.localIP().toString().c_str(), CMD_PORT,
                  WiFi.status() == WL_CONNECTED ? "up" : "DOWN", blocked);
  }
  delay(2);
}
