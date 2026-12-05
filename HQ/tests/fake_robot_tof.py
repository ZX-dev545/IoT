"""Sends fake VL53L1X UDP packets to HQ (port 5005), as the robot firmware does.
Run alongside tests.fake_cams + `python -m hq --config tests/fake_config.json run`."""
import json, socket, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
seq = 0
while True:
    d = 600 + 200 * ((seq // 20) % 2)          # alternate 0.6 m / 0.8 m every second
    s.sendto(json.dumps({"seq": seq, "t": int(time.time() * 1000) % 2**32, "d": d, "st": 0,
                         "sig": 1.5}).encode(), ("127.0.0.1", 5005))
    seq += 1
    time.sleep(0.05)
