"""UDP command link to the robot firmware (firmware/Robot/Robot.ino).

Protocol, one plain-text command per packet to the robot's CMD_PORT:
  D <seq> <left> <right> <ms>   wheel speeds -1..1 (+ = forward), for ms milliseconds
  S <seq>                       stop
  P <seq>                       ping
Reply: A <seq> <flags> <tof_mm> <tof_status> <uptime_ms>
  flags: 1 motors configured, 2 blocked by the time-of-flight sensor,
         4 command refused (forward while blocked), 8 ToF running

Each drive command has its own time limit, so the robot stops by itself if
commands stop arriving. Send a fresh one more often than its `ms`.
"""
import socket
import threading
import time
from dataclasses import dataclass

MOTORS, BLOCKED, REFUSED, TOF = 1, 2, 4, 8


@dataclass
class Ack:
    seq: int
    flags: int
    tof_mm: int
    tof_status: int
    uptime_ms: int
    rtt_ms: float

    motors = property(lambda s: bool(s.flags & MOTORS))
    blocked = property(lambda s: bool(s.flags & BLOCKED))
    refused = property(lambda s: bool(s.flags & REFUSED))
    tof = property(lambda s: bool(s.flags & TOF))

    def __str__(self):
        bits = [n for n, b in (("motors", MOTORS), ("BLOCKED", BLOCKED), ("refused", REFUSED),
                               ("tof", TOF)) if self.flags & b]
        tof = f"{self.tof_mm} mm (st {self.tof_status})" if self.tof else "-"
        return f"seq {self.seq}  rtt {self.rtt_ms:.0f} ms  tof {tof}  [{' '.join(bits)}]"


class RobotLink:
    def __init__(self, host, port=5006, timeout=0.25, wait=False):
        """wait: if the robot isn't on the network yet, carry on without it and keep looking
        (watch() resolves it once it appears): HQ can map with the robot switched off, its
        marker in view, and drive as soon as it is switched on."""
        self.host, self.port = host, port
        self.addr = None
        if not self.resolve():
            if not wait:
                raise SystemExit(f"Can't find '{host}' on the network. Is the robot on and on the same Wi-Fi?")
            print(f"robot: '{host}' not on the network yet; mapping without it, and connecting when it appears")
        self.timeout = timeout
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)
        self.seq = int(time.time() * 1000) % 1_000_000   # fresh start, so the robot accepts it
        self.last = None                                  # most recent Ack
        self.last_t = None                                # when it came
        self.sent = self.lost = 0                         # commands sent / with no reply
        # One command at a time: the loop drives, the dashboard's stop button and the link
        # watch (watch()) run on other threads, and each must get its own reply.
        self.lock = threading.Lock()

    def resolve(self):
        """Look the robot up (\"robot.local\" by mDNS can take ~1 s). True if found; a new
        address (it rebooted and got another) is taken."""
        try:
            ip = socket.gethostbyname(self.host)
        except (socket.gaierror, OSError):
            return False
        if self.addr is None or self.addr[0] != ip:
            if self.addr is not None or getattr(self, "seq", None) is not None:
                print(f"robot: found '{self.host}' at {ip}")
            self.addr = (ip, self.port)
        return True

    @staticmethod
    def from_config(cfg, wait=False):
        r = cfg["robot"]
        if not r.get("host"):
            raise SystemExit("Set robot.host in config.json to the robot's IP (printed on its serial port).")
        return RobotLink(r["host"], r.get("cmd_port", 5006), wait=wait)

    def _send(self, text, wait=True):
        with self.lock:
            return self._send_locked(text, wait)

    def _send_locked(self, text, wait=True):
        if self.addr is None:                  # not found yet (watch() keeps looking)
            return None
        self.seq += 1
        self.sent += 1
        seq = self.seq
        t0 = time.time()
        self.sock.sendto(f"{text[0]} {seq}{text[1:]}".encode(), self.addr)
        if not wait:
            return None
        while True:
            try:
                data, _ = self.sock.recvfrom(128)
            except (socket.timeout, ConnectionResetError):   # Windows: ICMP unreachable -> reset
                self.lost += 1
                return None
            parts = data.decode(errors="replace").split()
            if len(parts) == 6 and parts[0] == "A" and int(parts[1]) == seq:
                self.last = Ack(seq, int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]),
                                (time.time() - t0) * 1000)
                self.last_t = time.time()
                return self.last
            # else: a late reply to an earlier command; keep waiting for ours

    def drive(self, left, right, ms=300, wait=True):
        left = max(-1.0, min(1.0, float(left)))
        right = max(-1.0, min(1.0, float(right)))
        return self._send(f"D {left:.3f} {right:.3f} {int(ms)}", wait)

    def stop(self):
        ack = None
        for _ in range(3):                     # UDP can drop a packet; stop matters most
            ack = self._send("S") or ack
            if ack:
                break
        return ack

    def ping(self):
        return self._send("P")

    def watch(self, every_s=2.0):
        """Ping the robot in the background whenever nothing else has reached it for every_s,
        so a robot that has gone quiet (flat battery, out of Wi-Fi) shows as such at once,
        not at the next drive command. Daemon thread; returns it."""
        def run():
            looked = 0.0
            while True:
                time.sleep(every_s / 2)
                quiet = self.last_t is None or time.time() - self.last_t > every_s
                # not found yet, or silent a while (switched off, rebooted onto a new
                # address): look it up again, every few seconds
                long_quiet = self.last_t is None or time.time() - self.last_t > 10
                if (self.addr is None or (quiet and long_quiet)) and time.time() - looked > 5:
                    looked = time.time()
                    self.resolve()
                if quiet:
                    try:
                        self.ping()
                    except OSError:
                        pass
        th = threading.Thread(target=run, daemon=True, name="robot-watch")
        th.start()
        return th

    def status(self):
        """For the dashboard: the last reply and how long ago."""
        a = self.last
        return dict(host=self.addr[0] if self.addr else f"{self.host} (not found yet)", age_s=None if self.last_t is None else round(time.time() - self.last_t, 1),
                    rtt_ms=None if a is None else round(a.rtt_ms), sent=self.sent, lost=self.lost,
                    uptime_s=None if a is None else round(a.uptime_ms / 1000),
                    tof_mm=None if a is None or not a.tof else a.tof_mm,
                    flags=[] if a is None else [n for n, on in (("motors", a.motors), ("blocked", a.blocked),
                                                                 ("refused", a.refused), ("tof", a.tof)) if on])

    def diag(self, timeout=2.0):
        """Ask the robot to retry its ToF sensor and scan the I2C bus.
        Returns (tof_running, [addresses]) or None if there was no reply."""
        if self.addr is None:
            return None
        self.seq += 1
        self.sock.sendto(f"I {self.seq}".encode(), self.addr)
        end = time.time() + timeout
        while time.time() < end:
            try:
                self.sock.settimeout(max(0.01, end - time.time()))
                data, _ = self.sock.recvfrom(256)
            except (socket.timeout, ConnectionResetError):
                break
            p = data.decode(errors="replace").split()
            if len(p) >= 3 and p[0] == "I" and int(p[1]) == self.seq:
                self.sock.settimeout(self.timeout)
                addrs = [] if p[3:4] in ([], ["-"], ["disabled"]) else p[3].split(",")
                self.last_ids = dict(kv.split("=") for kv in p[4:] if "=" in kv)   # chip ID reads
                return p[2] == "1", addrs
        self.sock.settimeout(self.timeout)
        return None

    def close(self):
        try:
            self.stop()
        finally:
            self.sock.close()


def explain_tof(d):
    if d is None:
        print("  ToF: robot didn't answer the I2C check (older firmware without the 'I' command?)")
    elif d[0]:
        print("  ToF: sensor found and running now.")
    elif not d[1]:
        print("  ToF: nothing answers on the I2C bus (SDA=IO2, SCL=IO0). Check, in order: sensor VCC on 3V3,\n"
              "       GND, SDA/SCL not swapped, XSHUT tied to 3V3, and the sensor's power LED if it has one.")
    elif "29" in d[1]:
        print("  ToF: a device answers at 0x29 (the VL53L1X address) but the sensor didn't start.\n"
              "       Possibly a VL53L0X or VL6180X instead of a VL53L1X: check the chip/board marking.")
    else:
        print(f"  ToF: I2C devices at 0x{', 0x'.join(d[1])}, but not at 0x29. Wrong sensor, or XSHUT held low.")


def teleop(cfg):
    """Keyboard driving from the terminal (Windows). Replaces the kit's phone app."""
    import msvcrt

    link = RobotLink.from_config(cfg)
    link.sock.settimeout(1.0)                 # first contact: allow for ARP and Wi-Fi wake-up,
    ack = None                                # and retry, since UDP packets do get lost
    for _ in range(5):
        ack = link.ping()
        if ack:
            break
    link.sock.settimeout(link.timeout)
    if ack is None:
        raise SystemExit(f"No reply from the robot at {link.addr[0]}:{link.addr[1]}. Is it on, on the "
                         "same Wi-Fi, and running firmware/Robot?")
    print("robot:", ack)
    if not ack.motors:
        print("  note: motor pins aren't set in robot_config.h, so the wheels won't move.")
    if not ack.tof:
        explain_tof(link.diag())
    print("  w/s forward/back   a/d spin left/right   q/e curve left/right   space stop\n"
          "  +/- speed          c creep on/off      x quit\n"
          "  A key keeps the robot moving until you press space or another key.\n"
          "  Creep (on by default): 0.25 s bursts with 1.25 s pauses. Slower than the motors can\n"
          "  turn continuously, and every pause gives the cameras a still view of the marker.")
    speed, cmd = 0.4, (0.0, 0.0)
    creep, burst_s, pause_s = True, 0.25, 1.25
    t_cycle = time.time()
    moves = {"w": (1, 1), "s": (-1, -1), "a": (-1, 1), "d": (1, -1), "q": (0.5, 1), "e": (1, 0.5)}
    try:
        while True:
            while msvcrt.kbhit():
                k = msvcrt.getwch().lower()
                if k == "x":
                    return
                if k == " ":
                    cmd = (0.0, 0.0)
                    link.stop()
                elif k in moves:
                    cmd = moves[k]
                elif k in "+=":
                    speed = min(1.0, speed + 0.1)
                elif k in "-_":
                    speed = max(0.1, speed - 0.1)
                elif k == "c":
                    creep = not creep
            moving = cmd != (0.0, 0.0)
            if moving and creep:
                phase = (time.time() - t_cycle) % (burst_s + pause_s)
                if phase < burst_s:            # the robot stops by itself when ms runs out
                    ack = link.drive(cmd[0] * speed, cmd[1] * speed, ms=max(int(1000 * (burst_s - phase)), 50))
                else:
                    ack = link.ping()
            elif moving:
                ack = link.drive(cmd[0] * speed, cmd[1] * speed, ms=500)
            else:
                ack = link.ping()
                t_cycle = time.time()           # the next key starts with a burst
            state = str(ack) if ack else "NO REPLY"
            print(f"\r  speed {speed:.1f}{' creep' if creep else ''}  cmd {cmd[0]*speed:+.2f} {cmd[1]*speed:+.2f}  {state}".ljust(100),
                  end="", flush=True)
            time.sleep(0.15)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        print("\nstopped")
