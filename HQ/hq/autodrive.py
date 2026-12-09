"""The robot drives itself along the planned path (planner.py), closed-loop on the pose the
cameras see.

Stop-and-go: one short burst of motion, then wait until both the robot has stopped and a
camera has taken a picture since. Only then is the next burst worked out, from where the
robot really is. That makes the loop indifferent to slow or late pictures (Wi-Fi, 6 Dec
2026), and every pause is also a still view of the marker that sharpens the camera
placement (livecal.py) as a side effect of driving: no calibration phase.

Each burst either turns toward the next point on the path (if it is more than
turn_deg off the robot's heading) or drives forward, steering a little toward it. A turn
lasts as long as this robot needs to turn by the error (turn_ms), learnt from its own turns:
fixed 0.15 s bursts turned it about 30 deg each (median over the 7-9 Dec runs), so it could not
turn by less, and anything under 25 deg was left to steering while driving. The
robot's firmware stops by itself when a command's time runs out, and refuses forward
motion when its time-of-flight sensor sees something closer than TOF_STOP_MM.
"""
import time

import numpy as np


class AutoDrive:
    def __init__(self, link, speed=0.45, burst_s=0.3, turn_s=0.15, turn_deg=8.0, lookahead_m=0.12,
                 lost_s=3.0, clearance_mm=300, track_m=0.17, body=None, tof_half_deg=12.5):
        self.link = link
        self.tof_half = np.radians(tof_half_deg)
        self.block = None                # (marker xy, heading, time) where the ToF last blocked
        # Never drive forward while the time-of-flight sensor sees something closer than this
        # (sensor to obstacle; the sensor is at the body's front, on its centreline, and one burst
        # travels up to ~10 cm). The firmware's own stop (TOF_STOP_MM, 150) is the last resort;
        # this is HQ's. Added 7 Dec 2026 after the first live drive pushed into a wall at
        # 230-300 mm readings because the map, ±10 deg unsure, had the wall elsewhere.
        self.clearance_mm = clearance_mm
        self.speed, self.burst_s, self.turn_s = speed, burst_s, turn_s
        self.turn = np.radians(turn_deg)
        self.lookahead = lookahead_m
        self.lost_s = lost_s
        self.goal = None
        self.status = "no goal: click on the floor in the viewer"
        self.busy_until = 0.0            # end of the last burst
        self.last_seen = 0.0
        self.last_ack = None
        self.bursts = []                 # (start, end) of recent commanded motion
        self.n_bursts = 0                # bursts commanded so far: the same count = the robot hasn't moved
        # What a burst really does, measured from the cameras' pose before and after it (no
        # calibration: learnt while driving). Until a few of each are seen: a turning burst
        # is half as long as a forward one at the same wheel speed, so it turns each wheel
        # through half the forward distance on a circle of the track's diameter, and one
        # radian of turn takes the time of track_m of forward driving (body width as track).
        self.track_m = track_m
        self.moves = dict(turn=[], forward=[])   # recent |yaw change| (rad) / distance (m) per burst
        self.turn_obs = []                       # recent (turn burst ms, |yaw change| rad): turn_ms
        self._pending = None             # (kind, pos, yaw, end) of the burst awaiting its result
        # The body relative to the marker (body.geometry: front, back, left, right, off), and
        # the point it turns about on the spot (robot frame, from the marker), learnt from
        # its own turns (pivot): the marker swings round it, so any two still poses with the
        # heading changed between them say where it is (observe). Until 3 such pairs are
        # seen: the body centre. From the 7 Dec recordings: 94 mm ahead of the marker, 16 mm
        # to starboard (59 of 78 turns within ~1 cm), the wheel axle; the body centre is
        # 50 mm ahead, 20 mm to starboard. The planner plans this point's path and the robot
        # steers it (ref_pos): turning on the spot leaves it where it is.
        self.body = body
        self.turn_pairs = []             # (2x2, 2): (R(yaw0) - R(yaw1)) c = pos1 - pos0 per turn
        self._still = None               # (frame time, pos, yaw) of the last still pose seen

    def pivot(self):
        """(robot-frame offset of the turning point from the marker (2,), turns it was learnt
        from). Robust least squares over the recent turns (outliers: bursts the robot slipped
        or the pose jumped), else the body centre."""
        prior = np.zeros(2) if self.body is None else np.asarray(self.body["off"], float)
        if len(self.turn_pairs) < 3:
            return prior, 0
        A = np.array([a for a, _ in self.turn_pairs])
        b = np.array([b for _, b in self.turn_pairs])
        k = np.ones(len(A), bool)
        c = prior
        for _ in range(5):
            c = np.linalg.lstsq(A[k].reshape(-1, 2), b[k].ravel(), rcond=None)[0]
            res = np.linalg.norm(np.einsum("nij,j->ni", A, c) - b, axis=1)
            k = res < max(0.02, 2 * np.median(res))
            if k.sum() < 3:
                return prior, 0
        return c, int(k.sum())

    def observe(self, robot, frame_t, still=True):
        """Every tick, with the pose the cameras see (robot: dict(pos, yaw) or None), from
        pictures taken while HQ had the robot still: a pair of still poses whose heading
        differs by over 10 deg is one more equation for the turning point (pivot). Pairs
        that also drove forward are the outliers the robust fit drops."""
        if robot is None or not still or robot.get("views", 2) < 2:
            return                                       # one view: the heading is too unsure
        pos, yaw = np.asarray(robot["pos"][:2], float), float(robot["yaw"])
        k = self._still
        if k is not None and frame_t == k[0]:
            return                                       # the same pictures again
        if k is not None and abs((yaw - k[2] + np.pi) % (2 * np.pi) - np.pi) > np.radians(10) \
                and np.linalg.norm(pos - k[1]) < 0.3:
            R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            self.turn_pairs = (self.turn_pairs + [(R(k[2]) - R(yaw), pos - k[1])])[-40:]
        self._still = (frame_t, pos, yaw)

    def ref_pos(self, robot):
        """World xy of the turning point for a robot dict (pos: the marker's, yaw)."""
        c, _ = self.pivot()
        y = float(robot["yaw"])
        return np.array([robot["pos"][0] + np.cos(y) * c[0] - np.sin(y) * c[1],
                         robot["pos"][1] + np.sin(y) * c[0] + np.cos(y) * c[1]])

    def sweep(self):
        """(turning point's robot-frame offset, radius): the circle the body sweeps when it
        turns on the spot (the farthest corner from the turning point)."""
        c, _ = self.pivot()
        if self.body is None:
            return c, None
        g = self.body
        r = max(np.hypot(a - c[0], b - c[1]) for a in (g["front"], -g["back"]) for b in (g["left"], -g["right"]))
        return c, float(r)

    def driven_between(self, t0, t1, margin_s=0.5):
        """Whether HQ had the robot moving at any time in [t0 - margin, t1]: the margin covers
        not knowing exactly when a camera took the picture it was asked for."""
        return any(a < t1 and b > t0 - margin_s for a, b in self.bursts)

    def turn_m_per_rad(self):
        """Floor one forward burst covers per radian one turning burst turns (m/rad): what a
        radian of turning costs the planner, in metres of clear floor (planner.turn_cost).
        Each burst is one stop-and-go cycle, so this is time, measured in floor."""
        f, t = self.moves["forward"], self.moves["turn"]
        if len(f) >= 3 and len(t) >= 3 and np.median(t) > 1e-3:
            return float(np.median(f) / np.median(t))
        return self.track_m

    def _learn(self, pos, yaw, frame_t):
        """The pose after the last burst, once a picture taken after it ended is in."""
        k = self._pending
        if k is None or frame_t < k[3] + 0.05:
            return
        self._pending = None
        if k[0] == "turn":
            v = abs((yaw - k[2] + np.pi) % (2 * np.pi) - np.pi)
            if len(k) > 4:
                self.turn_obs = (self.turn_obs + [(k[4], v)])[-20:]
        else:
            v = float(np.linalg.norm(pos - k[1]))
        self.moves[k[0]] = (self.moves[k[0]] + [v])[-15:]

    TURN_PRIOR = (150, np.radians(30))   # one 0.15 s burst turned ~30 deg (7-9 Dec runs)

    def turn_model(self):
        """How turning time becomes turn: yaw = rate x (ms - dead). dead: the part of a burst
        spent getting the wheels going (static friction, motor spin-up). Fitted to this
        robot's own recent turns once they span two durations at least 30 ms apart; before
        that, the prior's rate through zero. Returns (rate rad/ms, dead ms)."""
        o = np.array(self.turn_obs, float).reshape(-1, 2)
        ms0, y0 = self.TURN_PRIOR
        if len(o) >= 3 and np.ptp(o[:, 0]) >= 30:
            A = np.c_[o[:, 0], -np.ones(len(o))]
            (rate, rd), *_ = np.linalg.lstsq(A, o[:, 1], rcond=None)
            if rate > 1e-5:
                return float(rate), float(np.clip(rd / rate, 0, o[:, 0].max()))
        if len(o) >= 3:                                  # one duration so far: rate through zero
            return float(np.median(o[:, 1] / o[:, 0])), 0.0
        return y0 / ms0, 0.0

    def turn_ms(self, err):
        """Burst length to turn by |err|: dead time plus |err| at the learnt rate, at least
        what turns it a degree beyond the dead time (shorter does nothing worth a stop-and-go
        cycle), at most twice the default burst (big turns take several, re-aimed each)."""
        rate, dead = self.turn_model()
        lo = dead + np.radians(1) / rate
        return int(round(np.clip(dead + abs(err) / rate, max(lo, 40), 2000 * self.turn_s)))

    def set_goal(self, xy):
        self.goal = None if xy is None else np.asarray(xy[:2], float)
        self.status = "goal set" if self.goal is not None else "stopped"
        if self.goal is None and self.link is not None:
            self.link.stop()

    def _clear(self, pos, yaw, near, sweep_m, back_m=0.12, turn=None):
        """Whether turning on the spot through angle turn (rad, + anticlockwise) is safe:
        something inside what the body sweeps about its turning point through that angle no
        likelier than not (without a body, or turn None: anything within sweep_m of the
        marker); and whether backing off is (the same for the strip behind the body, back_m
        deep). Only the slice the turn sweeps counts: a 30 deg turn away from a box beside
        the robot, inside the full turning circle, is clear. pos: the marker's. near: points
        (n, 2+), or dict(P, w, g): points, the chance each holds its group's thing, and the
        group (one thing each, so a group's chances add: a ToF reading is one thing
        somewhere on its arc, tofmap.py). The planner's majority rule (planner.plan)."""
        if near is None:
            return True, True
        if not isinstance(near, dict):
            P = np.asarray(near, float).reshape(-1, 3)[:, :2] if len(near) else np.zeros((0, 2))
            near = dict(P=P, w=np.ones(len(P)), g=np.arange(len(P)))
        P, w, g = np.asarray(near["P"], float)[:, :2], np.asarray(near["w"], float), np.asarray(near["g"], int)
        if not len(P):
            return True, True
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        port = np.array([-fwd[1], fwd[0]])
        d = P - pos
        along, across = d @ fwd, d @ port                # robot frame, from the marker

        def chance(m):
            if not m.any():
                return 0.0
            q = np.minimum(np.bincount(g[m], weights=w[m]), 1.0)
            return float(1.0 - np.prod(1.0 - q))
        if self.body is None or turn is None:
            behind = (along < 0) & (along > -(sweep_m + back_m)) & (np.abs(across) < sweep_m)
            return chance(np.hypot(along, across) <= sweep_m) <= 0.5, chance(behind) <= 0.5
        bd = self.body
        behind = (along < -bd["back"] + 0.02) & (along > -bd["back"] - back_m) & (across < bd["left"]) & (across > -bd["right"])
        return chance(self.swept(along, across, turn)) <= 0.5, chance(behind) <= 0.5

    def swept(self, along, across, turn):
        """Which points (robot frame, from the marker) the body passes over turning on the
        spot through angle turn about the turning point: the rectangle at every angle from
        0 to turn (every 3 deg; its corners then arc under 1 mm past the samples)."""
        bd = self.body
        c, _ = self.pivot()
        u0, v0 = along - c[0], across - c[1]             # from the turning point
        f, bk, l, r = bd["front"] - c[0], bd["back"] + c[0], bd["left"] - c[1], bd["right"] + c[1]
        hit = np.zeros(len(u0), bool)
        for th in np.linspace(0.0, turn, max(2, int(np.ceil(abs(turn) / np.radians(3))) + 1)):
            cs, sn = np.cos(th), np.sin(th)
            u, v = cs * u0 + sn * v0, -sn * u0 + cs * v0   # the point, in the turned body's frame
            hit |= (u <= f) & (u >= -bk) & (v <= l) & (v >= -r)
        return hit

    def step(self, robot, frame_t, plan, tol_m, tof_mm=None, near=None, sweep_m=0.18, tof_fresh=True):
        """One loop tick. robot: dict(pos, yaw) or None; frame_t: time the robot pose's
        pictures were taken; plan: planner.plan() result or None; tol_m: how close counts
        as arrived (one map cell)."""
        now = time.time()
        if self.goal is None or self.link is None:
            return
        if robot is None:
            if now - self.last_seen > self.lost_s:
                self.status = "robot not seen: waiting (firmware stops the motors)"
            return
        self.last_seen = now
        if now < self.busy_until or frame_t < self.busy_until + 0.05:
            return                                       # still moving, or no picture since
        pos, yaw = np.asarray(robot["pos"][:2], float), float(robot["yaw"])
        self._learn(pos, yaw, frame_t)
        marker = pos
        pos = self.ref_pos(robot)                        # steer the turning point (the plan's)
        if np.linalg.norm(self.goal - pos) <= tol_m:
            self.link.stop()
            self.status = f"arrived (within {100 * tol_m:.0f} cm)"
            self.goal = None
            return
        if plan is None or plan.get("path") is None:
            self.link.stop()
            self.status = "waiting: " + (plan["status"] if plan else "no map yet")
            return
        path = np.asarray(plan["path"], float)
        far = np.linalg.norm(path - pos, axis=1) >= self.lookahead
        k = int(np.argmax(far)) if far.any() else len(path) - 1
        target = path[k]
        err = (np.arctan2(*(target - pos)[::-1]) - yaw + np.pi) % (2 * np.pi) - np.pi
        escape = None
        blocked_now = tof_fresh and tof_mm is not None and tof_mm < self.clearance_mm
        if blocked_now:
            self.block = (marker.copy(), yaw, now)
        elif self.block is not None and (np.linalg.norm(marker - self.block[0]) > 0.15 or now - self.block[2] > 60):
            self.block = None                        # left the spot (or long ago): forgotten
        if not blocked_now and self.block is not None and abs(err) > self.turn:
            # Turned away from a close reading, and the path points back towards it: the
            # planner lets the body come closer than the 30 cm clearance, so the path keeps
            # leading there. Turning back only meets the reading again (9 Dec 17:44 run: 12
            # minutes of turning +25 deg away and -27 deg back). With the sensor clear this
            # way, drive out of the spot instead; the next plan starts from somewhere new.
            back = (self.block[1] - np.arctan2(*(target - pos)[::-1]) + np.pi) % (2 * np.pi) - np.pi
            if abs(back) <= 2 * self.tof_half:
                err, escape = 0.0, target
        if blocked_now and abs(err) <= self.turn:
            # Blocked ahead, and the path still starts straight ahead: the planner lets the body
            # come closer than the ToF clearance before it bends away. Neither moved (9 Dec: 13
            # minutes facing a reading at 22 cm, the path going 13 cm on, then right). So turn
            # now towards where the path goes once it bends more than the sensor's full width
            # (25 deg) off this heading: the sensor then looks clear of what it sees now.
            ahead = np.asarray(plan["path"], float)[k:]
            off = (np.arctan2(ahead[:, 1] - pos[1], ahead[:, 0] - pos[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
            j = np.flatnonzero(np.abs(off) > 2 * self.tof_half)
            if len(j):
                err, escape = float(off[j[0]]), ahead[j[0]]
        if abs(err) > self.turn:
            # Turning on the spot sweeps the body round the turning point: with anything
            # likely inside the slice this turn sweeps, back off first (7 Dec 2026: turning
            # 10 cm from the long box shoved it round). near: obstacle points (map,
            # footprints, ToF hits).
            turn_ok, back_ok = self._clear(marker, yaw, near, sweep_m, turn=err)
            if not turn_ok:
                if not back_ok:
                    self.link.stop()
                    self.status = "boxed in: no room to turn or back off; stopped"
                    return
                ack = self.link.drive(-self.speed, -self.speed, ms=int(1000 * self.burst_s))
                self.last_ack, self.busy_until = ack, time.time() + self.burst_s
                self.bursts = [b for b in self.bursts if b[1] > now - 10] + [(now, self.busy_until)]
                self.n_bursts += 1
                self.status = "backing off: too close to an obstacle to turn here"
                return
            s = self.speed * np.sign(err)                # + = turn left (anticlockwise)
            ms = self.turn_ms(err)                        # as long as this robot needs for err
            ack, dur, what = self.link.drive(-s, s, ms=ms), ms / 1000, "turning"
            if escape is not None:
                what = f"turning away from a time-of-flight reading at {tof_mm} mm"
        elif not tof_fresh:
            # no reading in the last half second (the link dropped, the sensor stalled): never
            # drive forward blind. 9 Dec: the last reading was 287 mm (under the clearance), the
            # robot stopped answering for a moment, and with no fresh reading the check was
            # skipped and it drove into the coffee jar
            self.link.stop()
            self.busy_until = time.time()
            self.status = "waiting: no fresh time-of-flight reading, so not driving forward"
            return
        elif tof_mm is not None and tof_mm < self.clearance_mm:
            # the sensor outranks the map: stop; the reading is in the map as an obstacle
            # (app.py), so the next plan goes round it, starting with a turn
            self.link.stop()
            self.busy_until = time.time()
            self.status = (f"blocked: time-of-flight reading {tof_mm} mm ahead "
                           f"(under {self.clearance_mm} mm), path straight ahead; waiting for a re-plan")
            return
        else:
            # steer: up to half speed difference at the turn-on-the-spot threshold
            k_s = float(np.clip(err / self.turn, -1, 1)) * 0.5
            ack = self.link.drive(self.speed * (1 - k_s), self.speed * (1 + k_s), ms=int(1000 * self.burst_s))
            dur, what = self.burst_s, "forward"
            if escape is not None:
                what = "forward, out of the spot blocked by the time-of-flight sensor (path leads back there)"
        self.last_ack = ack
        self.busy_until = time.time() + dur
        self.bursts = [b for b in self.bursts if b[1] > now - 10] + [(now, self.busy_until)]
        self.n_bursts += 1
        if ack is not None and not ack.refused:
            self._pending = ("turn" if what.startswith("turning") else "forward", marker, yaw, self.busy_until,
                             *((ms,) if what.startswith("turning") else ()))
        if ack is None:
            self.status = "robot not answering"
        elif ack.refused:
            self.status = f"blocked: time-of-flight reading {ack.tof_mm} mm; re-planning"
        else:
            self.status = (f"{what}, {plan['status']}" if what.startswith("forward, out") else
                           f"{what}, {np.degrees(err):+.0f}° to the path, {plan['status']}")
