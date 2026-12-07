"""The robot drives itself along the planned path (planner.py), closed-loop on the pose the
cameras see.

Stop-and-go: one short burst of motion, then wait until both the robot has stopped and a
camera has taken a picture since. Only then is the next burst worked out, from where the
robot really is. That makes the loop indifferent to slow or late pictures (Wi-Fi, 6 Dec
2026), and every pause is also a still view of the marker that sharpens the camera
placement (livecal.py) as a side effect of driving: no calibration phase.

Each burst either turns toward the next point on the path (if it is more than
turn_deg off the robot's heading) or drives forward, steering a little toward it. The
robot's firmware stops by itself when a command's time runs out, and refuses forward
motion when its time-of-flight sensor sees something closer than TOF_STOP_MM.
"""
import time

import numpy as np


class AutoDrive:
    def __init__(self, link, speed=0.45, burst_s=0.3, turn_s=0.15, turn_deg=25.0, lookahead_m=0.12,
                 lost_s=3.0, clearance_mm=300):
        self.link = link
        # Never drive forward while the time-of-flight sensor sees something closer than this
        # (sensor to obstacle; the body's front is 10 mm ahead of the sensor, and one burst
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

    def driven_between(self, t0, t1, margin_s=0.5):
        """Whether HQ had the robot moving at any time in [t0 - margin, t1]: the margin covers
        not knowing exactly when a camera took the picture it was asked for."""
        return any(a < t1 and b > t0 - margin_s for a, b in self.bursts)

    def set_goal(self, xy):
        self.goal = None if xy is None else np.asarray(xy[:2], float)
        self.status = "goal set" if self.goal is not None else "stopped"
        if self.goal is None and self.link is not None:
            self.link.stop()

    def _clear(self, pos, yaw, near, sweep_m, back_m=0.12):
        """Whether turning on the spot is safe (no obstacle within sweep_m of the robot's
        centre) and whether backing off is (none in the strip behind, back_m deep)."""
        if near is None or not len(near):
            return True, True
        d = np.asarray(near, float)[:, :2] - pos
        turn_ok = bool((np.linalg.norm(d, axis=1) > sweep_m).all())
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        along, across = d @ fwd, d @ np.array([-fwd[1], fwd[0]])
        behind = (along < 0) & (along > -(sweep_m + back_m)) & (np.abs(across) < sweep_m)
        return turn_ok, not behind.any()

    def step(self, robot, frame_t, plan, tol_m, tof_mm=None, near=None, sweep_m=0.18):
        """One loop tick. robot: dict(pos, yaw) or None; frame_t: time the robot pose's
        pictures were taken; plan: planner.plan() result or None; tol_m: how close counts
        as arrived (one map cell)."""
        now = time.time()
        if self.goal is None or self.link is None:
            return
        if robot is None:
            if now - self.last_seen > self.lost_s:
                self.status = "robot not seen: waiting (it stops by itself)"
            return
        self.last_seen = now
        if now < self.busy_until or frame_t < self.busy_until + 0.05:
            return                                       # still moving, or no picture since
        pos, yaw = np.asarray(robot["pos"][:2], float), float(robot["yaw"])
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
        if abs(err) > self.turn:
            # Turning on the spot sweeps a circle (the body's half-diagonal and the marker
            # card): with anything inside it, back off first (7 Dec 2026: turning 10 cm from
            # the long box shoved it round). near: obstacle points (map, footprints, ToF hits).
            turn_ok, back_ok = self._clear(pos, yaw, near, sweep_m)
            if not turn_ok:
                if not back_ok:
                    self.link.stop()
                    self.status = "boxed in: no room to turn or back off; stopped"
                    return
                ack = self.link.drive(-self.speed, -self.speed, ms=int(1000 * self.burst_s))
                self.last_ack, self.busy_until = ack, time.time() + self.burst_s
                self.bursts = [b for b in self.bursts if b[1] > now - 10] + [(now, self.busy_until)]
                self.status = "backing off: too close to something to turn here"
                return
            s = self.speed * np.sign(err)                # + = turn left (anticlockwise)
            ack, dur, what = self.link.drive(-s, s, ms=int(1000 * self.turn_s)), self.turn_s, "turning"
        elif tof_mm is not None and tof_mm < self.clearance_mm:
            # the sensor outranks the map: stop; the reading is in the map as an obstacle
            # (app.py), so the next plan goes round it, starting with a turn
            self.link.stop()
            self.busy_until = time.time()
            self.status = (f"blocked: time-of-flight sees something {tof_mm} mm ahead "
                           f"(under {self.clearance_mm} mm); re-planning round it")
            return
        else:
            k_s = err / self.turn * 0.5                   # steer: up to half speed difference
            ack = self.link.drive(self.speed * (1 - k_s), self.speed * (1 + k_s), ms=int(1000 * self.burst_s))
            dur, what = self.burst_s, "forward"
        self.last_ack = ack
        self.busy_until = time.time() + dur
        self.bursts = [b for b in self.bursts if b[1] > now - 10] + [(now, self.busy_until)]
        if ack is None:
            self.status = "robot not answering"
        elif ack.refused:
            self.status = f"blocked: time-of-flight sees something at {ack.tof_mm} mm; re-planning"
        else:
            self.status = f"{what}, {np.degrees(err):+.0f}° to the path, {plan['status']}"
