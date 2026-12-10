"""Safety-wrapped Tello control layer.

All safety limits live here in code. Anything that drives the drone (a manual
demo, an agent loop, an MCP server) must go through SafeTello.

Usage:
    python tello_control.py --dry-run      # log commands, never touch the drone
    python tello_control.py                # live: connect to the Tello's Wi-Fi first
"""
import argparse
import logging
import math
import threading
import time

log = logging.getLogger("tello")

# ---- Safety limits (edit here, not in prompts) ----
MIN_MOVE_CM = 20          # Tello SDK minimum
MAX_MOVE_CM = 100         # per single command
MAX_HEIGHT_CM = 150       # altitude cap
MAX_RADIUS_CM = 300       # horizontal distance cap from the takeoff point
MAX_STEPS = 40            # commands per session
MIN_BATTERY_TAKEOFF = 30  # % required to take off
LOW_BATTERY_LAND = 15     # % at which we auto-land
WATCHDOG_SECONDS = 30     # land if no command arrives for this long
MAX_ROTATE_DEG = 180


class SafetyError(Exception):
    pass


class FakeTello:
    """Stand-in used by --dry-run. Same methods, no network."""

    def __init__(self):
        self.height = 0

    def connect(self): log.info("[dry] connect")
    def get_battery(self): return 100
    def get_height(self): return self.height
    def takeoff(self): self.height = 80; log.info("[dry] takeoff")
    def land(self): self.height = 0; log.info("[dry] land")
    def emergency(self): log.info("[dry] EMERGENCY")
    def end(self): log.info("[dry] end")
    def streamon(self): log.info("[dry] streamon")
    def get_frame_read(self): raise SafetyError("no camera in dry-run")

    def move(self, direction, cm): log.info("[dry] move %s %s", direction, cm)
    def rotate_clockwise(self, d): log.info("[dry] cw %s", d)
    def rotate_counter_clockwise(self, d): log.info("[dry] ccw %s", d)


class SafeTello:
    def __init__(self, dry_run=False):
        if dry_run:
            self.drone = FakeTello()
        else:
            from djitellopy import Tello
            self.drone = Tello()
        self.dry_run = dry_run
        self.flying = False
        self.steps = 0
        self.x = self.y = 0.0     # cm from takeoff point (x = forward, y = right)
        self.heading = 0.0        # degrees clockwise from takeoff heading
        self.last_cmd = time.time()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self.drone.connect()
        log.info("connected, battery %s%%", self.drone.get_battery())
        threading.Thread(target=self._watchdog, daemon=True).start()

    # ---- internals ----
    def _watchdog(self):
        while not self._stop.wait(1):
            if not self.flying:
                continue
            idle = time.time() - self.last_cmd
            if idle > WATCHDOG_SECONDS:
                log.warning("watchdog: no command for %.0fs, landing", idle)
                self.land()
            elif self.battery() < LOW_BATTERY_LAND:
                log.warning("low battery, landing")
                self.land()

    def _touch(self):
        self.steps += 1
        self.last_cmd = time.time()
        if self.steps > MAX_STEPS:
            self.land()
            raise SafetyError(f"step limit {MAX_STEPS} reached, landed")

    def _need_flying(self):
        if not self.flying:
            raise SafetyError("not flying; call takeoff first")

    # ---- tools ----
    def battery(self):
        return self.drone.get_battery()

    def state(self):
        with self._lock:
            return {
                "flying": self.flying,
                "battery": self.battery(),
                "height_cm": self.drone.get_height(),
                "x_cm": round(self.x), "y_cm": round(self.y),
                "heading_deg": round(self.heading) % 360,
                "steps_used": self.steps, "steps_max": MAX_STEPS,
            }

    def takeoff(self):
        with self._lock:
            if self.flying:
                raise SafetyError("already flying")
            if self.battery() < MIN_BATTERY_TAKEOFF:
                raise SafetyError(f"battery below {MIN_BATTERY_TAKEOFF}%")
            self._touch()
            self.drone.takeoff()
            self.flying = True
            self.x = self.y = 0.0
            self.heading = 0.0
            return self.state()

    def land(self):
        with self._lock:
            self.last_cmd = time.time()
            if self.flying:
                self.drone.land()
                self.flying = False
            return self.state()

    def emergency_stop(self):
        """Cuts motors immediately. The drone will fall."""
        self.drone.emergency()
        self.flying = False

    def move(self, direction, cm):
        """direction: forward|back|left|right|up|down; cm clamped to limits."""
        direction = direction.lower()
        if direction not in ("forward", "back", "left", "right", "up", "down"):
            raise SafetyError(f"bad direction {direction!r}")
        cm = int(max(MIN_MOVE_CM, min(MAX_MOVE_CM, cm)))
        with self._lock:
            self._need_flying()
            if direction in ("up", "down"):
                h = self.drone.get_height()
                new_h = h + cm if direction == "up" else h - cm
                if new_h > MAX_HEIGHT_CM:
                    raise SafetyError(f"altitude cap {MAX_HEIGHT_CM} cm")
                if new_h < 30:
                    raise SafetyError("too low; use land instead")
            else:
                dx, dy = {"forward": (cm, 0), "back": (-cm, 0),
                          "right": (0, cm), "left": (0, -cm)}[direction]
                rad = math.radians(self.heading)
                nx = self.x + dx * math.cos(rad) - dy * math.sin(rad)
                ny = self.y + dx * math.sin(rad) + dy * math.cos(rad)
                if math.hypot(nx, ny) > MAX_RADIUS_CM:
                    raise SafetyError(f"radius cap {MAX_RADIUS_CM} cm from start")
            self._touch()
            self.drone.move(direction, cm) if self.dry_run else getattr(
                self.drone, f"move_{direction}")(cm)
            if direction not in ("up", "down"):
                self.x, self.y = nx, ny
            return self.state()

    def rotate(self, degrees):
        """Positive = clockwise, negative = counter-clockwise."""
        degrees = int(max(-MAX_ROTATE_DEG, min(MAX_ROTATE_DEG, degrees)))
        if degrees == 0:
            return self.state()
        with self._lock:
            self._need_flying()
            self._touch()
            if degrees > 0:
                self.drone.rotate_clockwise(degrees)
            else:
                self.drone.rotate_counter_clockwise(-degrees)
            self.heading += degrees
            return self.state()

    def get_frame(self):
        """Latest camera frame as a JPEG (bytes)."""
        import cv2
        if not hasattr(self, "_reader"):
            self.drone.streamon()
            self._reader = self.drone.get_frame_read()
            time.sleep(2)
        ok, buf = cv2.imencode(".jpg", self._reader.frame)
        if not ok:
            raise SafetyError("could not encode frame")
        return buf.tobytes()

    def close(self):
        self._stop.set()
        try:
            self.land()
        finally:
            self.drone.end()


def _kill_key_listener(t):
    """Type 'q' + Enter (or Ctrl-C) at any time to land immediately."""
    def run():
        while True:
            try:
                line = input()
            except EOFError:
                return
            if line.strip().lower() in ("q", "e"):
                log.warning("kill key: landing")
                t.land()
                if line.strip().lower() == "e":
                    t.emergency_stop()
    threading.Thread(target=run, daemon=True).start()


def demo(t):
    print(t.takeoff())
    time.sleep(2)
    print(t.move("forward", 50))
    print(t.rotate(90))
    print(t.move("forward", 50))
    print(t.land())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="log commands only")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tello = SafeTello(dry_run=args.dry_run)
    print("Kill keys: 'q'+Enter lands, 'e'+Enter lands then cuts motors, Ctrl-C lands.")
    _kill_key_listener(tello)
    try:
        demo(tello)
    except KeyboardInterrupt:
        log.warning("Ctrl-C: landing")
    finally:
        tello.close()
