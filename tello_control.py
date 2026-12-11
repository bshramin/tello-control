"""Safety-wrapped Tello control layer.

All safety limits live here in code. Anything that drives the drone (a manual
demo, an agent loop, an MCP server) must go through SafeTello.

Usage:
    python tello_control.py --dry-run      # log commands, never touch the drone
    python tello_control.py --hover-only   # live: take off, hover 5 s, land; no moves
    python tello_control.py --calibrate-nudge  # live: measure sub-20 cm move speed
    python tello_control.py                # live: connect to the Tello's Wi-Fi first
"""
import argparse
import io
import logging
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import types

log = logging.getLogger("tello")

# ---- Safety limits (edit here, not in prompts) ----
MIN_MOVE_CM = 20          # Tello SDK minimum for move commands
MAX_MOVE_CM = 100         # per single command
# Moves under MIN_MOVE_CM are "nudges": a slow rc pulse, timed from a
# calibrated speed. Approximate (hover itself wobbles by a few cm).
MIN_NUDGE_CM = 2
NUDGE_RC = 15             # stick value (-100..100) used for nudges
NUDGE_CM_PER_S = 15.0     # speed at NUDGE_RC; UNCALIBRATED guess, see README
NUDGE_MAX_SECONDS = 1.5   # one pulse never runs longer, whatever the math says
NUDGE_SETTLE_SECONDS = 0.7  # brake and settle before the next command
MAX_HEIGHT_CM = 150       # altitude cap
MAX_RADIUS_CM = 300       # horizontal distance cap from the takeoff point
MAX_STEPS = 40            # commands per session
MIN_BATTERY_TAKEOFF = 30  # % required to take off
LOW_BATTERY_LAND = 15     # % at which we auto-land
WATCHDOG_SECONDS = 30     # land if no command arrives for this long
MAX_ROTATE_DEG = 180
MAX_HOVER_SECONDS = 10    # hover-only demo length cap
KEEPALIVE_SECONDS = 5     # Tello firmware self-lands after 15 s without a command
AWAKE_QUERY_SECONDS = 15  # on the ground, query this often so the Tello stays on
AWAKE_MAX_TEMP_C = 90     # ...until its hottest sensor reaches this; then let it sleep
AWAKE_GIVE_UP_SECONDS = 60  # ...or until it hasn't answered for this long
MAX_SPIN_SECONDS = 120    # props idling on the ground stop by themselves after this
SPIN_START_SECONDS = 1.0  # how long to hold the motor-start stick combo
SPIN_LIFT_CM = 25         # downward ToF above this while spinning = it lifted
TOF_INVALID_CM = 6000     # Tello reports 6553 when the downward ToF has no reading
TELLO_IP = "192.168.10.1"


def check_tello_network(ip=TELLO_IP):
    """Fail fast, with a fix, if this machine can't reach the Tello's Wi-Fi.

    Returns the local IP used to reach the drone."""
    subnet = ip.rsplit(".", 1)[0] + "."
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        try:
            s.connect((ip, 8889))  # UDP: only picks the route, sends nothing
        except OSError as e:
            raise ConnectionError(f"no route to the Tello at {ip} ({e}). "
                                  "Join the drone's TELLO-... network first.") from e
        local = s.getsockname()[0]
        if not local.startswith(subnet):
            raise ConnectionError(
                f"not on the Tello's Wi-Fi: traffic to {ip} would leave via "
                f"{local}. Join the drone's TELLO-... network first.")
        # Send nothing from here: the Tello sends every reply to the port its
        # first command after power-on came from. This socket's port closes
        # on return, so the controller on 8889 would never hear back.
        return local
    finally:
        s.close()


def _ports_free(ports=(8889, 8890)):
    for port in ports:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind(("", port))
        except OSError:
            return False
        finally:
            s.close()
    return True


def claim_drone_ports(timeout=3.0):
    """Free UDP 8889/8890 (drone replies and state) for djitellopy.

    keep_awake.py holds them only until a controller connects, so stop it;
    anything else holding them is an error."""
    import djitellopy.tello
    if djitellopy.tello.threads_initialized or _ports_free():
        return  # this process already owns them, or nobody does
    found = subprocess.run(["pgrep", "-f", r"[Pp]ython.* [^ ]*keep_awake\.py"],
                           capture_output=True, text=True).stdout.split()
    for pid in found:
        log.info("stopping keep_awake.py (pid %s) to take over the drone", pid)
        os.kill(int(pid), signal.SIGTERM)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _ports_free():
            return
        time.sleep(0.1)
    raise ConnectionError("UDP ports 8889/8890 are in use by another program "
                          "(another controller?); stop it first.")


class SafetyError(Exception):
    pass


class FakeTello:
    """Stand-in used by --dry-run. Same methods, no network."""

    def __init__(self):
        self.height = 0
        self.yaw = 0

    def connect(self): log.info("[dry] connect")
    def get_battery(self): return 100
    def get_height(self): return self.height
    def get_distance_tof(self): return max(10, self.height)  # floor reads ~10
    def get_pitch(self): return 0
    def get_roll(self): return 0
    def get_yaw(self): return self.yaw
    def takeoff(self): self.height = 80; log.info("[dry] takeoff")
    def land(self): self.height = 0; log.info("[dry] land")
    def emergency(self): log.info("[dry] EMERGENCY")
    def end(self): log.info("[dry] end")
    def streamon(self): log.info("[dry] streamon")
    def send_rc_control(self, *v): log.debug("[dry] rc %s", v)
    def send_command_without_return(self, c):
        log.info("[dry] %s", c)
        if c in ("land", "emergency"):
            self.height = 0

    def get_frame_read(self):
        """Placeholder RGB frame, like djitellopy's, so the image path is testable."""
        import numpy as np
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (960, 720), (60, 60, 60))
        ImageDraw.Draw(img).text((60, 330), "DRY RUN - no camera",
                                 fill="white", font_size=64)
        return types.SimpleNamespace(frame=np.asarray(img))

    def move(self, direction, cm): log.info("[dry] move %s %s", direction, cm)
    def rotate_clockwise(self, d):
        log.info("[dry] cw %s", d)
        self.yaw = (self.yaw + d + 180) % 360 - 180

    def rotate_counter_clockwise(self, d):
        log.info("[dry] ccw %s", d)
        self.yaw = (self.yaw - d + 180) % 360 - 180


class SafeTello:
    def __init__(self, dry_run=False, allow_motion=True):
        """allow_motion=False locks the drone to takeoff/hover/land only."""
        self.allow_motion = allow_motion
        self.locked_out = None    # reason string once a human overrides
        if dry_run:
            self.drone = FakeTello()
        else:
            log.info("on the Tello's Wi-Fi as %s", check_tello_network())
            from djitellopy import Tello
            claim_drone_ports()
            self.drone = Tello()
        self.dry_run = dry_run
        self.flying = False
        self.steps = 0
        self.x = self.y = 0.0     # cm from takeoff point (x = forward, y = right)
        self.heading = 0.0        # degrees clockwise from takeoff heading
        self.last_cmd = time.time()
        self._last_keepalive = 0.0
        self._last_awake_query = time.time()
        self._last_awake_answer = time.time()
        self.awake_stopped = None  # why grounded keep-awake stopped, if it has
        self.props = None          # "spinning" or why they stopped
        self._spin_thread = None
        self._spin_stop = threading.Event()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        try:
            self.drone.connect()
        except OSError as e:
            raise ConnectionError(
                f"on the Tello's Wi-Fi but sending to {TELLO_IP} failed: {e}. "
                "On macOS, enable Python under System Settings > Privacy & "
                "Security > Local Network.") from e
        log.info("connected, battery %s%%", self.drone.get_battery())
        threading.Thread(target=self._watchdog, daemon=True).start()

    # ---- internals ----
    def _watchdog(self):
        while not self._stop.wait(1):
            try:
                self._watchdog_tick()
            except Exception:
                # Never let one failed land/keepalive kill the watchdog thread.
                log.exception("watchdog error")

    def _watchdog_tick(self):
        if not self.flying:
            self._keep_awake_tick()
            return
        idle = time.time() - self.last_cmd
        if idle > WATCHDOG_SECONDS:
            log.warning("watchdog: no command for %.0fs, landing", idle)
            self.land()
        elif self.battery() < LOW_BATTERY_LAND:
            log.warning("low battery, landing")
            self.land()
        elif (time.time() - self._last_keepalive > KEEPALIVE_SECONDS
              and self._lock.acquire(blocking=False)):
            # Hover in place between commands (e.g. while an LLM thinks), so our
            # watchdog, not the firmware's 15 s timer, decides when to land.
            # Skipped while another command holds the lock.
            try:
                if self.flying:
                    self.drone.send_rc_control(0, 0, 0, 0)
                    self._last_keepalive = time.time()
            finally:
                self._lock.release()

    def _keep_awake_tick(self):
        """On the ground, query the drone now and then so it doesn't power
        itself off while we're connected (keep_awake.py does this when no
        controller is). Stops for good once the drone gets too hot, so it can
        sleep and cool, or stops answering."""
        now = time.time()
        if (self.dry_run or self.locked_out or self.awake_stopped
                or now - self._last_awake_query < AWAKE_QUERY_SECONDS):
            return
        if not self._lock.acquire(blocking=False):
            return  # a tool call is talking to the drone; try next tick
        try:
            if self.flying:
                return
            self._last_awake_query = now
            hot = self.drone.get_highest_temperature()
            if hot >= AWAKE_MAX_TEMP_C:
                self.awake_stopped = (f"drone reached {hot} C; letting it "
                                      "sleep to cool down")
            else:
                try:
                    self.drone.query_battery()
                    self._last_awake_answer = time.time()
                except Exception as e:
                    log.warning("keep-awake query failed: %s", e)
                if time.time() - self._last_awake_answer >= AWAKE_GIVE_UP_SECONDS:
                    self.awake_stopped = (f"no answer for {AWAKE_GIVE_UP_SECONDS}"
                                          " s; the drone is probably off")
            if self.awake_stopped:
                log.warning("keep-awake stopped: %s", self.awake_stopped)
        finally:
            self._lock.release()

    def _touch(self):
        self.steps += 1
        self.last_cmd = time.time()
        if self.steps > MAX_STEPS:
            self.land()
            raise SafetyError(f"step limit {MAX_STEPS} reached, landed")

    def _need_flying(self):
        if not self.flying:
            raise SafetyError("not flying; call takeoff first")

    def _need_motion(self):
        if not self.allow_motion:
            raise SafetyError("motion disabled (hover-only mode)")

    def _need_not_locked_out(self):
        if self.locked_out:
            raise SafetyError(f"locked out ({self.locked_out}); "
                              "restart to fly again")

    def _flush_replies(self):
        """Drop replies to commands we didn't send. The Tello answers every
        sender on port 8889, so kill_switch.py's replies land in djitellopy's
        queue, which would read them as the replies to our next command."""
        if not self.dry_run:
            self.drone.get_own_udp_object()["responses"].clear()

    # ---- tools ----
    def battery(self):
        return self.drone.get_battery()

    def state(self):
        with self._lock:
            tof = self.drone.get_distance_tof()
            return {
                "flying": self.flying,
                "battery": self.battery(),
                "height_cm": self.drone.get_height(),
                # Downward distance sensor: gap to whatever is directly below
                # (floor, table...). ~10 on the ground; None when out of range.
                "tof_cm": tof if 0 < tof < TOF_INVALID_CM else None,
                "pitch_deg": self.drone.get_pitch(),
                "roll_deg": self.drone.get_roll(),
                "yaw_deg": self.drone.get_yaw(),  # IMU yaw since power-on
                "x_cm": round(self.x), "y_cm": round(self.y),
                "heading_deg": round(self.heading) % 360,
                "steps_used": self.steps, "steps_max": MAX_STEPS,
                "props": self.props,
                # Grounded only: are we stopping the drone from powering off?
                "keep_awake": (None if self.dry_run or self.flying else
                               f"stopped: {self.awake_stopped}"
                               if self.awake_stopped else "on"),
            }

    def takeoff(self):
        self.stop_props()
        with self._lock:
            self._need_not_locked_out()
            if self.flying:
                raise SafetyError("already flying")
            if self.battery() < MIN_BATTERY_TAKEOFF:
                raise SafetyError(f"battery below {MIN_BATTERY_TAKEOFF}%")
            self._touch()
            # Assume airborne from here, so land()/close() always act even if
            # the takeoff reply is lost while the drone is actually in the air.
            self.flying = True
            try:
                self._flush_replies()
                self.drone.takeoff()
            except Exception:
                log.warning("takeoff failed; sending land in case it is airborne")
                try:
                    self.land()
                except Exception:
                    self.flying = False
                raise
            self.x = self.y = 0.0
            self.heading = 0.0
            return self.state()

    def land(self):
        self.stop_props()
        with self._lock:
            self.last_cmd = time.time()
            if self.flying:
                self._flush_replies()
                self.drone.land()
                self.flying = False
            return self.state()

    def override(self, cut=False):
        """Human kill switch: land (or cut motors) now without waiting for a
        running command, then refuse flight commands until restart."""
        self.lockout("kill switch used")
        self.drone.send_command_without_return("emergency" if cut else "land")

    def lockout(self, reason):
        # Treat the drone as down: stops keepalives and the watchdog.
        self.locked_out = reason
        self.flying = False

    def emergency_stop(self):
        """Cuts motors immediately. The drone will fall."""
        self.drone.emergency()
        self.flying = False

    def move(self, direction, cm):
        """direction: forward|back|left|right|up|down; cm clamped to
        MIN_NUDGE_CM..MAX_MOVE_CM. Under MIN_MOVE_CM it is an approximate nudge."""
        direction = direction.lower()
        if direction not in ("forward", "back", "left", "right", "up", "down"):
            raise SafetyError(f"bad direction {direction!r}")
        cm = int(max(MIN_NUDGE_CM, min(MAX_MOVE_CM, cm)))
        with self._lock:
            self._need_not_locked_out()
            self._need_motion()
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
            if cm < MIN_MOVE_CM:
                self._nudge(direction, cm)
            else:
                self._flush_replies()
                self.drone.move(direction, cm) if self.dry_run else getattr(
                    self.drone, f"move_{direction}")(cm)
            if direction not in ("up", "down"):
                self.x, self.y = nx, ny
            return self.state()

    def _nudge(self, direction, cm):
        """Move under MIN_MOVE_CM, which the SDK's move commands reject: a slow
        rc velocity pulse, then stop. Open-loop, so accuracy depends on
        NUDGE_CM_PER_S being calibrated (see --calibrate-nudge). Caller holds
        the lock and has done the safety checks."""
        sx, sy, sz = {"right": (1, 0, 0), "left": (-1, 0, 0),
                      "forward": (0, 1, 0), "back": (0, -1, 0),
                      "up": (0, 0, 1), "down": (0, 0, -1)}[direction]
        seconds = min(cm / NUDGE_CM_PER_S, NUDGE_MAX_SECONDS)
        v = NUDGE_RC
        log.info("nudge %s ~%s cm (%.2f s at rc %d)", direction, cm, seconds, v)
        end = time.time() + seconds
        try:
            # Stream it like a held stick; stop at once if the kill switch fires.
            while time.time() < end and not self.locked_out:
                self.drone.send_rc_control(sx * v, sy * v, sz * v, 0)
                time.sleep(min(0.05, max(0.0, end - time.time())))
        finally:
            for _ in range(3):  # stop; repeated in case a UDP packet is lost
                self.drone.send_rc_control(0, 0, 0, 0)
                time.sleep(0.05)  # djitellopy drops rc sent < 1 ms apart
            self._last_keepalive = time.time()
        time.sleep(NUDGE_SETTLE_SECONDS)

    def rotate(self, degrees):
        """Positive = clockwise, negative = counter-clockwise."""
        degrees = int(max(-MAX_ROTATE_DEG, min(MAX_ROTATE_DEG, degrees)))
        with self._lock:
            self._need_not_locked_out()
            self._need_motion()
            if degrees == 0:
                return self.state()
            self._need_flying()
            self._touch()
            self._flush_replies()
            if degrees > 0:
                self.drone.rotate_clockwise(degrees)
            else:
                self.drone.rotate_counter_clockwise(-degrees)
            self.heading += degrees
            return self.state()

    def spin_props(self):
        """Idle the propellers on the ground until stop_props(). The regular
        Tello has no command for this, so it holds the stick combo that arms
        the motors (both sticks down and inward)."""
        with self._lock:
            self._need_not_locked_out()
            if self.flying:
                raise SafetyError("already flying; props are only spun on the ground")
            if self._spin_thread and self._spin_thread.is_alive():
                raise SafetyError("props are already spinning")
            if self.battery() < LOW_BATTERY_LAND:
                raise SafetyError(f"battery below {LOW_BATTERY_LAND}%")
            if not self.dry_run:
                hot = self.drone.get_highest_temperature()
                if hot >= AWAKE_MAX_TEMP_C:
                    raise SafetyError(f"drone is {hot} C (limit {AWAKE_MAX_TEMP_C}); "
                                      "power it off to cool down")
            self._touch()
            self.props = "spinning"
            self._spin_stop.clear()
            self._spin_thread = threading.Thread(target=self._spin, daemon=True)
            self._spin_thread.start()
            return self.state()

    def stop_props(self):
        """Stop propellers started by spin_props(); does nothing otherwise."""
        thread = self._spin_thread
        if thread:
            self._spin_stop.set()
            thread.join()
        return self.state()

    def _spin(self):
        """Runs until told to stop or a limit trips. Never takes self._lock, so
        stop_props() can wait for it from anywhere."""
        start = time.time()
        reason, lifted = "asked to stop", False
        try:
            while not self._spin_stop.is_set():
                elapsed = time.time() - start
                if self.locked_out:
                    reason = self.locked_out
                elif SPIN_LIFT_CM < self.drone.get_distance_tof() < TOF_INVALID_CM:
                    reason, lifted = "drone lifted off the ground, landed it", True
                elif elapsed > MAX_SPIN_SECONDS:
                    reason = f"{MAX_SPIN_SECONDS} s limit"
                elif self.battery() < LOW_BATTERY_LAND:
                    reason = f"battery below {LOW_BATTERY_LAND}%"
                elif (not self.dry_run
                      and self.drone.get_highest_temperature() >= AWAKE_MAX_TEMP_C):
                    reason = f"drone reached {AWAKE_MAX_TEMP_C} C"
                elif elapsed < SPIN_START_SECONDS:
                    self.drone.send_rc_control(-100, -100, -100, 100)
                else:  # throttle held down, so it stays on the ground
                    self.drone.send_rc_control(0, 0, -100, 0)
                if reason != "asked to stop":
                    break
                self._spin_stop.wait(0.05)
        except Exception as e:
            log.exception("prop spin failed")
            reason = f"error: {e}"
        finally:
            self.drone.send_rc_control(0, 0, 0, 0)
            if lifted:  # land rather than drop it
                self.drone.send_command_without_return("land")
            else:
                for _ in range(3):  # repeated in case a UDP packet is lost
                    self.drone.emergency()  # on the ground: just stops motors
                    time.sleep(0.05)
            self.props = f"stopped: {reason}"
            log.info("props %s", self.props)

    def get_frame(self):
        """Latest camera frame as a JPEG (bytes)."""
        # Pillow, not OpenCV: cv2 and PyAV (djitellopy's decoder) each bundle
        # FFmpeg, and loading both in one process is crash-prone on macOS.
        from PIL import Image
        with self._lock:
            if not hasattr(self, "_reader"):
                self._flush_replies()
                self.drone.streamon()
                self._reader = self.drone.get_frame_read()
                if not self.dry_run:
                    time.sleep(2)  # let the decoder get a first frame
        buf = io.BytesIO()
        Image.fromarray(self._reader.frame).save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def close(self):
        self._stop.set()
        try:
            self.land()
        finally:
            self._flush_replies()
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


def hover_demo(t, seconds):
    print(t.takeoff())
    time.sleep(seconds)
    print(t.land())


def calibrate_nudge(t, cm):
    """Fly one real nudge of `cm` so you can measure NUDGE_CM_PER_S at the
    size nudges are actually used (short pulses are mostly accel/braking)."""
    if not MIN_NUDGE_CM <= cm < MIN_MOVE_CM:
        raise SafetyError(f"calibrate with {MIN_NUDGE_CM}-{MIN_MOVE_CM - 1} cm")
    seconds = min(NUDGE_MAX_SECONDS, cm / NUDGE_CM_PER_S)
    print(t.takeoff())
    print("Hovering 6 s: note the drone's position over the floor.")
    time.sleep(6)
    t.move("forward", cm)  # same path and checks as any nudge
    print(f"Asked for {cm} cm: pulsed forward {seconds:.2f} s at rc {NUDGE_RC}. "
          "Note the new position; landing in 6 s.")
    time.sleep(6)
    print(t.land())
    print(f"Set NUDGE_CM_PER_S = <distance moved in cm> / {seconds:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="log commands only")
    ap.add_argument("--hover-only", nargs="?", const=5.0, type=float,
                    metavar="SECONDS",
                    help=f"take off, hover SECONDS (default 5, max "
                         f"{MAX_HOVER_SECONDS}), land; move/rotate disabled")
    ap.add_argument("--calibrate-nudge", nargs="?", const=10, type=int,
                    metavar="CM",
                    help="take off, nudge forward CM (default 10, under 20), "
                         "land; measure the distance to set NUDGE_CM_PER_S")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    hover = args.hover_only is not None
    try:
        tello = SafeTello(dry_run=args.dry_run, allow_motion=not hover)
    except ConnectionError as e:
        sys.exit(f"error: {e}")
    print("Kill keys: 'q'+Enter lands, 'e'+Enter lands then cuts motors, Ctrl-C lands.")
    _kill_key_listener(tello)
    try:
        if hover:
            hover_demo(tello, max(1.0, min(MAX_HOVER_SECONDS, args.hover_only)))
        elif args.calibrate_nudge is not None:
            calibrate_nudge(tello, args.calibrate_nudge)
        else:
            demo(tello)
    except KeyboardInterrupt:
        log.warning("Ctrl-C: landing")
    finally:
        tello.close()
