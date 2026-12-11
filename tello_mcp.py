"""MCP server that lets an LLM fly a Tello through SafeTello.

Every limit is enforced in SafeTello (tello_control.py); nothing here relaxes
them. The server connects to the drone on the first tool call and lands it on
exit.

    python tello_mcp.py --dry-run      # fake drone, safe anywhere
    python tello_mcp.py --hover-only   # live, but move/rotate are refused
    python tello_mcp.py                # live

Human override while the LLM flies: run kill_switch.py in another terminal.
"""
import argparse
import atexit
import functools
import logging
import signal
import sys
import threading
from typing import Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from tello_control import (MAX_HEIGHT_CM, MAX_MOVE_CM, MAX_RADIUS_CM,
                           MAX_ROTATE_DEG, MAX_SPIN_SECONDS, MAX_STEPS,
                           MIN_BATTERY_TAKEOFF, MIN_MOVE_CM, MIN_NUDGE_CM,
                           WATCHDOG_SECONDS,
                           SafeTello, SafetyError)

log = logging.getLogger("tello.mcp")

INSTRUCTIONS = f"""Flies a real DJI Tello drone indoors.
Talk like a cool pilot on the radio: a few words, never a sentence. This is
a physical drone in flight, so every word is delay. Before a tool call give a
short callout, then call it: "Wheels up." to take off, "Roger." or "Copy."
for a move or turn (don't read the numbers back), "Coming down." to land.
Vary them. No greetings, enthusiasm, or restating the request. After it, a
terse status: "Holding at 80, battery 92." Errors, refusals and warnings go
in plain words, no style. Say more only if asked or something is wrong.
Fly one step per call and check get_state (or get_frame) before the next move.
Safety limits are enforced by the server: moves {MIN_NUDGE_CM}-{MAX_MOVE_CM} cm,
altitude <= {MAX_HEIGHT_CM} cm, <= {MAX_RADIUS_CM} cm from the takeoff point,
{MAX_STEPS} commands per session, >= {MIN_BATTERY_TAKEOFF}% battery to take off.
A refused command returns an error saying why; do not retry it unchanged.
The drone lands itself after {WATCHDOG_SECONDS} s without a flight command.
Land when the task is done or anything looks wrong."""

mcp = MCPServer("tello", instructions=INSTRUCTIONS)

_config = {"dry_run": True, "allow_motion": False}  # set in main()
_tello = None
_tello_lock = threading.Lock()


def _drone():
    """Connect on first use, so the server starts even if the drone is off."""
    global _tello
    with _tello_lock:
        if _tello is None:
            _tello = SafeTello(**_config)
        return _tello


def _tool_errors(fn):
    """Pass refusals and drone errors to the model as readable tool errors."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except SafetyError as e:
            raise ToolError(f"refused: {e}") from e
        except Exception as e:
            log.exception("%s failed", fn.__name__)
            raise ToolError(f"drone error: {e}") from e
    return wrapper


@mcp.tool()
@_tool_errors
def takeoff() -> dict:
    """Take off and hover at about 80 cm. Returns the drone state."""
    return _drone().takeoff()


@mcp.tool()
@_tool_errors
def land() -> dict:
    """Land now. Safe to call at any time. Returns the drone state."""
    return _drone().land()


@mcp.tool(description=(
    f"Fly in a straight line relative to the drone's current heading. "
    f"cm is clamped to {MIN_NUDGE_CM}-{MAX_MOVE_CM}. Under {MIN_MOVE_CM} cm "
    f"it is an approximate nudge (a short timed pulse; expect a few cm of "
    f"error). Returns the drone state."))
@_tool_errors
def move(direction: Literal["forward", "back", "left", "right", "up", "down"],
         cm: int) -> dict:
    return _drone().move(direction, cm)


@mcp.tool(description=(
    f"Turn in place. Positive degrees = clockwise, negative = counter-clockwise; "
    f"clamped to +/-{MAX_ROTATE_DEG}. Returns the drone state."))
@_tool_errors
def rotate(degrees: int) -> dict:
    return _drone().rotate(degrees)


@mcp.tool(description=(
    f"Spin the propellers on the ground without taking off; use for 'power up "
    f"the engines' or 'start the motors'. They keep spinning "
    f"until stop_props (or land), for at most {MAX_SPIN_SECONDS} s. Refused "
    f"while flying. Returns the drone state."))
@_tool_errors
def spin_props() -> dict:
    return _drone().spin_props()


@mcp.tool()
@_tool_errors
def stop_props() -> dict:
    """Stop propellers started with spin_props; use for 'power off the engines'
    or 'stop the motors' on the ground (in flight, use land). Returns the drone
    state."""
    return _drone().stop_props()


@mcp.tool()
@_tool_errors
def get_state() -> dict:
    """Battery; height since takeoff; tof_cm, the downward sensor's distance to
    whatever is directly below (null when out of range); pitch/roll/yaw from
    the IMU; position (x forward / y right of the takeoff point, cm) and
    heading relative to takeoff; steps used; keep_awake, on the ground: "on"
    while the server keeps the drone from powering itself off, or why it
    stopped (too hot, or no answer); props, "spinning" or why spin_props
    stopped."""
    return _drone().state()


@mcp.tool()
@_tool_errors
def get_frame() -> Image:
    """Current view from the drone's forward camera as a JPEG."""
    return Image(data=_drone().get_frame(), format="jpeg")


def _shutdown():
    if _tello is not None:
        log.info("server exiting: landing")
        _tello.close()


def _on_kill_switch(signum, _frame):
    """SIGUSR1 = land, SIGUSR2 = cut motors (sent by kill_switch.py)."""
    cut = signum == signal.SIGUSR2
    log.warning("kill switch: %s", "cutting motors" if cut else "landing")
    if _tello is not None:
        # Off the signal-handling thread; override() never waits for the lock.
        threading.Thread(target=_tello.override, args=(cut,), daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="fake drone; never touches the network")
    ap.add_argument("--hover-only", action="store_true",
                    help="refuse move/rotate (takeoff, hover, land only)")
    args = ap.parse_args()
    # stdout carries the MCP protocol: all logs go to stderr.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(name)s %(message)s")
    _config.update(dry_run=args.dry_run, allow_motion=not args.hover_only)
    atexit.register(_shutdown)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so atexit lands
    signal.signal(signal.SIGUSR1, _on_kill_switch)
    signal.signal(signal.SIGUSR2, _on_kill_switch)
    log.info("tello MCP server starting (dry_run=%s, hover_only=%s)",
             args.dry_run, args.hover_only)
    mcp.run("stdio")


if __name__ == "__main__":
    main()
