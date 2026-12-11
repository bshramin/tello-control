#!/usr/bin/env python
"""Render the README's terminal screenshots (docs/*.svg) from the real
dashboard, fed with real telemetry from the fake drone (no model needed).

    python docs/screenshots.py      # with gemma/requirements.txt installed
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gemma"))

from rich.console import Console  # noqa: E402

import pilot as P  # noqa: E402
from dashboard import Dashboard  # noqa: E402
from voice import limits  # noqa: E402

W, H = 132, 36


def save(renderable, name, title):
    console = Console(width=W, height=H, record=True, force_terminal=True,
                      color_system="truecolor", file=open(os.devnull, "w"))
    console.print(renderable)
    console.save_svg(os.path.join(HERE, name), title=title)
    print("wrote", os.path.join("docs", name))


def boot_screen():
    d = Dashboard(None, False, {"height": 150, "radius": 300}, boot_steps=[
        ("server", "Tello MCP server"),
        ("whisper", "Whisper large-v3-turbo (ears)"),
        ("gemma", "Gemma 4 12B (brain)"),
        ("prompt", "Reading the flight manual"),
        ("mic", "Calibrating the microphone")])
    t = time.time()
    for key, took in (("server", 0.6), ("whisper", 1.9)):
        d.step(key)
        d.boot[key][1] = t
        d.boot[key][2] = t + took
        t += took
    d.step("gemma")
    d.boot["gemma"][1] = time.time() - 3.4
    d.boot_t0 = time.time() - 5.9
    return d._boot_screen()


def cockpit():
    """A short flight on the fake drone; the pilot lines are Gemma's own
    replies from a real run of gemma/pilot.py."""
    link = P.DroneLink(live=False)
    try:
        d = Dashboard(link, False, limits(link.instructions))
        flight = [
            ("take off", "Wheels up.", "takeoff", {}, "Hovering at 80."),
            ("forward 100", "Roger.", "move", {"direction": "forward", "cm": 100},
             "Holding. 100 out."),
            ("turn right 90", "Copy.", "rotate", {"degrees": 90}, "Heading 90."),
            ("forward 80", "Roger.", "move", {"direction": "forward", "cm": 80},
             "Holding. 100 out, 80 right."),
            ("turn left 45", "Copy.", "rotate", {"degrees": -45}, "Heading 45."),
            ("fly up 3 meters", "Copy.", "move", {"direction": "up", "cm": 300},
             "Negative. Altitude cap 150."),
        ]
        for user, callout, name, args, words in flight:
            d.say("you", user)
            d.say("pilot", callout)
            ok, res = link.call(name, args)
            d.call(name, args, (ok, res))
            d.say("pilot", words)
        d.say("you", "how's the battery?")
        ok, st = link.call("get_state", {})
        d.telemetry(st)
        d.say("pilot", f"Battery {st['battery']}.")
        d.status("listening", "speak, then pause")
        d.level = 0.022
        return d.render()
    finally:
        link.close()


if __name__ == "__main__":
    save(cockpit(), "dashboard.svg", "gemma/voice.py --live")
    save(boot_screen(), "boot.svg", "gemma/voice.py (starting up)")
