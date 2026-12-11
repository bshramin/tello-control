"""Full-screen terminal dashboard for voice.py (rich).

Left: live drone telemetry, polled from the MCP server's get_state. Right: a
top-down map of the flight area, what the pilot is doing (ready, listening
with a mic meter, transcribing, thinking, flying a call), and the radio log.
"""
import math
import threading
import time
from collections import deque

from rich.align import Align
from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ACCENT = "bright_cyan"
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
ARROWS = "↑↗→↘↓↙←↖"
MODES = {  # mode: (label, colour)
    "boot": ("STARTING", "yellow"),
    "ready": ("READY", "green"),
    "listening": ("LISTENING", "bright_red"),
    "hearing": ("TRANSCRIBING", "magenta"),
    "thinking": ("THINKING", "bright_blue"),
    "flying": ("EXECUTING", "bright_yellow"),
    "landing": ("EMERGENCY LAND", "bold red"),
}


LOGO = r"""
████████╗███████╗██╗     ██╗      ██████╗
╚══██╔══╝██╔════╝██║     ██║     ██╔═══██╗
   ██║   █████╗  ██║     ██║     ██║   ██║
   ██║   ██╔══╝  ██║     ██║     ██║   ██║
   ██║   ███████╗███████╗███████╗╚██████╔╝
   ╚═╝   ╚══════╝╚══════╝╚══════╝ ╚═════╝
""".strip("\n")
PROPS = ["-", "\\", "|", "/"]


def bar(value, top, width=18, colour="cyan", warn=None):
    frac = 0.0 if not top else max(0.0, min(1.0, value / top))
    n = round(frac * width)
    if warn and warn(value):
        colour = "red"
    return Text("█" * n, style=colour) + Text("░" * (width - n), style="grey30")


class Dashboard:
    def __init__(self, link, live_drone, limits, boot_steps=()):
        self.link, self.live_drone, self.limits = link, live_drone, limits
        # Boot checklist: key -> [label, started, finished]
        self.boot = {k: [label, None, None] for k, label in boot_steps}
        self.boot_t0 = time.time()
        self.state = {}
        self.mode, self.detail, self.level = "boot", "warming up", 0.0
        self.log = deque(maxlen=12)
        self.trail = deque(maxlen=40)
        self.since = time.time()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.live = Live(get_renderable=self.render, screen=True,
                         refresh_per_second=12, redirect_stdout=False)

    # ---- feeding it ----
    def start(self):
        self.live.start()
        threading.Thread(target=self._poll, daemon=True).start()

    def stop(self):
        self._stop.set()
        self.live.stop()

    def _poll(self):
        while not self._stop.wait(0.5):
            if self.link is None or self.mode == "boot":
                continue
            try:
                ok, st = self.link.call("get_state", {})
                if ok and isinstance(st, dict):
                    self.telemetry(st)
            except Exception:
                pass

    def telemetry(self, st):
        with self._lock:
            self.state = st
            p = (st.get("x_cm", 0), st.get("y_cm", 0))
            if not self.trail or self.trail[-1] != p:
                self.trail.append(p)

    def step(self, key):
        """Boot step starts (and the one before it is done)."""
        now = time.time()
        for k, s in self.boot.items():
            if s[1] is not None and s[2] is None:
                s[2] = now
        self.boot[key][1] = now

    def booted(self, link, limits):
        self.step_done()
        self.link, self.limits = link, limits

    def step_done(self):
        for s in self.boot.values():
            if s[1] is not None and s[2] is None:
                s[2] = time.time()

    def status(self, mode, detail=""):
        self.mode, self.detail, self.since = mode, detail, time.time()
        if mode != "listening":
            self.level = 0.0

    def say(self, who, text):
        style = {"you": "bold white", "pilot": f"bold {ACCENT}",
                 "call": "yellow", "error": "bold red", "info": "grey50"}[who]
        tag = {"you": "YOU  ", "pilot": "PILOT", "call": "  ⮑  ",
               "error": "  ✗  ", "info": "  ·  "}[who]
        self.log.append(Text.assemble(
            (time.strftime("%H:%M:%S "), "grey42"), (tag + " ", style), (text, style)))

    def call(self, name, args, outcome):
        if outcome is None:
            self.status("flying", f"{name} {fmt_args(args)}".strip())
            return
        ok, res = outcome
        if ok and isinstance(res, dict):
            self.telemetry(res)
        self.say("call" if ok else "error",
                 f"{name}({fmt_args(args)}) " + ("ok" if ok else str(res)))
        self.status("thinking", "")

    # ---- drawing ----
    def render(self):
        if self.mode == "boot":
            return self._boot_screen()
        root = Layout()
        root.split_column(Layout(self._header(), size=3), Layout(name="body"),
                          Layout(self._footer(), size=1))
        root["body"].split_row(Layout(self._drone(), name="drone", ratio=5),
                               Layout(name="right", ratio=7))
        root["body"]["right"].split_column(
            Layout(name="top", ratio=5), Layout(self._radio(), ratio=5))
        root["body"]["right"]["top"].split_row(
            Layout(self._map(), ratio=6), Layout(self._pilot(), ratio=5))
        return root

    def _boot_screen(self):
        now = time.time()
        tick = int(now * 10)
        logo = Text()
        for i, line in enumerate(LOGO.splitlines()):  # a light sweeping the logo
            for j, ch in enumerate(line):
                hot = abs(j - (tick * 2) % 70) < 4
                logo.append(ch, style="bold white" if hot else f"bold {ACCENT}")
            logo.append("\n")
        prop = (PROPS[tick % 4] * 3, "bright_yellow")
        arm, body = "white", "bold white"
        drone = Text.assemble(  # not markup: a "\" propeller would escape a tag
            prop, "   ", prop, "\n",
            "  ", ("╲", arm), " ", ("▄█▄", body), " ", ("╱", arm), "\n",
            "   ", ("◖███◗", body), "\n",
            "  ", ("╱", arm), " ", ("▀▀▀", body), " ", ("╲", arm), "\n",
            prop, "   ", prop)
        steps = Table.grid(padding=(0, 2))
        steps.add_column(width=2)
        steps.add_column(width=34)
        steps.add_column(justify="right", width=7)
        done = 0
        for label, start, end in self.boot.values():
            if end:
                done += 1
                steps.add_row(Text("✓", style="bold bright_green"),
                              Text(label, style="white"),
                              Text(f"{end - start:.1f}s", style="grey50"))
            elif start:
                steps.add_row(Text(SPIN[tick % len(SPIN)], style=f"bold {ACCENT}"),
                              Text(label, style=f"bold {ACCENT}"),
                              Text(f"{now - start:.1f}s", style=ACCENT))
            else:
                steps.add_row(Text("·", style="grey30"), Text(label, style="grey35"),
                              Text(""))
        total = max(1, len(self.boot))
        width = 46
        filled = int(width * done / total)
        sweep = Text("█" * filled, style=ACCENT)
        if filled < width:  # a pulse running through the unfinished part
            rest = width - filled
            k = tick % rest
            sweep += Text("░" * k, style="grey30") + Text("▓", style="white") + \
                Text("░" * (rest - k - 1), style="grey30")
        where = ("[bold white on red] LIVE DRONE [/]" if self.live_drone
                 else "[bold black on bright_green] DRY RUN [/]")
        body = Group(
            Align.center(logo),
            Align.center(Text.from_markup(
                f"[bold white]G E M M A   P I L O T[/]   {where}")),
            Align.center(Text("local · offline · voice", style="grey50")),
            Text(""),
            Align.center(drone),
            Text(""),
            Align.center(steps),
            Text(""),
            Align.center(sweep + Text(f"  {100 * done // total:3}%", style="bold")),
            Align.center(Text(f"T+{now - self.boot_t0:5.1f}s", style="grey50")),
        )
        return Panel(Align.center(body, vertical="middle"), border_style=ACCENT,
                     title=f"[bold {ACCENT}]PRE-FLIGHT[/]",
                     subtitle="[grey50]warming up the cockpit[/]")

    def _header(self):
        where = ("[bold white on red] LIVE DRONE [/]" if self.live_drone
                 else "[bold black on bright_green] DRY RUN [/]")
        title = Text.from_markup(
            f"[bold {ACCENT}]◢◤ TELLO · GEMMA PILOT ◥◣[/]   {where}   "
            f"[grey50]{time.strftime('%H:%M:%S')}[/]")
        return Panel(Align.center(title), border_style=ACCENT)

    def _footer(self):
        return Text.from_markup(
            " [bold]Space[/]/[bold]Enter[/] talk   [bold]q[/] quit (lands)   "
            "say [bold red]stop[/] · [bold red]land[/] · [bold red]abort[/] "
            "to land instantly", style="grey62")

    def _drone(self):
        st, L = self.state, self.limits
        t = Table.grid(padding=(0, 1))
        t.add_column(style="grey62", justify="right", width=9)
        t.add_column()
        if not st:
            t.add_row("", Text("waiting for telemetry…", style="grey50"))
            return Panel(t, title="[b]DRONE[/]", border_style="grey50")
        flying = st.get("flying")
        t.add_row("STATUS", Text("● AIRBORNE" if flying else "○ GROUNDED",
                                 style="bold bright_green" if flying else "bold grey70"))
        b = st.get("battery", 0)
        t.add_row("BATTERY", bar(b, 100, colour="green", warn=lambda v: v < 30)
                  + Text(f" {b:>3}%", style="bold"))
        h = st.get("height_cm", 0)
        t.add_row("ALTITUDE", bar(h, L["height"], colour="cyan",
                                  warn=lambda v: v > 0.9 * L["height"])
                  + Text(f" {h:>3} cm", style="bold"))
        tof = st.get("tof_cm")
        t.add_row("GROUND", Text(f"{tof} cm below" if tof else "— out of range",
                                 style="white"))
        x, y = st.get("x_cm", 0), st.get("y_cm", 0)
        r = math.hypot(x, y)
        t.add_row("RANGE", bar(r, L["radius"], colour="magenta",
                               warn=lambda v: v > 0.85 * L["radius"])
                  + Text(f" {r:>3.0f} cm", style="bold"))
        t.add_row("POSITION", Text(f"{x:+} fwd  {y:+} right", style="white"))
        hd = st.get("heading_deg", 0)
        t.add_row("HEADING", Text(f"{ARROWS[round(hd / 45) % 8]} {hd:>3}°",
                                  style=f"bold {ACCENT}"))
        t.add_row("ATTITUDE", Text(
            f"pitch {st.get('pitch_deg', 0):+}°  roll {st.get('roll_deg', 0):+}°  "
            f"yaw {st.get('yaw_deg', 0):+}°", style="white"))
        used, top = st.get("steps_used", 0), st.get("steps_max", 40)
        t.add_row("STEPS", bar(used, top, colour="yellow",
                               warn=lambda v: v > 0.85 * top)
                  + Text(f" {used}/{top}", style="bold"))
        if st.get("keep_awake"):
            t.add_row("AWAKE", Text(str(st["keep_awake"]), style="grey62"))
        return Panel(t, title="[b]DRONE[/]", border_style="bright_green" if flying
                     else "grey50", padding=(1, 1))

    def _map(self):
        """Top-down view: forward is up, the circle is the radius limit."""
        st, R = self.state, self.limits["radius"]
        w, h = 29, 13
        grid = [[" "] * w for _ in range(h)]

        def cell(x, y):  # x forward (up), y right
            c = round((y / R) * (w // 2)) + w // 2
            r = h // 2 - round((x / R) * (h // 2))
            return r, c

        for a in range(0, 360, 6):  # limit ring
            r, c = cell(R * math.cos(math.radians(a)), R * math.sin(math.radians(a)))
            if 0 <= r < h and 0 <= c < w:
                grid[r][c] = "·"
        for px, py in list(self.trail)[:-1]:
            r, c = cell(px, py)
            if 0 <= r < h and 0 <= c < w:
                grid[r][c] = "•"
        r0, c0 = cell(0, 0)
        grid[r0][c0] = "+"
        out = Text()
        dr = dc = None
        if st:
            dr, dc = cell(st.get("x_cm", 0), st.get("y_cm", 0))
            dr, dc = min(max(dr, 0), h - 1), min(max(dc, 0), w - 1)
        for i, row in enumerate(grid):
            for j, ch in enumerate(row):
                if (i, j) == (dr, dc):
                    out.append(ARROWS[round(st.get("heading_deg", 0) / 45) % 8],
                               style="bold bright_yellow" if st.get("flying")
                               else "bold grey70")
                elif ch == "+":
                    out.append(ch, style="bold green")
                elif ch == "•":
                    out.append(ch, style="grey50")
                else:
                    out.append(ch, style="grey30")
            out.append("\n")
        return Panel(Align.center(out, vertical="middle"), title="[b]MAP[/] [grey50]"
                     "(top-down, fwd ↑)[/]", border_style="grey42")

    def _pilot(self):
        label, colour = MODES[self.mode]
        spin = SPIN[int(time.time() * 10) % len(SPIN)]
        if self.mode == "ready":
            big = Text(f"● {label}", style=f"bold {colour}")
        elif self.mode == "listening":
            on = int(time.time() * 2) % 2
            big = Text(("◉ " if on else "○ ") + label, style=f"bold {colour}")
        else:
            big = Text(f"{spin} {label}", style=f"bold {colour}")
        parts = [Align.center(big), Text("")]
        if self.mode == "listening":
            n = min(20, int(self.level * 400))
            meter = Text("▕") + Text("▮" * n, style="bright_red") + \
                Text("▯" * (20 - n), style="grey30") + Text("▏")
            parts.append(Align.center(meter))
        if self.detail:
            parts.append(Align.center(Text(self.detail, style="white")))
        elapsed = time.time() - self.since
        if self.mode not in ("ready", "boot"):
            parts.append(Align.center(Text(f"{elapsed:4.1f}s", style="grey50")))
        return Panel(Align.center(Group(*parts), vertical="middle"),
                     title="[b]PILOT[/]", border_style=colour)

    def _radio(self):
        body = Group(*self.log) if self.log else Text(
            "Press Space and say “take off”.", style="grey50")
        return Panel(body, title="[b]RADIO[/]", border_style="grey42",
                     padding=(0, 1))


def fmt_args(args):
    return " ".join(str(v) for _, v in sorted(args.items()))
