# tello-control

Safety-wrapped control layer for a DJI/Ryze Tello, built so an LLM (via MCP) can fly it.

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Run
    python tello_control.py --dry-run   # no drone needed
    python tello_control.py --hover-only  # live: take off, hover 5 s, land; move/rotate disabled
    python tello_control.py --calibrate-nudge  # live: measure the sub-20 cm move speed
    python tello_control.py             # join the Tello's Wi-Fi first

Kill keys: `q`+Enter lands, `e`+Enter lands then cuts motors, Ctrl-C lands.
Limits (move size, altitude, radius, steps, battery, watchdog) are constants at the top of `tello_control.py`.

Moves under 20 cm (the SDK's minimum) are flown as a slow, timed velocity pulse ("nudge").
They are approximate, and `NUDGE_CM_PER_S` starts as a guess. Calibrate it once:

    python tello_control.py --calibrate-nudge   # takes off, nudges forward 10 cm, lands

Measure how far it moved and set `NUDGE_CM_PER_S` as the script prints (distance / pulse seconds).
Use `--calibrate-nudge 5` etc. to calibrate at another size; average a few runs.

## Join home Wi-Fi (Tello EDU only)
    python set_wifi.py "YourSSID"   # while on the TELLO-XXXXXX network

Then reserve the drone's IP in your router. Regular Tello: not supported, use a dongle or USB tethering.

## MCP server
`tello_mcp.py` exposes `takeoff`, `land`, `move`, `rotate`, `get_state`, `get_frame` (JPEG image).
All limits stay in `SafeTello`; refusals come back to the model as tool errors. The server
connects on the first tool call, keeps the drone hovering between calls, lands after 30 s
without a flight command, and lands when it exits.

    python tello_mcp.py --dry-run      # fake drone
    python tello_mcp.py --hover-only   # live, move/rotate refused
    python tello_mcp.py                # live

Register with Claude Code (local scope = this project only):

    claude mcp add -s local tello-dry -- "$PWD/.venv/bin/python" "$PWD/tello_mcp.py" --dry-run
    claude mcp add -s local tello -- "$PWD/.venv/bin/python" "$PWD/tello_mcp.py"

Kill switch while the model flies (second terminal, Mac on the Tello's Wi-Fi):

    python kill_switch.py          # land
    python kill_switch.py --cut    # motors off; the drone falls

It signals any running `tello_mcp.py` (which lands and then refuses flight commands until
restarted) and also sends the command straight to the drone in case the server is hung.

## Keeping a grounded drone on
The Tello powers itself off after a few idle minutes. While connected, `SafeTello` (MCP
server and CLI) sends `battery?` every 15 s on the ground; with no controller connected,
run `keep_awake.py`, which also prints battery and temperature:

    python keep_awake.py                   # 30 min max, Ctrl-C to stop
    python keep_awake.py --minutes 60

Both stop once the drone's hottest sensor reaches 85 °C (so it can sleep and cool) or it
stops answering for a minute. A connecting controller stops `keep_awake.py` and takes over
UDP 8889/8890; anything else holding those ports is reported as an error.

## macOS notes
- Homebrew Python runs as `Python.app`: enable **Python** under Privacy & Security → Local Network,
  or every socket fails with "No route to host".
- The Tello sends every reply to the port its first command after power-on came from. If
  something else sends first from a throwaway port (a test script, `nc`), replies vanish while
  ping and the 8890 state stream still work: power-cycle the drone and connect again.
