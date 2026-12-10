# tello-control

Safety-wrapped control layer for a DJI/Ryze Tello, built so an LLM (via MCP) can fly it.

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Run
    python tello_control.py --dry-run   # no drone needed
    python tello_control.py             # join the Tello's Wi-Fi first

Kill keys: `q`+Enter lands, `e`+Enter lands then cuts motors, Ctrl-C lands.
Limits (move size, altitude, radius, steps, battery, watchdog) are constants at the top of `tello_control.py`.

## Join home Wi-Fi (Tello EDU only)
    python set_wifi.py "YourSSID"   # while on the TELLO-XXXXXX network

Then reserve the drone's IP in your router. Regular Tello: not supported, use a dongle or USB tethering.

## Next
MCP server exposing: takeoff, land, move, rotate, get_state, get_frame.
