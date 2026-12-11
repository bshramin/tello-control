"""Keep an idle, grounded Tello from switching itself off.

The Tello powers down after a few minutes without commands. This sends a
harmless query every --interval seconds and shows battery and temperature.
It stops by itself when the drone gets too hot (so it can sleep and cool),
after --minutes, when the drone stops answering, or when the MCP server or
tello_control.py connects: they stop it to take over the drone's ports, and
keep the grounded drone awake themselves with the same limits.

    python keep_awake.py                          # 30 min max, Ctrl-C to stop
    python keep_awake.py --minutes 60 --max-temp 90
"""
import argparse
import signal
import socket
import sys
import time

from tello_control import (AWAKE_MAX_TEMP_C, AWAKE_QUERY_SECONDS, TELLO_IP,
                           check_tello_network)

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--interval", type=float, default=AWAKE_QUERY_SECONDS,
                help="seconds between keepalives (default 15)")
ap.add_argument("--minutes", type=float, default=30,
                help="stop after this long (default 30)")
ap.add_argument("--max-temp", type=int, default=AWAKE_MAX_TEMP_C,
                help="stop when the drone's hottest sensor reaches this, "
                     "deg C (default 90)")
args = ap.parse_args()


def _handover(*_):
    print("stopping: a controller is taking over the drone")
    sys.exit(0)


signal.signal(signal.SIGTERM, _handover)

try:
    check_tello_network()
except ConnectionError as e:
    sys.exit(f"error: {e}")

# The Tello replies to port 8889 and streams state to 8890 on this machine.
cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
state = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    cmd.bind(("", 8889))
    state.bind(("", 8890))
except OSError:
    sys.exit("error: UDP ports 8889/8890 are in use: something (the MCP "
             "server?) is already connected to the drone.")


def _latest(sock, size):
    """Drop queued packets and return the newest one (or wait for one)."""
    pkt = None
    sock.setblocking(False)
    try:
        while True:
            pkt = sock.recv(size)
    except BlockingIOError:
        pass
    sock.settimeout(3)
    return pkt


def ask(query):
    _latest(cmd, 64)  # discard stale replies
    cmd.sendto(query, (TELLO_IP, 8889))
    return cmd.recv(64).decode(errors="replace").strip()


def read_state():
    pkt = _latest(state, 1024) or state.recv(1024)
    fields = pkt.decode(errors="replace").strip().strip(";").split(";")
    return dict(f.split(":", 1) for f in fields if ":" in f)


print(f"Keeping the Tello awake: a query every {args.interval:g} s, for up "
      f"to {args.minutes:g} min, stopping at {args.max_temp} C. Ctrl-C stops.")
start = time.time()
misses = 0
try:
    ask(b"command")  # SDK mode, so the state stream flows
    while True:
        now = time.strftime("%H:%M:%S")
        try:
            battery = ask(b"battery?")
            s = read_state()
            hot = int(s["temph"])
            misses = 0
            print(f"{now}  battery {battery}%  temp {s['templ']}-{hot} C")
            if hot >= args.max_temp:
                print(f"{hot} C reached the {args.max_temp} C limit: stopping "
                      "so the drone can sleep and cool down.")
                break
        except (socket.timeout, KeyError, ValueError):
            misses += 1
            print(f"{now}  no answer from the drone ({misses})")
            if misses * args.interval >= 60:
                print("No answer for a minute: the drone is probably off.")
                break
        if time.time() - start >= args.minutes * 60:
            print(f"{args.minutes:g} min limit reached: stopping.")
            break
        time.sleep(args.interval)
except KeyboardInterrupt:
    print("stopped")
