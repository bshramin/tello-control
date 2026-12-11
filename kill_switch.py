"""Human override: land the Tello now, whoever is flying it.

1. Signals every running tello_mcp.py, which stops its keepalive, sends the
   command itself, and refuses further flight commands until restarted.
2. Sends the command straight to the drone too, in case the server is hung.

    python kill_switch.py          # land now
    python kill_switch.py --cut    # cut the motors now; the drone falls
"""
import argparse
import os
import signal
import socket
import subprocess

TELLO = ("192.168.10.1", 8889)

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--cut", action="store_true",
                help="send 'emergency' (motors off) instead of 'land'")
cut = ap.parse_args().cut
cmd = b"emergency" if cut else b"land"

# 1. Running MCP servers (python processes only, never e.g. an editor).
pids = subprocess.run(["pgrep", "-f", r"[Pp]ython.* [^ ]*tello_mcp\.py"],
                      capture_output=True, text=True).stdout.split()
for pid in pids:
    os.kill(int(pid), signal.SIGUSR2 if cut else signal.SIGUSR1)
print(f"signalled MCP server pid(s): {', '.join(pids)}" if pids
      else "no MCP server running")

# 2. Straight to the drone. It replies to port 8889 whatever port we send
#    from, so we only see the reply when no server is holding that port.
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(1.5)
try:
    s.bind(("", 8889))
    can_hear = True
except OSError:
    can_hear = False
for attempt in range(3):
    s.sendto(b"command", TELLO)  # make sure the drone is in SDK mode
    s.sendto(cmd, TELLO)
    if not can_hear:
        continue  # can't confirm: send all three for redundancy
    try:
        replies = [s.recvfrom(64)[0].decode(errors="replace").strip()
                   for _ in range(2)]
    except socket.timeout:
        continue
    print(f"sent {cmd.decode()}: drone replied {replies}")
    break
else:
    print(f"sent {cmd.decode()} x3 to the drone" + (
        " (reply goes to the server holding port 8889)" if not can_hear
        else "; no reply: is this Mac on the Tello's Wi-Fi?"))
