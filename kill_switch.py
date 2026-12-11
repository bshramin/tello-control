"""Human override: land the Tello from a second terminal, whoever is flying it.

Works while the MCP server (or any other client) holds the drone, because the
Tello accepts commands from any sender on its network.

    python kill_switch.py          # land now
    python kill_switch.py --cut    # cut the motors now; the drone falls
"""
import argparse
import socket

TELLO = ("192.168.10.1", 8889)

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--cut", action="store_true",
                help="send 'emergency' (motors off) instead of 'land'")
cmd = b"emergency" if ap.parse_args().cut else b"land"

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(1.5)
for attempt in range(1, 4):
    s.sendto(b"command", TELLO)  # make sure the drone is in SDK mode
    s.sendto(cmd, TELLO)
    try:
        replies = [s.recvfrom(64)[0].decode(errors="replace").strip()
                   for _ in range(2)]
    except socket.timeout:
        print(f"attempt {attempt}: no reply, resending {cmd.decode()}")
        continue
    print(f"sent {cmd.decode()}: drone replied {replies}")
    break
else:
    print("no reply from the drone; is this Mac on the Tello's Wi-Fi?")
