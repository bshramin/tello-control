"""Switch a Tello EDU from its own access point to your home Wi-Fi.

Run while your Mac is joined to the Tello's own network (TELLO-XXXXXX):
    python set_wifi.py "MyHomeSSID"          # prompts for the password
    python set_wifi.py "MyHomeSSID" --dry-run

Notes:
- Only the Tello EDU supports this (the `ap` SDK command). The regular Tello
  will reply with an error and stay in access-point mode.
- Tello is 2.4 GHz only. The SSID must be broadcast on 2.4 GHz.
- The drone reboots and joins your router. Find its IP in the router's device
  list, then reserve it there so it never changes.
- To go back to access-point mode: power on, then hold the power button ~5 s
  until the LED blinks yellow.
"""
import argparse
import getpass
import socket
import sys

TELLO_ADDR = ("192.168.10.1", 8889)


def send(sock, msg, timeout=5.0):
    sock.settimeout(timeout)
    try:
        sock.sendto(msg.encode(), TELLO_ADDR)
        data, _ = sock.recvfrom(1024)
        return data.decode(errors="replace").strip()
    except socket.timeout:
        return None
    except OSError as e:
        sys.exit(f"Cannot reach the Tello at {TELLO_ADDR[0]} ({e}).\n"
                 "1. Join your Mac to the TELLO-XXXXXX Wi-Fi (check the Wi-Fi menu right before running).\n"
                 "2. System Settings > Privacy & Security > Local Network: allow your terminal app, then restart it.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ssid", help="home Wi-Fi network name (2.4 GHz)")
    ap.add_argument("--password", help="omit to be prompted (keeps it out of shell history)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be sent")
    args = ap.parse_args()

    password = args.password or getpass.getpass(f"Password for {args.ssid!r}: ")
    if len(password) < 8:
        sys.exit("WPA passwords are at least 8 characters.")

    if args.dry_run:
        print(f"[dry] would send: command, then ap {args.ssid} ******")
        return

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", 9000))

    reply = send(sock, "command")
    if reply != "ok":
        sys.exit(f"No response from the Tello at {TELLO_ADDR[0]} (got {reply!r}). "
                 "Is your Mac joined to the TELLO-XXXXXX network?")

    reply = send(sock, f"ap {args.ssid} {password}")
    if reply is None or reply.lower().startswith("ok"):
        # EDU may reboot before replying
        print("Sent. The drone should reboot and join your Wi-Fi (LED turns yellow, then flashes).")
        print("Next: reconnect your Mac to home Wi-Fi, find the drone's IP in your router,")
        print("and reserve it there.")
    else:
        sys.exit(f"Tello replied {reply!r}. A regular Tello does not support the "
                 "`ap` command; use a Wi-Fi dongle or USB tethering instead.")


if __name__ == "__main__":
    main()
