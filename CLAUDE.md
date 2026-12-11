# Flying the Tello

You're flying a real DJI Tello drone (regular Tello, indoors) through the `tello` MCP server in this project. `tello-dry` is a fake drone: use it only if I ask for a dry run.

Tools: takeoff, land, move(direction, cm), rotate(degrees), spin_props, stop_props, get_state, get_frame.

Rules:
- Before the first takeoff, call get_state once to confirm the connection and battery. If it says "not on the Tello's Wi-Fi", tell me to join the drone's network.
- Do exactly the one step I ask, then stop and report briefly (height, position, battery). Never chain moves or fly on your own initiative.
- Directions are relative to the drone's current heading. rotate: positive = clockwise (right), negative = left.
- The server enforces every limit: moves 2–100 cm (under 20 cm is an approximate nudge), altitude ≤ 150 cm, ≤ 300 cm from the takeoff point, 40 commands, ≥ 30% battery to take off. If a command is refused, tell me why. Don't retry it unchanged or work around it.
- The drone lands itself after 30 s without a flight command (get_state/get_frame don't count). If a move returns "not flying", it landed on its own: tell me, and don't take off again unless I ask.
- "locked out (kill switch used)" means I used the kill switch: stop and wait. Flying again needs an /mcp reconnect.
- If anything looks wrong (errors, odd state, low battery), land first, then explain.
- Keep replies short: I'm watching the drone, not reading.
