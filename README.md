# tello-control

Let an AI fly a real DJI Tello, safely: a safety-wrapped control layer, an
[MCP](https://modelcontextprotocol.io) server any model can drive, and a fully
local voice pilot that runs Gemma 4 and Whisper on your laptop, with no
internet needed.

![The local voice pilot's cockpit view](docs/dashboard.svg)

- **Safety first.** Every command goes through `SafeTello`. It enforces altitude, range,
  step and battery limits, lands itself if commands stop, and gives you a kill switch.
  The model can't relax any of it.
- **Any model.** `tello_mcp.py` is a standard MCP server (stdio). Plug it into Claude Code,
  Claude Desktop, OpenAI's Codex CLI or Agents SDK, or any other MCP client.
- **Or no cloud at all.** `gemma/` flies the drone with a local Gemma 4 12B through the
  same MCP server, by voice, with a full-screen terminal cockpit.
- **Try it without a drone.** Everything has a dry-run mode with a simulated drone.

> [!WARNING]
> This flies a real aircraft. Fly indoors in an open space, away from people and pets,
> with a kill switch ready (see [Safety](#safety)). Use it at your own risk: see the
> [disclaimer](#disclaimer).

## Contents
- [Quick start](#quick-start)
- [Connect your model](#connect-your-model)
- [Local voice pilot (Gemma 4 + Whisper)](#local-voice-pilot-gemma-4--whisper)
- [Safety](#safety)
- [Networking](#networking)
- [Other tools](#other-tools)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Disclaimer](#disclaimer) · [License](#license)

## Quick start
Needs Python 3.10+ (tested on 3.13). The drone parts work on any OS; the local pilot
needs an Apple Silicon Mac.

```bash
git clone https://github.com/bshramin/tello-control.git && cd tello-control
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python tello_control.py --dry-run     # simulated drone, no hardware
```

With a drone: power it on, join its `TELLO-XXXXXX` Wi-Fi, then:

```bash
.venv/bin/python tello_control.py --hover-only  # take off, hover 5 s, land
```

## Connect your model
The MCP server exposes eight tools: `takeoff`, `land`, `move(direction, cm)`,
`rotate(degrees)`, `spin_props` / `stop_props` (idle the propellers on the
ground, 2 minutes at most), `get_state` and `get_frame` (a camera JPEG). It also sends
instructions that tell the model how to fly: one step at a time, and short pilot-style
callouts ("Wheels up.", "Roger.").

```bash
.venv/bin/python tello_mcp.py --dry-run     # simulated drone: start here
.venv/bin/python tello_mcp.py --hover-only  # real drone, move/rotate refused
.venv/bin/python tello_mcp.py               # real drone
```

Clients start the server themselves. Use absolute paths below (`$PWD` = this repo).

**Claude Code**
```bash
claude mcp add -s local tello-dry -- "$PWD/.venv/bin/python" "$PWD/tello_mcp.py" --dry-run
claude mcp add -s local tello     -- "$PWD/.venv/bin/python" "$PWD/tello_mcp.py"
```
[`CLAUDE.md`](CLAUDE.md) gives Claude extra house rules for flying: one step per request,
a short report after each, land if anything looks wrong.

**Claude Desktop** (`~/Library/Application Support/Claude/claude_desktop_config.json`).
Cursor, Gemini CLI and most other MCP clients use the same JSON shape:
```json
{
  "mcpServers": {
    "tello": {
      "command": "/path/to/tello-control/.venv/bin/python",
      "args": ["/path/to/tello-control/tello_mcp.py", "--dry-run"]
    }
  }
}
```

**OpenAI Codex CLI** (`~/.codex/config.toml`)
```toml
[mcp_servers.tello]
command = "/path/to/tello-control/.venv/bin/python"
args = ["/path/to/tello-control/tello_mcp.py", "--dry-run"]
```

**OpenAI Agents SDK** (`pip install openai-agents`)
```python
import asyncio
from agents import Agent, Runner
from agents.mcp import MCPServerStdio

async def main():
    async with MCPServerStdio(
        params={"command": ".venv/bin/python", "args": ["tello_mcp.py", "--dry-run"]},
        client_session_timeout_seconds=60,  # a takeoff takes several seconds
    ) as tello:
        pilot = Agent(name="Pilot", mcp_servers=[tello],
                      instructions="You fly a Tello. One tool call per step; land when done.")
        result = await Runner.run(pilot, "Take off, go forward 50 cm, then land.")
        print(result.final_output)

asyncio.run(main())
```

Drop `--dry-run` to fly the real drone. Cloud models also need internet while the Mac is
on the drone's Wi-Fi: see [Networking](#networking).

## Local voice pilot (Gemma 4 + Whisper)
`gemma/` flies the drone with **Gemma 4 12B** (4-bit, [MLX](https://github.com/ml-explore/mlx))
and **Whisper large-v3-turbo**, both on the laptop. You talk; it flies and answers in short
radio callouts through macOS `say`. It's an ordinary MCP client of the same server, so all
the limits still apply.

![Pre-flight screen while the models load](docs/boot.svg)

**Setup** (Apple Silicon Mac; tested on an M3 Pro with 36 GB). The first run downloads about
8 GB of models (Gemma 7 GB, Whisper 1.6 GB). After that it never touches the network.
```bash
python3 -m venv .venv-gemma && .venv-gemma/bin/pip install -r gemma/requirements.txt
```
Optional: copy `gemma/pilot.env.example` to `gemma/pilot.env` to keep models somewhere
other than `~/.cache/huggingface`.

**Fly**
```bash
.venv-gemma/bin/python gemma/voice.py             # talk, simulated drone
.venv-gemma/bin/python gemma/voice.py --live      # talk, real drone
.venv-gemma/bin/python gemma/pilot.py             # type instead of talking
```
Press **Space**, say a command ("take off", "forward 50", "turn left 90", "how's the
battery?"), then pause. **"Stop"**, **"land"** and **"abort"** skip the model and land
immediately. Use a headset or AirPods mic: the MacBook mic hears the propellers about as
loudly as you. The first run asks for microphone access for your terminal.

**How it works**
- **[`pilot.py`](gemma/pilot.py)**: the MCP client and Gemma's tool loop.
  - The system prompt is the server's own instructions, plus a few lines and a short example
    flight. The base model copies the example's callout style but ignores it as a written rule.
  - The conversation only ever grows, so each turn feeds just the new tokens to the KV
    cache. A command takes about 1 s after the first.
- **[`voice.py`](gemma/voice.py)**: push-to-talk, Whisper (about 0.65 s per command) and spoken
  replies. **[`dashboard.py`](gemma/dashboard.py)** draws the cockpit: telemetry, a top-down
  map of the flight, the pilot's state and a radio log.

**How well it flies.** [`eval.py`](gemma/eval.py) scores 37 turns against the simulated
drone: commands, vague amounts, questions, multi-step requests, refusals, emergencies,
chit-chat and follow-ups. Base Gemma 4 12B, no fine-tuning:

| | Rules only | Server prompt + example flight |
|---|---|---|
| Turns passed | 23 / 37 | **30 / 37** |
| Speaks after a command | 0 / 27 | **26 / 26** (median 3 words) |
| Questions · multi-step · chit-chat | 0/3 · 1/3 · 1/4 | 3/3 · 3/3 · 4/4 |

Known misses: "bring it down" descends instead of landing, and "turn left" turns 30°
instead of 90°. Say "land" to land.

**Fine-tuning (experimental).** [`make_data.py`](gemma/make_data.py) scripts about 2,000
pilot conversations against the simulated drone. Tool results are real, and the eval's
phrasings are held out. [`train.py`](gemma/train.py) runs LoRA on them with `mlx_lm.lora`,
using exactly the token layout the pilot sees at run time. The pipeline works, but a 12B run
is slow (about 25 s a step on an M3 Pro), and no tuned adapter has been evaluated yet.
`voice.py` picks up `gemma/adapters/tello-v1` automatically if it exists (`--base` skips it).

Other Gemma 4 MLX builds should work with `--model`. Other model families need their
tool-call format added to `pilot.py`.

## Safety
`SafeTello` ([`tello_control.py`](tello_control.py)) is the only path to the drone, and every
limit is a constant at the top of that file:

| Limit | Value |
|---|---|
| Move size | 2–100 cm (under 20 cm is an approximate "nudge") |
| Altitude | ≤ 150 cm |
| Distance from takeoff point | ≤ 300 cm |
| Commands per session | 40 |
| Battery to take off / auto-land below | 30% / 15% |
| No flight command for | 30 s → lands |

Refused commands come back to the model as errors that say why. Between commands the server
keeps the drone hovering in place, so a slow model doesn't trip the firmware's own 15 s
timeout.

**Kill switch**, from a second terminal while a model flies:
```bash
.venv/bin/python kill_switch.py        # land now
.venv/bin/python kill_switch.py --cut  # stop the motors: the drone falls
```
It signals the running MCP server, which lands and then refuses flight commands until it's
restarted. It also sends the command straight to the drone, in case the server is hung.

## Networking
The regular Tello is its own Wi-Fi access point and has no internet, so your computer must
join its network.
- **Local pilot:** nothing else needed. Everything runs offline.
- **Cloud models** (Claude, OpenAI…): you need internet through a second interface while
  Wi-Fi is on the drone, such as USB tethering from a phone or Ethernet. On macOS, put that
  interface above Wi-Fi in the service order (System Settings → Network → ⋯ → Set Service
  Order). The drone's subnet (192.168.10.x) still goes over Wi-Fi.
- **Tello EDU** can join your home Wi-Fi instead: `python set_wifi.py "YourSSID"` while on its
  network. The regular Tello can't.

## Other tools
```bash
python tello_control.py --dry-run           # scripted demo, simulated
python tello_control.py --calibrate-nudge   # measure the speed of sub-20 cm moves
python keep_awake.py                        # stop a grounded drone from switching off
```
- **Nudges:** moves under 20 cm (below the SDK's minimum) are flown as a slow, timed velocity
  pulse. Calibrate once with `--calibrate-nudge`, then set `NUDGE_CM_PER_S` as it prints.
- **Keep awake:** the Tello powers off after a few idle minutes. While connected and on the
  ground, the server sends `battery?` every 15 s. Run `keep_awake.py` when nothing else is
  connected. Both stop at 90 °C so the drone can cool, and a connecting controller takes over
  from `keep_awake.py`.

## Troubleshooting
- **"not on the Tello's Wi-Fi"**: join the drone's `TELLO-XXXXXX` network.
- **macOS, "No route to host" while ping works**: Homebrew Python runs as `Python.app`, which
  needs its own Local Network permission (System Settings → Privacy & Security → Local
  Network).
- **The drone answers ping but never replies to commands**: the Tello sends every reply to the
  port its first command after power-on came from. If a test script or `nc` sent first,
  replies go nowhere. Power-cycle the drone and connect again.
- **"UDP ports 8889/8890 are in use"**: only one controller can talk to the drone at a time.
  Close the other one, such as another MCP client's server.
- **Voice pilot keeps "hearing nothing"**: check the terminal's microphone permission, and tap
  Space instead of holding it.

## Project layout
```
tello_control.py   SafeTello: the limits, watchdog, keepalives, simulated drone, CLI
tello_mcp.py       the MCP server (stdio)
kill_switch.py     land or cut motors from another terminal
keep_awake.py      keep a grounded drone from switching off
set_wifi.py        put a Tello EDU on your home Wi-Fi
CLAUDE.md          house rules for Claude Code when it flies
gemma/             the local pilot: pilot.py, voice.py, dashboard.py, eval.py,
                   make_data.py, train.py, results/ (eval runs)
docs/              screenshots (regenerate with docs/screenshots.py)
```

## Disclaimer
This is a hobby project, provided as is, with no warranty of any kind. It controls a
physical aircraft, guided by AI models that can misunderstand you or act unpredictably.
Its safety limits reduce risk but don't remove it: they can fail, and so can the drone,
its battery, its firmware and your network.

By using this software you accept full responsibility for how you use it and for what
happens as a result, including injury, damage to property, loss of or damage to your
drone, and breaking any law. The authors and contributors are not liable for any of it.
You are responsible for following the drone laws where you fly and the manufacturer's
safety instructions.

Not affiliated with, endorsed by, or supported by DJI, Ryze Tech, Google, Anthropic or
OpenAI. Their names are used only to describe what this software works with.

## License
[MIT](LICENSE)
