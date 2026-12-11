#!/usr/bin/env python
"""Fly the Tello with a local Gemma 4 (MLX) through the tello MCP server.

Gemma reads the server's tools and instructions, like any MCP client. Every
limit stays in the server (SafeTello); this only turns words into tool calls.
Run it with the Python that has gemma/requirements.txt installed:

    python gemma/pilot.py                      # fake drone (tello_mcp.py --dry-run)
    python gemma/pilot.py -c "take off" -c "up 30" -c land   # scripted
    python gemma/pilot.py --live               # the real drone
    python gemma/pilot.py --adapter-path gemma/adapters/tello-v1

In the prompt: 'r' resets the conversation, 'q' quits (the server lands).
"""
import argparse
import asyncio
import json
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ADAPTERS = os.path.join(HERE, "adapters")


def load_env(path=os.path.join(HERE, "pilot.env")):
    """Optional KEY=VALUE settings (e.g. HF_HOME=~/models/hf), git-ignored.
    Real environment variables win."""
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), os.path.expanduser(v.strip()))


load_env()


def offline_if_cached(*repos):
    """Once every model is downloaded, never touch the network: the Mac is on
    the drone's Wi-Fi, which has no internet. Call before loading models."""
    home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    snaps = [os.path.join(home, "hub", "models--" + r.replace("/", "--"), "snapshots")
             for r in repos]
    if all(os.path.isdir(s) and os.listdir(s) for s in snaps):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


# The drone server runs in this repo's venv if there is one, else in ours.
_venv = os.path.join(REPO, ".venv", "bin", "python")
SERVER_PYTHON = _venv if os.path.exists(_venv) else sys.executable
SERVER = os.path.join(REPO, "tello_mcp.py")
MODEL = "mlx-community/gemma-4-12B-it-4bit"
SKIP_TOOLS = {"get_frame"}  # returns an image; this text-only pilot can't see it

# The system prompt is the MCP server's own instructions plus these few lines.
PILOT_RULES = """Do only what the user asks, one call per step, in order; never take off
unless asked. rotate: positive turns right, negative left. "A bit" is 20 cm;
no distance given is 30 cm.
The conversation opens with an earlier flight showing the style. The drone is
on the ground now."""

# Gemma 4's tool-call syntax:
#   <|tool_call>call:NAME{key:<|"|>string<|"|>,num:3}<tool_call|>
CALL_RE = re.compile(r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", re.DOTALL)
ARG_RE = re.compile(r'(\w+):(?:<\|"\|>(.*?)<\|"\|>|([^,}]+))', re.DOTALL)
Q = '<|"|>'


def parse_value(raw):
    raw = raw.strip()
    if raw in ("true", "false"):
        return raw == "true"
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def parse_calls(text):
    calls = []
    for name, body in CALL_RE.findall(text):
        args = {}
        for key, s, other in ARG_RE.findall(body):
            args[key] = s if s or not other else parse_value(other)
        calls.append({"name": name, "args": args})
    return calls


def fmt_value(v):
    """Mirror of the chat template's format_argument (escape_keys=False)."""
    if isinstance(v, str):
        return Q + v + Q
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{fmt_value(v[k])}" for k in sorted(v)) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(fmt_value(x) for x in v) + "]"
    return str(v)  # numbers; None renders as None, like Jinja


def fmt_call(name, args):
    """A tool call as the chat template writes it (keys sorted)."""
    body = ",".join(f"{k}:{fmt_value(args[k])}" for k in sorted(args))
    return f"<|tool_call>call:{name}{{{body}}}<tool_call|>"


def tool_response_block(name, response):
    """Mirror of the chat template's format_tool_response_block."""
    if isinstance(response, dict):
        body = ",".join(f"{k}:{fmt_value(response[k])}" for k in sorted(response))
    else:
        body = "value:" + fmt_value(response)
    return f"<|tool_response>response:{name}{{{body}}}<tool_response|>"


def user_turn(text):
    # An empty thought block: Gemma 4's way of answering without thinking first.
    return (f"<|turn>user\n{text.strip()}<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>")


def tool_schemas(tools):
    def clean(schema):  # drop pydantic's titles: noise for the model
        if isinstance(schema, dict):
            return {k: clean(v) for k, v in schema.items() if k != "title"}
        return schema
    return [{"type": "function", "function": {
        "name": t.name, "description": (t.description or "").strip(),
        "parameters": clean(t.input_schema)}}
        for t in tools if t.name not in SKIP_TOOLS]


def _state(**kw):
    s = {"flying": True, "battery": 100, "height_cm": 80, "tof_cm": 80,
         "pitch_deg": 0, "roll_deg": 0, "yaw_deg": 0, "x_cm": 0, "y_cm": 0,
         "heading_deg": 0, "steps_used": 1, "steps_max": 40, "keep_awake": None}
    s.update(kw)
    return s


# A short earlier flight, put at the start of every conversation: the base
# model ignores "talk like a pilot" as a rule but copies an example. It ends
# on the ground, like the real drone at the start.
# Each turn: (user, callout, [(tool, args, result), ...], closing words).
# A result that is a string is the server's refusal.
STYLE_EXAMPLE = [
    ("hi", "", [], "Standing by."),
    ("take off", "Wheels up.", [("takeoff", {}, _state())], "Hovering at 80."),
    ("forward 50", "Roger.", [("move", {"direction": "forward", "cm": 50},
                               _state(x_cm=50, steps_used=2))], "Holding. 50 out."),
    ("turn right 90 then up 20", "Copy.", [
        ("rotate", {"degrees": 90},
         _state(x_cm=50, heading_deg=90, yaw_deg=90, steps_used=3)),
        ("move", {"direction": "up", "cm": 20},
         _state(x_cm=50, heading_deg=90, yaw_deg=90, height_cm=100, tof_cm=100,
                steps_used=4))], "Heading 90, at 100."),
    ("battery?", "", [("get_state", {}, _state(
        x_cm=50, heading_deg=90, yaw_deg=90, height_cm=100, steps_used=4))],
     "Battery 100."),
    ("go up 2 meters", "Copy.", [("move", {"direction": "up", "cm": 200},
                                  "refused: altitude cap 150 cm")],
     "Negative, altitude cap is 150."),
    ("land", "Coming down.", [("land", {}, _state(
        flying=False, height_cm=0, tof_cm=10, x_cm=50, heading_deg=90, yaw_deg=90,
        steps_used=5))], "Down. Battery 100."),
]


def style_example():
    text = ""
    for user, callout, calls, words in STYLE_EXAMPLE:
        text += ("\n" if text else "") + user_turn(user) + callout
        for name, args, result in calls:
            ok = isinstance(result, dict)
            text += fmt_call(name, args) + tool_response_block(
                name, result if ok else {"error": result})
        text += words + "<turn|>"
    return text


def system_prompt(instructions):
    """The MCP server's instructions, plus the few pilot notes above."""
    return instructions.strip() + "\n\n" + PILOT_RULES


class DroneLink:
    """The MCP client, on its own thread and event loop, so the model can keep
    the main thread (MLX streams are per thread)."""

    def __init__(self, live=False):
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client
        args = [SERVER] + ([] if live else ["--dry-run"])
        self._params = StdioServerParameters(command=SERVER_PYTHON, args=args)
        self._session_cls, self._client = ClientSession, stdio_client
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._done = None
        self._error = None
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        asyncio.run_coroutine_threadsafe(self._run(), self._loop)
        self._ready.wait()
        if self._error:
            raise self._error

    async def _run(self):
        try:
            with open(os.devnull, "w") as quiet:
                async with self._client(self._params, errlog=quiet) as (r, w):
                    async with self._session_cls(r, w) as s:
                        init = await s.initialize()
                        self.instructions = init.instructions or ""
                        self.tools = (await s.list_tools()).tools
                        self.session = s
                        self._done = asyncio.Event()
                        self._ready.set()
                        await self._done.wait()  # hold the session open
        except Exception as e:
            self._error = e
            self._ready.set()

    def call(self, name, args):
        """Returns (ok, result): result is the tool's JSON or its error text."""
        fut = asyncio.run_coroutine_threadsafe(
            self.session.call_tool(name, args), self._loop)
        res = fut.result(timeout=60)
        text = "".join(getattr(c, "text", "") for c in res.content)
        if res.is_error:
            return False, re.sub(r"^Error executing tool \w+: ", "", text)
        try:
            return True, json.loads(text)
        except ValueError:
            return True, text

    def close(self):
        if self._done:
            self._loop.call_soon_threadsafe(self._done.set)
            time.sleep(0.5)  # let the server land and exit


class Pilot:
    """Gemma plus a running transcript. The transcript only ever grows, so the
    KV cache always holds a prefix of it and each turn feeds only new tokens."""

    def __init__(self, link, model=MODEL, adapter_path=None, temp=0.0,
                 max_tokens=160, max_calls=6, loaded=None, examples=True):
        self.examples = examples
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler
        self.link = link
        if loaded:
            self.model, self.tok = loaded
        else:
            self.model, self.tok = load(model, adapter_path=adapter_path)
        ids = self.tok.convert_tokens_to_ids
        # Stop after a turn, or after a tool call (the model then waits for
        # the response). <eos> too, in case.
        self.stop_ids = {ids("<turn|>"), ids("<|tool_response>"), ids("<eos>")}
        # With a system prompt, greedy Gemma 4 loops on empty thought blocks
        # (<|channel>thought\n<channel|>) forever, so it may not open one.
        # The bare word "thought" is how it leaks thinking into text when it can't
        # open a thought block, so that goes too.
        self._ban_ids = [ids("<|channel>"), ids("<channel|>"),
                         *self.tok.encode("thought", add_special_tokens=False)[:1]]
        self._banned = None  # vocab-sized mask, built from the first logits
        self.sampler = make_sampler(temp=temp, top_p=0.95, top_k=64)
        self.max_tokens, self.max_calls = max_tokens, max_calls
        self.tools = {t.name for t in link.tools} - SKIP_TOOLS
        self.system = system_prompt(link.instructions)
        self.reset()

    def reset(self):
        from mlx_lm.models.cache import make_prompt_cache
        self.cache = make_prompt_cache(self.model)
        self.fed = []  # tokens the cache has seen, in order
        self.transcript = self.tok.apply_chat_template(
            [{"role": "system", "content": self.system}],
            tools=tool_schemas(self.link.tools), tokenize=False,
            add_generation_prompt=False, enable_thinking=False)
        self.pending = list(self.tok.encode(self.transcript, add_special_tokens=False))
        if self.examples:
            self._append(style_example())

    def _append(self, text):
        self.transcript += text
        self.pending += self.tok.encode(text, add_special_tokens=False)

    def _prefill(self):
        """Run the pending tokens through the model; returns the last logits."""
        import mlx.core as mx
        logits = None
        for i in range(0, len(self.pending), 512):  # in chunks
            logits = self.model(mx.array(self.pending[i:i + 512])[None],
                                cache=self.cache)
        logits = logits[:, -1, :]
        mx.eval(logits)
        self.fed += self.pending
        self.pending = []
        return logits

    def warm(self):
        """Read the system prompt now, so the first command is quick."""
        if len(self.pending) > 1:
            keep = self.pending[-1:]  # generation needs one token to start from
            self.pending = self.pending[:-1]
            self._prefill()
            self.pending = keep

    def record(self, user_text, name, args, callout, ok, result, words):
        """Add a turn handled outside the model (voice.py's emergency land),
        so the model knows it happened."""
        sep = "\n" if self.transcript.endswith("<turn|>") else ""
        block = tool_response_block(name, result if ok else {"error": result})
        self._append(sep + user_turn(user_text) + callout + fmt_call(name, args)
                     + block + words + "<turn|>")

    def _generate(self):
        """Feed the pending tokens, then sample until a stop token.

        A plain loop rather than mlx-lm's stream_generate: that one runs the
        model one token ahead, leaving a stray token in the KV cache after the
        stop, which would corrupt the next turn. Here the cache holds exactly
        self.fed, and the stop token waits in self.pending."""
        import mlx.core as mx
        tic = time.perf_counter()
        n_prompt = len(self.pending)
        logits = self._prefill()
        prefill_s = time.perf_counter() - tic
        if self._banned is None:
            vocab = mx.arange(logits.shape[-1])[:, None]
            self._banned = (vocab == mx.array(self._ban_ids)[None]).any(axis=1)
        tokens, stop = [], None
        while len(tokens) < self.max_tokens:
            logits = mx.where(self._banned, -mx.inf, logits)
            tid = self.sampler(logits - mx.logsumexp(logits, keepdims=True)).item()
            if tid in self.stop_ids:
                stop = tid
                break
            tokens.append(tid)
            logits = self.model(mx.array([[tid]]), cache=self.cache)[:, -1, :]
        self.fed += tokens
        out = self.tok.decode(tokens)
        if stop is not None:
            out += self.tok.decode([stop])
            self.pending = [stop]
        self.transcript += out
        if stop is None and "<|tool_call>" not in out:
            self._append("<turn|>")  # ran out of tokens: close the turn
        gen_s = time.perf_counter() - tic - prefill_s
        return out, {"prompt_tokens": n_prompt, "prefill_s": prefill_s,
                     "tokens": len(tokens), "gen_s": gen_s,
                     "total_s": prefill_s + gen_s}

    def ask(self, text, on_say=None, on_call=None):
        """One user turn. Returns {"say": [...], "calls": [...], "stats": [...]}.
        on_say(text) is called with each bit of speech as soon as it's known;
        on_call(name, args, None) before a tool runs, (name, args, (ok, result))
        after."""
        sep = "\n" if self.transcript.endswith("<turn|>") else ""
        self._append(sep + user_turn(text))
        said, calls, stats = [], [], []
        say = on_say or (lambda s: None)
        while True:
            out, st = self._generate()
            stats.append(st)
            spoken = out.split("<|tool_call>")[0]
            spoken = re.sub(r"<[^>]*\|>|<\|[^>]*>", "", spoken).strip()
            if spoken:
                said.append(spoken)
                say(spoken)
            found = parse_calls(out)
            if not found:
                return {"say": said, "calls": calls, "stats": stats}
            if not out.endswith("<|tool_response>"):
                self._append("<|tool_response>")  # model stopped some other way
            for i, c in enumerate(found):
                if len(calls) >= self.max_calls:
                    ok, res = False, "too many tool calls in one turn; stopped"
                elif c["name"] not in self.tools:
                    ok, res = False, f"unknown tool {c['name']}"
                else:
                    if on_call:
                        on_call(c["name"], c["args"], None)
                    ok, res = self.link.call(c["name"], c["args"])
                    if on_call:
                        on_call(c["name"], c["args"], (ok, res))
                calls.append({**c, "ok": ok, "result": res})
                block = tool_response_block(
                    c["name"], res if ok else {"error": res})
                # The template opens the first response with the stop token.
                self._append(block[len("<|tool_response>"):] if i == 0 else block)
            if len(calls) > self.max_calls:
                return {"say": said, "calls": calls, "stats": stats}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--live", action="store_true",
                    help="fly the real drone (default: the fake one)")
    ap.add_argument("--adapter-path", help="LoRA adapter for the model")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("-c", "--command", action="append",
                    help="run these commands in order, then quit")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="show tool calls, results and timings")
    args = ap.parse_args()
    offline_if_cached(args.model)

    link = DroneLink(live=args.live)
    print(f"tello server up ({'LIVE drone' if args.live else 'dry run'}); "
          "loading Gemma...", file=sys.stderr)
    pilot = Pilot(link, model=args.model, adapter_path=args.adapter_path)

    def run(text):
        r = pilot.ask(text, on_say=lambda s: print(f"  {s}"))
        if args.verbose:
            for c in r["calls"]:
                print(f"    -> {c['name']}{c['args']} "
                      f"{'ok' if c['ok'] else 'ERROR'}: {c['result']}")
            st = r["stats"]
            print(f"    [{st[0]['total_s']:.2f}s to first reply, "
                  f"{sum(s['total_s'] for s in st):.2f}s total, "
                  f"{sum(s['prompt_tokens'] for s in st)} tokens in]")

    try:
        if args.command:
            for text in args.command:
                print(f"> {text}")
                run(text)
            return
        while True:
            try:
                text = input("> ").strip()
            except EOFError:
                break
            if text == "q":
                break
            if text == "r":
                pilot.reset()
                print("  (conversation reset)")
            elif text:
                run(text)
    except KeyboardInterrupt:
        pass
    finally:
        link.close()


if __name__ == "__main__":
    main()
