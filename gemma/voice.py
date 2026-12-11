#!/usr/bin/env python
"""Talk to the Gemma pilot: push-to-talk, Whisper, spoken callouts.

Press Space (or Enter) and speak; recording stops when you pause. Whisper
(large-v3-turbo, MLX) turns it into text, Gemma flies, and macOS `say` reads
the callouts back. Short emergency phrases ("stop", "land", "abort", "land
now") skip the model and land the drone directly.

    python gemma/voice.py                 # fake drone, tuned adapter if present
    python gemma/voice.py --live          # the real drone
    python gemma/voice.py --wav cmd.wav   # test without a mic (16 kHz mono WAV)
    python gemma/voice.py --plain         # line output instead of the dashboard

Keys: Space/Enter talk, any key stops a recording early, q quits (lands).
The first run asks for microphone access for your terminal.
"""
import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot as P  # noqa: E402

import numpy as np  # noqa: E402

WHISPER = "mlx-community/whisper-large-v3-turbo"
ADAPTER = os.path.join(P.ADAPTERS, "tello-v1")
RATE = 16000
BLOCK = 480  # 30 ms
VOCAB = ("Drone pilot commands: take off, land, forward, back, left, right, up, "
         "down, turn, rotate, degrees, centimeters, meters, battery, abort.")
# Whisper's usual inventions on silence or noise.
HALLUCINATIONS = {"", "you", "thank you", "thanks for watching", "bye",
                  "thank you for watching", "so", "okay"}
EMERGENCY = re.compile(
    r"^(please )?(stop|land|land now|land it now|abort|abort abort|emergency"
    r"|emergency land|mayday|kill it|down now|stop stop)( now| please)?$")


def normalize(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


class Speaker:
    """Speaks lines in order on its own thread, so flying never waits on it."""

    def __init__(self, voice=None, rate=230, mute=False, show=None):
        self.q = queue.Queue()
        self.show = show or (lambda text: print(f"  {text}"))
        self.cmd = ["say", "-r", str(rate)] + (["-v", voice] if voice else [])
        self.mute = mute
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            text = self.q.get()
            if not self.mute:
                subprocess.run(self.cmd + [text])
            self.q.task_done()

    def say(self, text):
        self.show(text)
        self.q.put(text)

    def wait(self):
        self.q.join()


class Ears:
    """Whisper on 16 kHz mono float audio."""

    def __init__(self, model=WHISPER):
        import mlx_whisper
        self.mlx_whisper, self.model = mlx_whisper, model
        self.hear(np.zeros(RATE, dtype=np.float32))  # load and warm up

    def hear(self, audio):
        r = self.mlx_whisper.transcribe(
            audio, path_or_hf_repo=self.model, language="en", temperature=0.0,
            condition_on_previous_text=False, initial_prompt=VOCAB,
            verbose=None)
        segs = [s for s in r.get("segments", []) if s.get("no_speech_prob", 0) < 0.6]
        text = " ".join(s["text"].strip() for s in segs).strip()
        return "" if normalize(text) in HALLUCINATIONS else text


class Mic:
    """Push-to-talk recording that stops after a pause."""

    def __init__(self):
        import sounddevice as sd
        self.sd = sd
        self.floor = self._ambient()

    def _ambient(self):
        audio = self.sd.rec(int(0.5 * RATE), samplerate=RATE, channels=1,
                            dtype="float32")
        self.sd.wait()
        return float(np.sqrt(np.mean(audio ** 2)))

    def record(self, stop_early, max_s=8.0, pause_s=0.7, wait_s=4.0,
               on_level=None):
        """stop_early() -> True ends the recording (a keypress); on_level gets
        each 30 ms block's loudness."""
        threshold = max(0.012, 3 * self.floor)
        blocks, q = [], queue.Queue()
        with self.sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                                 blocksize=BLOCK, callback=lambda d, *_: q.put(d.copy())):
            start, heard, quiet = time.time(), False, 0.0
            while time.time() - start < max_s and not stop_early():
                block = q.get()
                blocks.append(block)
                level = float(np.sqrt(np.mean(block ** 2)))
                if on_level:
                    on_level(level)
                loud = level > threshold
                heard |= loud
                quiet = 0.0 if loud else quiet + BLOCK / RATE
                if heard and quiet >= pause_s:
                    break
                if not heard and time.time() - start > wait_s:
                    break
        return np.concatenate(blocks)[:, 0] if heard else None


class Keys:
    """Single keypresses from the terminal (raw mode), read on a thread."""

    def __init__(self):
        import termios
        import tty
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            self.q.put(sys.stdin.read(1))

    def restore(self):
        import termios
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


class PlainUI:
    """Line output, for --plain and --wav runs. Same calls as Dashboard."""

    level = 0.0

    def status(self, mode, detail=""):
        if mode in ("listening",):
            print("  (listening)")

    def say(self, who, text):
        print({"you": "> ", "pilot": "  ", "call": "    -> ", "error": "    !! ",
               "info": "  ("}[who] + text + (")" if who == "info" else ""))

    def call(self, name, args, outcome):
        if outcome is not None:
            ok, res = outcome
            self.say("call" if ok else "error",
                     f"{name}{args} {'ok' if ok else res}")

    def telemetry(self, st):
        pass


def handle(text, pilot, mouth, ui):
    """One spoken command: emergency fast path, or the model."""
    ui.say("you", text)
    if EMERGENCY.match(normalize(text)):
        ui.status("landing", "skipping the model")
        mouth.say("Landing now.")
        ok, res = pilot.link.call("land", {})
        ui.call("land", {}, (ok, res))
        words = (f"Down. Battery {res['battery']}." if ok else f"Refused: {res}")
        mouth.say(words)
        pilot.record(text, "land", {}, "Landing now.", ok, res, words)
        return
    ui.status("thinking", f"“{text}”")
    pilot.ask(text, on_say=mouth.say, on_call=ui.call)


def mute_stderr():
    """Send fd 2 to /dev/null (C libraries write there too); returns a handle
    for unmute_stderr."""
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    sys.stderr.flush()
    saved = os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    os.close(null)
    return saved


def unmute_stderr(saved):
    sys.stderr.flush()
    os.dup2(saved, 2)
    os.close(saved)


def limits(instructions):
    """Altitude and radius caps, read from the server's own instructions."""
    h = re.search(r"altitude <= (\d+)", instructions)
    r = re.search(r"<= (\d+) cm from the takeoff", instructions)
    return {"height": int(h.group(1)) if h else 150,
            "radius": int(r.group(1)) if r else 300}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--live", action="store_true", help="fly the real drone")
    ap.add_argument("--adapter-path", default=ADAPTER if os.path.isdir(ADAPTER)
                    else None, help="LoRA adapter (default: tello-v1 if present)")
    ap.add_argument("--base", action="store_true", help="no adapter")
    ap.add_argument("--voice", help="macOS voice for `say`")
    ap.add_argument("--mute", action="store_true", help="print, don't speak")
    ap.add_argument("--plain", action="store_true",
                    help="plain line output instead of the dashboard")
    ap.add_argument("--wav", action="append",
                    help="run these 16 kHz mono WAV files instead of the mic")
    args = ap.parse_args()
    P.offline_if_cached(P.MODEL, WHISPER)

    ui = PlainUI()
    mouth = Speaker(voice=args.voice, mute=args.mute,
                    show=lambda text: ui.say("pilot", text))
    dash = None
    if not args.plain and not args.wav and sys.stdout.isatty():
        from dashboard import Dashboard
        dash = ui = Dashboard(None, args.live, limits(""), boot_steps=[
            ("server", "Tello MCP server"),
            ("whisper", "Whisper large-v3-turbo (ears)"),
            ("gemma", "Gemma 4 12B (brain)"),
            ("prompt", "Reading the flight manual"),
            ("mic", "Calibrating the microphone")])
        quiet = mute_stderr()  # loaders' warnings would scribble on the screen
        dash.start()

    def step(key, text):
        if dash:
            dash.step(key)
        else:
            print(text, file=sys.stderr)

    link = None
    try:  # everything below ends in the finally: screen restored, drone landed
        step("server", "starting the tello server...")
        link = P.DroneLink(live=args.live)
        step("whisper", "loading Whisper...")
        ears = Ears()
        step("gemma", f"tello server up ({'LIVE drone' if args.live else 'dry run'}); "
             "loading Gemma...")
        pilot = P.Pilot(link, adapter_path=None if args.base else args.adapter_path)
        step("prompt", "reading the system prompt...")
        pilot.warm()
        if args.wav:
            import wave
            for path in args.wav:
                with wave.open(path) as w:
                    pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
                t0 = time.perf_counter()
                text = ears.hear(pcm.astype(np.float32) / 32768)
                print(f"  [heard in {time.perf_counter() - t0:.2f}s]")
                if text:
                    handle(text, pilot, mouth, ui)
            mouth.wait()
            return
        step("mic", "calibrating the microphone...")
        mic = Mic()
        if dash:
            dash.booted(link, limits(link.instructions))
            time.sleep(0.6)  # let the last check mark show
        keys = Keys()
        try:
            ui.status("ready")
            mouth.say("Pilot ready.")
            if not dash:
                print("Space or Enter to talk, q to quit.")
            while True:
                k = keys.q.get()
                if k == "q":
                    break
                if k not in (" ", "\n"):
                    continue
                mouth.wait()  # don't record our own voice
                ui.status("listening", "speak, then pause")

                def meter(level):
                    ui.level = level
                audio = mic.record(stop_early=lambda: not keys.q.empty()
                                   and keys.q.get() is not None, on_level=meter)
                if audio is None:
                    ui.say("info", "heard nothing")
                    ui.status("ready")
                    continue
                ui.status("hearing", "Whisper")
                text = ears.hear(audio)
                if text:
                    handle(text, pilot, mouth, ui)
                else:
                    ui.say("info", "couldn't make that out")
                ui.status("ready")
        finally:
            keys.restore()
    except KeyboardInterrupt:
        pass
    finally:
        if dash:
            dash.stop()
            unmute_stderr(quiet)
        mouth.wait()
        if link:
            link.close()


if __name__ == "__main__":
    main()
