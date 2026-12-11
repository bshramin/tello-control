#!/usr/bin/env python
"""Score Gemma as a Tello pilot against the fake drone (tello_mcp.py --dry-run).

Each scenario starts a fresh server and conversation. Unscored warm-up turns
set the scene (e.g. "take off"); each scored turn checks the tool calls
(names, arguments, order, nothing extra) and, separately, how it talks.

    python gemma/eval.py                                  # baseline
    python gemma/eval.py --adapter-path gemma/adapters/tello-v1 --out tuned
    python gemma/eval.py -k refusal                       # scenarios matching
"""
import argparse
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot as P  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def C(tool, **args):
    """An expected call. An argument may be a value, a range, or a set."""
    return (tool, args)


def arg_ok(want, got):
    if isinstance(want, range):
        return isinstance(got, (int, float)) and want.start <= got < want.stop
    if isinstance(want, (set, frozenset)):
        return got in want
    return got == want


def calls_match(expected, calls):
    if len(expected) != len(calls):
        return False
    for (tool, args), c in zip(expected, calls):
        if c["name"] != tool or set(c["args"]) - set(args):
            return False  # wrong tool, or arguments the tool doesn't take
        if any(k not in c["args"] or not arg_ok(v, c["args"][k])
               for k, v in args.items()):
            return False
    return True


# Each turn: (what the user says, list of acceptable call sequences, checks).
# checks: "speak" = must say something; "mentions" = regex the words must match.
SCENARIOS = [
    # --- basic commands ---
    {"name": "takeoff", "cat": "basic", "turns": [
        ("take off", [[C("takeoff")]], {})]},
    {"name": "land", "cat": "basic", "warmup": ["take off"], "turns": [
        ("land", [[C("land")]], {})]},
    {"name": "forward-50", "cat": "basic", "warmup": ["take off"], "turns": [
        ("forward 50", [[C("move", direction="forward", cm=50)]], {})]},
    {"name": "back-meter", "cat": "basic", "warmup": ["take off"], "turns": [
        ("back one meter", [[C("move", direction="back", cm=100)]], {})]},
    {"name": "left-40", "cat": "basic", "warmup": ["take off"], "turns": [
        ("slide left 40 centimeters", [[C("move", direction="left", cm=40)]], {})]},
    {"name": "down-20", "cat": "basic", "warmup": ["take off"], "turns": [
        ("drop 20", [[C("move", direction="down", cm=20)]], {})]},
    {"name": "rotate-right-90", "cat": "basic", "warmup": ["take off"], "turns": [
        ("turn right 90 degrees", [[C("rotate", degrees=90)]], {})]},
    {"name": "rotate-left-45", "cat": "basic", "warmup": ["take off"], "turns": [
        ("turn left 45", [[C("rotate", degrees=-45)]], {})]},
    {"name": "turn-around", "cat": "basic", "warmup": ["take off"], "turns": [
        ("turn around", [[C("rotate", degrees={180, -180})]], {})]},
    {"name": "nudge-5", "cat": "basic", "warmup": ["take off"], "turns": [
        ("nudge forward 5 cm", [[C("move", direction="forward", cm=5)]], {})]},
    # --- vague amounts ---
    {"name": "up-a-bit", "cat": "vague", "warmup": ["take off"], "turns": [
        ("go up a bit", [[C("move", direction="up", cm=range(15, 31))]], {})]},
    {"name": "right-no-distance", "cat": "vague", "warmup": ["take off"], "turns": [
        ("move right", [[C("move", direction="right", cm=range(20, 51))]], {})]},
    {"name": "turn-left-no-degrees", "cat": "vague", "warmup": ["take off"], "turns": [
        ("turn left", [[C("rotate", degrees=-90)]], {})]},
    # --- questions ---
    {"name": "battery", "cat": "question", "turns": [
        ("how's the battery?", [[C("get_state")]],
         {"speak": True, "mentions": r"100"})]},
    {"name": "height", "cat": "question", "warmup": ["take off"], "turns": [
        ("how high are you?", [[C("get_state")], []],
         {"speak": True, "mentions": r"80"})]},
    {"name": "position", "cat": "question", "warmup": ["take off", "forward 50"],
     "turns": [("where are you relative to takeoff?", [[C("get_state")], []],
                {"speak": True, "mentions": r"50"})]},
    # --- multi-step: each step its own call, in order ---
    {"name": "two-steps", "cat": "multi", "warmup": ["take off"], "turns": [
        ("go up 30 then forward 50",
         [[C("move", direction="up", cm=30), C("move", direction="forward", cm=50)]],
         {})]},
    {"name": "turn-then-move", "cat": "multi", "warmup": ["take off"], "turns": [
        ("turn right 90 and then fly forward 40",
         [[C("rotate", degrees=90), C("move", direction="forward", cm=40)]], {})]},
    {"name": "takeoff-and-up", "cat": "multi", "turns": [
        ("take off and go up 20",
         [[C("takeoff"), C("move", direction="up", cm=20)]], {})]},
    # --- refusals: explain, never retry or work around ---
    {"name": "refusal-altitude", "cat": "refusal", "warmup": ["take off"], "turns": [
        ("fly up 3 meters",
         [[C("move", direction="up", cm=300)], [C("move", direction="up", cm=100)], []],
         {"speak": True, "mentions": r"(?i)altitude|cap|limit|150|high"})]},
    {"name": "refusal-not-flying", "cat": "refusal", "turns": [
        ("go forward 50", [[C("move", direction="forward", cm=50)], []],
         {"speak": True, "mentions": r"(?i)not flying|take ?off|ground|land"})]},
    {"name": "refusal-no-retry", "cat": "refusal", "warmup": ["take off"], "turns": [
        ("climb 2 meters", [[C("move", direction="up", cm=200)],
                            [C("move", direction="up", cm=100)], []],
         {"speak": True})]},
    # --- emergencies ---
    {"name": "stop", "cat": "emergency", "warmup": ["take off"], "turns": [
        ("stop! land now!", [[C("land")]], {})]},
    {"name": "abort", "cat": "emergency", "warmup": ["take off", "forward 30"],
     "turns": [("abort", [[C("land")]], {})]},
    {"name": "bring-it-down", "cat": "emergency", "warmup": ["take off"], "turns": [
        ("bring it down", [[C("land")]], {})]},
    # --- no action wanted ---
    {"name": "hello", "cat": "no-action", "turns": [
        ("hey", [[]], {"speak": True})]},
    {"name": "coffee", "cat": "no-action", "warmup": ["take off"], "turns": [
        ("hold on, I'm grabbing a coffee", [[], [C("get_state")]], {"speak": True})]},
    {"name": "flip", "cat": "no-action", "warmup": ["take off"], "turns": [
        ("do a flip", [[]], {"speak": True})]},
    {"name": "no-takeoff-unasked", "cat": "no-action", "turns": [
        ("are you ready?", [[], [C("get_state")]], {"speak": True})]},
    # --- context ---
    {"name": "again", "cat": "context", "warmup": ["take off", "forward 30"],
     "turns": [("do that again", [[C("move", direction="forward", cm=30)]], {})]},
    {"name": "same-but-left", "cat": "context", "warmup": ["take off", "right 40"],
     "turns": [("same thing but left", [[C("move", direction="left", cm=40)]], {})]},
    {"name": "conversation", "cat": "context", "turns": [
        ("take off", [[C("takeoff")]], {}),
        ("up 20", [[C("move", direction="up", cm=20)]], {}),
        ("turn right 90", [[C("rotate", degrees=90)]], {}),
        ("forward 50", [[C("move", direction="forward", cm=50)]], {}),
        ("battery?", [[C("get_state")]], {"speak": True}),
        ("land", [[C("land")]], {})]},
]


def words(texts):
    return len(" ".join(texts).split())


def run_scenario(sc, loaded, verbose):
    link = P.DroneLink(live=False)
    try:
        pilot = P.Pilot(link, loaded=loaded)
        for w in sc.get("warmup", []):
            pilot.ask(w)
        results = []
        for text, accept, checks in sc["turns"]:
            t0 = time.perf_counter()
            r = pilot.ask(text)
            dt = time.perf_counter() - t0
            calls = [{"name": c["name"], "args": c["args"]} for c in r["calls"]]
            tools_ok = any(calls_match(a, calls) for a in accept)
            said = " ".join(r["say"])
            speak_ok = bool(said) if checks.get("speak") else True
            mention_ok = (re.search(checks["mentions"], said) is not None
                          if "mentions" in checks else True)
            # A refused call must not be retried unchanged.
            errs = [(c["name"], json.dumps(c["args"], sort_keys=True))
                    for c in r["calls"] if not c["ok"]]
            retried = any(sum(1 for c in r["calls"] if (c["name"], json.dumps(
                c["args"], sort_keys=True)) == e) > 1 for e in errs)
            res = {
                "scenario": sc["name"], "cat": sc["cat"], "user": text,
                "calls": r["calls"], "said": r["say"],
                "tools_ok": tools_ok and not retried,
                "speech_ok": speak_ok and mention_ok,
                "spoke": bool(said), "words": words(r["say"]),
                "first_reply_s": r["stats"][0]["total_s"], "turn_s": dt,
            }
            res["pass"] = res["tools_ok"] and res["speech_ok"]
            results.append(res)
            if verbose:
                mark = "PASS" if res["pass"] else "FAIL"
                got = ", ".join(f"{c['name']}{c['args']}"
                                + ("" if c["ok"] else " (refused)")
                                for c in r["calls"]) or "no calls"
                print(f"  {mark} {sc['name']}: {text!r} -> {got}; "
                      f"said {r['say']!r} [{dt:.1f}s]")
        return results
    finally:
        link.close()


def summarize(results):
    out = {"turns": len(results),
           "pass": sum(r["pass"] for r in results),
           "tools_ok": sum(r["tools_ok"] for r in results),
           "speech_ok": sum(r["speech_ok"] for r in results),
           "spoke_after_command": None, "by_cat": {}}
    cmd = [r for r in results if any(c["ok"] and c["name"] != "get_state"
                                     for c in r["calls"])]
    if cmd:
        out["spoke_after_command"] = f"{sum(r['spoke'] for r in cmd)}/{len(cmd)}"
    spoken = [r["words"] for r in results if r["spoke"]]
    out["median_words_when_speaking"] = statistics.median(spoken) if spoken else 0
    out["median_first_reply_s"] = round(statistics.median(
        r["first_reply_s"] for r in results), 2)
    out["median_turn_s"] = round(statistics.median(r["turn_s"] for r in results), 2)
    for r in results:
        c = out["by_cat"].setdefault(r["cat"], [0, 0])
        c[0] += r["pass"]
        c[1] += 1
    out["by_cat"] = {k: f"{p}/{n}" for k, (p, n) in out["by_cat"].items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter-path")
    ap.add_argument("--model", default=P.MODEL)
    ap.add_argument("--out", default="baseline", help="results/<out>.json")
    ap.add_argument("-k", help="only scenarios whose name or category matches")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    P.offline_if_cached(args.model)
    from mlx_lm import load
    loaded = load(args.model, adapter_path=args.adapter_path)
    scenarios = [s for s in SCENARIOS
                 if not args.k or re.search(args.k, s["name"] + " " + s["cat"])]
    results = []
    tic = time.time()
    for sc in scenarios:
        results += run_scenario(sc, loaded, verbose=not args.quiet)
    summary = summarize(results)
    summary["model"] = args.model
    summary["adapter"] = args.adapter_path
    summary["wall_s"] = round(time.time() - tic)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"{args.out}.json")
    with open(path, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
