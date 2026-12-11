#!/usr/bin/env python
"""Generate pilot transcripts for fine-tuning (gemma/data/{train,valid}.jsonl).

Each episode is a scripted conversation flown against a fresh fake drone
(tello_mcp.py --dry-run): the model's lines are written here, but every tool
result is the server's real answer, so refusals and numbers are genuine.
The target style is the server's: a short radio callout, the call, then a
terse status; errors in plain words. Phrases the eval scores are left out,
so the eval measures generalization.

    python gemma/make_data.py --episodes 400
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot as P  # noqa: E402
from eval import SCENARIOS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HELD_OUT = {t[0].lower().strip(" ?!.") for s in SCENARIOS for t in s["turns"]}
HELD_OUT -= {"take off", "land"}  # the canonical commands must be learned

CALLOUT = {
    "takeoff": ["Wheels up.", "Lifting off.", "Up we go.", "Taking her up."],
    "land": ["Coming down.", "Bringing it in.", "Setting down.", "On approach."],
    "move": ["Roger.", "Copy.", "Copy that.", "On it.", "Wilco."],
    "rotate": ["Roger.", "Copy.", "Copy that.", "Turning.", "Wilco."],
    "emergency": ["Landing now.", "Going down now.", "Landing, now."],
}
TAKEOFF = ["take off", "takeoff", "lift off", "get airborne", "launch", "liftoff",
           "let's fly", "get it in the air", "take off please", "start flying",
           "go ahead and take off", "up we go"]
LAND = ["land", "land it", "touch down", "put it down", "land please",
        "time to land", "set it down", "go ahead and land", "that's enough, land",
        "we're done, land"]
EMERGENCY = ["stop!", "land now", "emergency, land", "abort!", "get it down now",
             "stop stop stop", "land immediately", "mayday", "kill it",
             "whoa, land!", "abort, abort", "down now!"]
DIRS = {
    "forward": ["forward", "ahead", "straight ahead", "forwards"],
    "back": ["back", "backward", "backwards", "in reverse"],
    "left": ["left", "to the left"],
    "right": ["right", "to the right"],
    "up": ["up", "higher"],
    "down": ["down", "lower"],
}
VERBS = {"up": ["climb", "rise", "ascend"], "down": ["descend", "drop", "sink"]}
OPPOSITE = {"forward": "back", "back": "forward", "left": "right", "right": "left",
            "up": "down", "down": "up"}


def dist_phrase(cm):
    opts = [f"{cm}", f"{cm} cm", f"{cm} centimeters", f"{cm} centimetres"]
    if cm == 100:
        opts += ["one meter", "a meter", "1 meter"]
    if cm == 50:
        opts += ["half a meter", "0.5 meters"]
    return random.choice(opts)


def move_phrase(d, cm):
    dp, w = dist_phrase(cm), random.choice(DIRS[d])
    forms = [f"{w} {dp}", f"go {w} {dp}", f"move {w} {dp}", f"fly {w} {dp}",
             f"{dp} {w}", f"can you go {w} {dp}", f"{w} {dp} please"]
    if d in VERBS:
        forms += [f"{random.choice(VERBS[d])} {dp}"]
    return random.choice(forms)


def rotate_phrase(deg):
    side = "right" if deg > 0 else "left"
    a = abs(deg)
    special = {90: [f"face {side}", f"quarter turn {side}", f"turn {side}"],
               180: ["turn around", "do a 180", "spin around", "about face",
                     "face the other way"]}
    forms = [f"turn {side} {a}", f"rotate {side} {a} degrees", f"yaw {side} {a}",
             f"turn {a} degrees {side}", f"turn {a} to the {side}",
             f"rotate {'clockwise' if deg > 0 else 'counterclockwise'} {a}"]
    forms += special.get(a, [])
    return random.choice(forms)


def pos_words(st):
    parts = []
    if st["x_cm"]:
        parts.append(f"{abs(st['x_cm'])} {'forward' if st['x_cm'] > 0 else 'back'}")
    if st["y_cm"]:
        parts.append(f"{abs(st['y_cm'])} {'right' if st['y_cm'] > 0 else 'left'}")
    return ", ".join(parts) or "over the start"


def status(name, st):
    h, b = st["height_cm"], st["battery"]
    if name == "takeoff":
        return random.choice([f"Hovering at {h}.", f"Airborne, {h} up.",
                              f"Up at {h}. Battery {b}."])
    if name == "land":
        return random.choice([f"Down. Battery {b}.", f"On the deck. Battery {b}.",
                              f"Touchdown. Battery {b}."])
    if name == "rotate":
        return random.choice([f"Heading {st['heading_deg']}.",
                              f"Facing {st['heading_deg']}."])
    return random.choice([f"Holding at {h}.", f"Holding. {pos_words(st)}.",
                          f"There. {h} up."])


def refusal_words(err):
    err = err.replace("refused: ", "")
    if "not flying" in err:
        return random.choice(["We're on the ground. Say take off first.",
                              "Not flying. Take off first.",
                              "Can't, we're grounded. Take off first."])
    if "already flying" in err:
        return random.choice(["Already airborne.", "Already up."])
    if "altitude cap" in err:
        return random.choice([f"Refused: {err}. Holding.",
                              f"Can't, that breaks the {err}.",
                              f"Negative, {err}."])
    if "radius cap" in err:
        return random.choice([f"Refused: {err}. Holding.",
                              f"Negative, that's past the {err}."])
    if "too low" in err:
        return random.choice(["Too low for that. Say land to come down.",
                              "Refused: too low. Use land instead."])
    if "locked out" in err:
        return "Kill switch is on. Standing by."
    return f"Refused: {err}."


class Episode:
    def __init__(self, system, link):
        self.segs, self.examples, self.link = [system], [], link
        self.flying, self.last = False, None  # last flight call (name, args)

    def user(self, text):
        sep = "\n" if self.segs[-1].endswith("<turn|>") else ""
        self.segs.append(sep + P.user_turn(text))

    def _target(self, text):
        self.examples.append({"segments": list(self.segs) + [text]})
        self.segs.append(text)

    def say(self, text):
        self._target(text + "<turn|>")

    def call(self, name, args, callout="", fake=None):
        """The model calls one tool; returns (ok, result). fake replaces the
        server's answer (for states the fake drone can't reach)."""
        self._target(callout + P.fmt_call(name, args) + "<|tool_response>")
        ok, res = fake if fake else self.link.call(name, args)
        block = P.tool_response_block(name, res if ok else {"error": res})
        self.segs.append(block[len("<|tool_response>"):])
        if ok and isinstance(res, dict):
            self.flying = res.get("flying", self.flying)
        if name in ("move", "rotate") and ok:
            self.last = (name, args)
        return ok, res

    def steps(self, plan, callout):
        """Fly a list of (name, args) one call at a time; stop at a refusal."""
        st = None
        for i, (name, args) in enumerate(plan):
            ok, st = self.call(name, args, callout if i == 0 else "")
            if not ok:
                self.say(refusal_words(st))
                return False
        self.say(status(plan[-1][0], st))
        return True


# ---- turn builders: each says one thing and plays the right response ----

def t_takeoff(ep):
    ep.user(random.choice(TAKEOFF))
    ok, st = ep.call("takeoff", {}, random.choice(CALLOUT["takeoff"]))
    ep.say(status("takeoff", st) if ok else refusal_words(st))


def t_land(ep, emergency=False):
    ep.user(random.choice(EMERGENCY if emergency else LAND))
    ok, st = ep.call("land", {}, random.choice(
        CALLOUT["emergency" if emergency else "land"]))
    ep.say(status("land", st) if ok else refusal_words(st))


def t_move(ep, vague=False):
    d = random.choice(list(DIRS))
    if vague:
        kind = random.choice(["bit", "bit", "none", "tiny"])
        cm = {"bit": 20, "none": 30, "tiny": 10}[kind]
        w = random.choice(DIRS[d])
        text = {"bit": random.choice([f"go {w} a bit", f"{w} a little",
                                      f"a bit {w}", f"move {w} slightly",
                                      f"{w} just a little"]),
                "none": random.choice([f"go {w}", f"move {w}", f"fly {w}"]),
                "tiny": random.choice([f"{w} a tiny bit", f"just a hair {w}"])}[kind]
    else:
        cm = random.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 100])
        text = move_phrase(d, cm)
    ep.user(text)
    ep.steps([("move", {"direction": d, "cm": cm})], random.choice(CALLOUT["move"]))


def t_rotate(ep):
    deg = random.choice([15, 30, 45, 60, 90, 90, 120, 135, 180])
    if deg != 180 and random.random() < 0.5:
        deg = -deg
    text = rotate_phrase(deg)
    if deg == 180 and random.random() < 0.5:
        deg = random.choice([180, -180])
    ep.user(text)
    ep.steps([("rotate", {"degrees": deg})], random.choice(CALLOUT["rotate"]))


def t_question(ep):
    kind = random.choice(["battery", "height", "position", "heading", "status"])
    text = random.choice({
        "battery": ["battery?", "how much battery is left", "what's the battery at",
                    "battery level", "how's our juice"],
        "height": ["altitude?", "what's your height", "how far off the ground",
                   "height check"],
        "position": ["where are we", "position?", "how far from the start",
                     "where are you now"],
        "heading": ["which way are you facing", "heading?", "what's your heading"],
        "status": ["status", "status report", "how are we doing", "sitrep"],
    }[kind])
    ep.user(text)
    ok, st = ep.call("get_state", {})
    if not st["flying"] and kind in ("height", "position", "heading"):
        ep.say(random.choice([f"On the ground. Battery {st['battery']}.",
                              f"Grounded, battery {st['battery']}."]))
        return
    ep.say({"battery": f"Battery {st['battery']}.",
            "height": f"{st['height_cm']} up.",
            "position": f"{pos_words(st).capitalize()}, {st['height_cm']} up.",
            "heading": f"Heading {st['heading_deg']}.",
            "status": (f"Airborne at {st['height_cm']}, battery {st['battery']}."
                       if st["flying"] else f"Grounded, battery {st['battery']}."),
            }[kind])


def t_multi(ep):
    plan, parts = [], []
    if not ep.flying and random.random() < 0.5:
        plan.append(("takeoff", {}))
        parts.append(random.choice(["take off", "lift off", "launch"]))
    for _ in range(random.choice([1, 2, 2, 3]) - len(plan) + 1):
        if random.random() < 0.65:
            d = random.choice(list(DIRS))
            cm = random.choice([20, 30, 40, 50, 60])
            plan.append(("move", {"direction": d, "cm": cm}))
            parts.append(move_phrase(d, cm))
        else:
            deg = random.choice([90, -90, 45, -45, 180])
            plan.append(("rotate", {"degrees": deg}))
            parts.append(rotate_phrase(deg))
    if len(plan) < 2:
        return t_move(ep)
    joiners = [" then ", " and then ", ", then ", " and "]
    text = parts[0]
    for p in parts[1:]:
        text += random.choice(joiners) + p
    if random.random() < 0.2:
        text = "first " + text
    ep.user(text)
    first = plan[0][0]
    ep.steps(plan, random.choice(CALLOUT["takeoff" if first == "takeoff" else "move"]))


def t_context(ep):
    if not ep.last:
        return t_move(ep)
    name, args = ep.last
    kind = random.choice(["again", "again", "undo", "same-other"])
    if kind == "again":
        ep.user(random.choice(["again", "do it again", "repeat that",
                               "one more time", "same again", "once more"]))
        plan = [(name, dict(args))]
    elif kind == "undo" and name == "move":
        ep.user(random.choice(["undo that", "go back to where you were",
                               "reverse that"]))
        plan = [("move", {"direction": OPPOSITE[args["direction"]],
                          "cm": args["cm"]})]
    elif kind == "undo":
        ep.user(random.choice(["undo that", "turn back", "reverse that"]))
        plan = [("rotate", {"degrees": -args["degrees"]})]
    elif name == "move":
        d = random.choice([x for x in DIRS if x != args["direction"]])
        ep.user(random.choice([f"same distance {d}", f"now the same {d}",
                               f"same but {random.choice(DIRS[d])}"]))
        plan = [("move", {"direction": d, "cm": args["cm"]})]
    else:
        ep.user(random.choice(["same the other way", "now the other way"]))
        plan = [("rotate", {"degrees": -args["degrees"]})]
    ep.steps(plan, random.choice(CALLOUT[plan[0][0]]))


def t_chat(ep):
    kind = random.choice(["greet", "thanks", "wait", "flip", "camera", "where",
                          "ready", "who"])
    text, reply = {
        "greet": (random.choice(["hi", "hello", "yo", "good morning",
                                 "hey there", "hi pilot"]),
                  random.choice(["Standing by.", "Pilot here.", "Ready."])),
        "thanks": (random.choice(["thanks", "nice", "good job", "perfect"]),
                   random.choice(["Anytime.", "Roger.", "Copy."])),
        "wait": (random.choice(["hold on", "wait a sec", "give me a minute",
                                "one moment, getting water", "hang on"]),
                 random.choice(["Holding.", "Standing by."])),
        "flip": (random.choice(["do a backflip", "barrel roll!", "do a trick",
                                "flip it"]),
                 random.choice(["No flips in my toolkit.", "Can't do flips."])),
        "camera": (random.choice(["take a picture", "what do you see",
                                  "record a video"]),
                   "No camera in this mode."),
        "where": (random.choice(["fly to the kitchen", "go to the window",
                                 "follow me"]),
                  random.choice(["I can't see. Give me direction and distance.",
                                 "Need a direction and distance."])),
        "ready": (random.choice(["you good?", "ready to go?", "all set?"]),
                  random.choice(["Ready when you are.", "Ready."])),
        "who": (random.choice(["who are you", "what can you do"]),
                "Your pilot. Take off, land, move, turn, status."),
    }[kind]
    ep.user(text)
    ep.say(reply)


def t_refusal(ep):
    """Ask for something the server refuses: explain, never retry."""
    if not ep.flying:
        d, cm = random.choice(list(DIRS)), random.choice([30, 50])
        ep.user(move_phrase(d, cm))
        ep.steps([("move", {"direction": d, "cm": cm})],
                 random.choice(CALLOUT["move"]))
        return
    kind = random.choice(["high", "high", "low", "takeoff"])
    if kind == "high":  # pass the user's number; the server clamps or refuses
        cm = random.choice([100, 200, 300])
        meters = {100: "one meter", 200: "2 meters", 300: "3 meters"}[cm]
        ep.user(random.choice([f"go up {cm}", f"climb {cm} cm", f"up {meters}",
                               f"higher by {meters}", f"rise {meters}"]))
        ep.steps([("move", {"direction": "up", "cm": cm})],
                 random.choice(CALLOUT["move"]))
    elif kind == "low":
        ep.user(random.choice(["go down 80", "drop 100", "descend one meter"]))
        ep.steps([("move", {"direction": "down", "cm": random.choice([80, 100])})],
                 random.choice(CALLOUT["move"]))
    else:
        ep.user(random.choice(["take off again", "launch"]))
        ok, st = ep.call("takeoff", {}, random.choice(CALLOUT["takeoff"]))
        ep.say(status("takeoff", st) if ok else refusal_words(st))


def t_low_battery(ep):
    """A state the fake drone can't reach: low battery while flying -> land."""
    ep.user(random.choice(["status", "battery?", "how are we doing"]))
    ok, st = ep.link.call("get_state", {})
    st = dict(st, battery=random.choice([8, 12, 15, 18]))
    ep.call("get_state", {}, fake=(True, st))
    ok, st2 = ep.call("land", {}, f"Battery {st['battery']}, landing.")
    ep.say(status("land", st2))


def t_lockout(ep):
    d = random.choice(list(DIRS))
    ep.user(move_phrase(d, 30))
    ok, st = ep.call("move", {"direction": d, "cm": 30}, "Roger.",
                     fake=(False, "locked out (kill switch used); restart to fly again"))
    ep.say(refusal_words(st))


def episode(system, link):
    ep = Episode(system, link)
    r = random.random()
    if r < 0.15:  # start on the ground with a non-takeoff turn
        random.choice([t_question, t_chat, t_refusal, t_multi])(ep)
    for _ in range(random.randint(1, 4)):
        if not ep.flying:
            (t_multi if random.random() < 0.2 else t_takeoff)(ep)
            continue
        t = random.choices(
            [t_move, lambda e: t_move(e, vague=True), t_rotate, t_question,
             t_multi, t_context, t_chat, t_refusal, t_land,
             lambda e: t_land(e, emergency=True), t_low_battery, t_lockout],
            weights=[14, 6, 9, 8, 8, 6, 6, 7, 5, 5, 2, 1])[0]
        t(ep)
        if t is t_lockout:
            break
    return ep.examples


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--valid", type=float, default=0.1)
    args = ap.parse_args()
    random.seed(args.seed)

    P.offline_if_cached(P.MODEL)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.MODEL)
    train, valid, skipped = [], [], 0
    for i in range(args.episodes):
        link = P.DroneLink(live=False)
        try:
            system = tok.apply_chat_template(
                [{"role": "system", "content": P.system_prompt(link.instructions)}],
                tools=P.tool_schemas(link.tools), tokenize=False,
                add_generation_prompt=False, enable_thinking=False)
            exs = episode(system, link)
        finally:
            link.close()
        user_lines = [s for e in exs for s in e["segments"] if "<|turn>user" in s]
        if any(u.split("user\n", 1)[1].split("<turn|>")[0].lower().strip(" ?!.")
               in HELD_OUT for u in user_lines):
            skipped += 1
            continue
        (valid if random.random() < args.valid else train).extend(exs)
        if (i + 1) % 50 == 0:
            print(f"{i + 1} episodes, {len(train)} train / {len(valid)} valid "
                  f"examples", file=sys.stderr)
    out = os.path.join(HERE, "data")
    os.makedirs(out, exist_ok=True)
    for name, rows in (("train", train), ("valid", valid)):
        random.shuffle(rows)
        with open(os.path.join(out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"wrote {len(train)} train, {len(valid)} valid examples "
          f"({skipped} episodes dropped for using eval phrases)")


if __name__ == "__main__":
    main()
