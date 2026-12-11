"""Templated questions with rule-computed answers.

A template = (instances(plan) -> list of params, answer(plan, params) -> value,
question text). Because the answer is a function of (plan, params), the same
question can be re-answered on an edited plan: that is how counterfactual
pairs are made (see edits.py), and why no answer is ever read from pixels.

Levels follow the diagnostic protocol used in this project:
  L1 perceive/count, L2 bind (dimension/tag -> element), L3 cross-reference /
  topology, L4 rule-based compliance (the rule text is given in the question).
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from .model import EXT, Plan
from .sheet import LEGEND

ANSWER_FORMAT = {
    "int": "Answer with a single integer only.",
    "yesno": "Answer with exactly one word: yes or no.",
    "tag": "Answer with the door tag only (for example D07).",
    "room": "Answer with the room number only.",
    "rooms": "Answer with a comma-separated list of room numbers, or 'none'.",
}

TEMPLATES = {}


def template(name, level, kind, atype, needs=("plan",), min_density=0.0):
    def deco(cls):
        cls.name, cls.level, cls.kind, cls.atype, cls.needs, cls.min_density = name, level, kind, atype, needs, min_density
        TEMPLATES[name] = cls()
        return cls
    return deco


def _rname(plan, rid):
    r = plan.rooms[rid]
    return f"room {rid} ({r.name})"


def _real_rooms(plan):
    return [r for r in plan.rooms.values() if r.kind != "stair"]


# ----------------------------------------------------------------------------- L1 count
@template("count_doors_room", "L1", "count", "int")
class CountDoorsRoom:
    def instances(self, plan):
        return [dict(room=r.id) for r in _real_rooms(plan)]

    def answer(self, plan, p):
        return len(plan.doors_of(p["room"]))

    def question(self, plan, p):
        return f"How many doors open directly into {_rname(plan, p['room'])}?"

    def evidence(self, plan, p):
        return [p["room"]] + [d.id for d in plan.doors_of(p["room"])]


@template("count_windows_room", "L1", "count", "int")
class CountWindowsRoom:
    def instances(self, plan):
        return [dict(room=r.id) for r in _real_rooms(plan)]

    def answer(self, plan, p):
        return len(plan.windows_of(p["room"]))

    def question(self, plan, p):
        return f"How many windows does {_rname(plan, p['room'])} have?"

    def evidence(self, plan, p):
        return [p["room"]] + [w.id for w in plan.windows_of(p["room"])]


@template("count_symbol_room", "L1", "count", "int", needs=("plan", "legend"), min_density=1.0)
class CountSymbolRoom:
    def instances(self, plan):
        kinds = sorted({s.kind for s in plan.symbols if s.kind in LEGEND})
        return [dict(room=r.id, kind=k) for r in plan.rooms.values() for k in kinds]

    def answer(self, plan, p):
        return len(plan.symbols_in(p["room"], p["kind"]))

    def question(self, plan, p):
        return (f"Using the legend, how many {LEGEND[p['kind']].lower()} symbols are inside "
                f"{_rname(plan, p['room'])}?")

    def evidence(self, plan, p):
        return [p["room"]] + [s.id for s in plan.symbols_in(p["room"], p["kind"])]


@template("count_symbol_total", "L1", "count", "int", needs=("plan", "legend"), min_density=1.0)
class CountSymbolTotal:
    def instances(self, plan):
        return [dict(kind=k) for k in sorted({s.kind for s in plan.symbols if s.kind in LEGEND})]

    def answer(self, plan, p):
        return sum(1 for s in plan.symbols if s.kind == p["kind"])

    def question(self, plan, p):
        return f"Using the legend, how many {LEGEND[p['kind']].lower()} symbols are shown on the whole floor plan?"

    def evidence(self, plan, p):
        return [s.id for s in plan.symbols if s.kind == p["kind"]]


# ----------------------------------------------------------------------------- L2 bind
@template("dim_room_width", "L2", "bind", "int", min_density=1.0)
class DimRoomWidth:
    def instances(self, plan):
        return [dict(dim=d.id, room=d.binds[1]) for d in plan.dims if d.binds[0] == "room" and d.binds[2] == "x"]

    def answer(self, plan, p):
        d = [d for d in plan.dims if d.binds[:2] == ("room", p["room"]) and d.binds[2] == "x"]
        return d[0].value if d else None

    def question(self, plan, p):
        return f"What is the width (east-west) of {_rname(plan, p['room'])} according to its dimension string, in mm?"

    def evidence(self, plan, p):
        return [p["room"], p["dim"]]


@template("dim_which_room", "L2", "bind", "room", min_density=1.0)
class DimWhichRoom:
    def instances(self, plan):
        vals = Counter(d.value for d in plan.dims)
        return [dict(dim=d.id, value=d.value) for d in plan.dims
                if d.binds[0] == "room" and d.binds[2] == "x" and vals[d.value] == 1]

    def answer(self, plan, p):
        d = [d for d in plan.dims if d.value == p["value"] and d.binds[0] == "room"]
        return d[0].binds[1] if len(d) == 1 else None

    def question(self, plan, p):
        return f"The dimension string '{p['value']}' gives the width of which room?"

    def evidence(self, plan, p):
        return [p["dim"]]


@template("door_tag_between", "L2", "bind", "tag")
class DoorTagBetween:
    def instances(self, plan):
        out = []
        for d in plan.doors.values():
            a, b = d.rooms
            if len(plan.door_between(a, b)) == 1:
                out.append(dict(a=a, b=b))
        return out

    def answer(self, plan, p):
        ds = plan.door_between(p["a"], p["b"])
        return ds[0].tag if len(ds) == 1 else "none"

    def question(self, plan, p):
        a, b = p["a"], p["b"]
        where = "the outside" if EXT in (a, b) else None
        r = a if b == EXT else b if a == EXT else None
        if where:
            return f"What is the tag of the door between {_rname(plan, r)} and the outside?"
        return f"What is the tag of the door between {_rname(plan, a)} and {_rname(plan, b)}?"

    def evidence(self, plan, p):
        return [x.id for x in plan.door_between(p["a"], p["b"])]


# ----------------------------------------------------------------------------- L3 cross-ref / topology
@template("xref_door_width", "L3", "xref", "int", needs=("plan", "schedule"))
class XrefDoorWidth(DoorTagBetween):
    def answer(self, plan, p):
        ds = plan.door_between(p["a"], p["b"])
        return ds[0].width if len(ds) == 1 else None

    def question(self, plan, p):
        q = DoorTagBetween.question(self, plan, p).replace("What is the tag of the door", "Find the door")
        return q[:-1] + ". According to the door schedule, what is its width in mm?"


@template("adjacent_by_door", "L3", "topology", "yesno")
class AdjacentByDoor:
    """Negatives are rooms that share a wall but have NO door: the hard negatives."""

    def instances(self, plan):
        ids = [r.id for r in _real_rooms(plan)]
        out = []
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if (a, b) in plan.links or (b, a) in plan.links:
                    continue    # open-plan neighbours: "through a door" would be a trick question
                if plan.door_between(a, b) or plan.wall_adjacent(a, b):
                    out.append(dict(a=a, b=b))
        return out

    def answer(self, plan, p):
        return "yes" if plan.door_between(p["a"], p["b"]) else "no"

    def question(self, plan, p):
        return (f"Can a person walk from {_rname(plan, p['a'])} directly into {_rname(plan, p['b'])} "
                f"through a single door (without passing any other room)?")

    def evidence(self, plan, p):
        return [p["a"], p["b"]] + [d.id for d in plan.door_between(p["a"], p["b"])]


@template("egress_doors", "L3", "topology", "int")
class EgressDoors:
    def instances(self, plan):
        return [dict(room=r.id) for r in _real_rooms(plan) if plan.doors_to_exit(r.id) is not None]

    def answer(self, plan, p):
        return plan.doors_to_exit(p["room"])

    def question(self, plan, p):
        return (f"Starting in {_rname(plan, p['room'])}, what is the minimum number of doors a person must pass "
                f"through to get outside the building?")

    def evidence(self, plan, p):
        return [p["room"]]


# ----------------------------------------------------------------------------- L4 rules
@template("rule_door_width", "L4", "rule", "yesno", needs=("plan", "schedule"))
class RuleDoorWidth:
    THR = (815, 850, 900)

    def instances(self, plan):
        out = []
        for r in _real_rooms(plan):
            ds = [d for d in plan.doors_of(r.id) if EXT not in d.rooms]
            if len(ds) == 1:
                for t in self.THR:
                    out.append(dict(room=r.id, thr=t))
        return out

    def answer(self, plan, p):
        ds = [d for d in plan.doors_of(p["room"]) if EXT not in d.rooms]
        if len(ds) != 1:
            return None
        return "yes" if ds[0].width >= p["thr"] else "no"

    def question(self, plan, p):
        return (f"Rule: every door serving a room must be at least {p['thr']} mm wide (use the width in the door "
                f"schedule). Does the door of {_rname(plan, p['room'])} comply?")

    def evidence(self, plan, p):
        return [p["room"]] + [d.id for d in plan.doors_of(p["room"])]


@template("rule_corridor_clear", "L4", "rule", "yesno", min_density=1.0)
class RuleCorridorClear:
    THR = (1120, 1200, 1500)

    def instances(self, plan):
        return [dict(dim=d.id, room=d.binds[1], thr=t) for d in plan.dims if d.binds[2] == "clear_y" for t in self.THR]

    def answer(self, plan, p):
        d = [d for d in plan.dims if d.binds[2] == "clear_y" and d.binds[1] == p["room"]]
        return ("yes" if d[0].value >= p["thr"] else "no") if d else None

    def question(self, plan, p):
        return (f"Rule: a corridor must have a clear width of at least {p['thr']} mm. "
                f"Does {_rname(plan, p['room'])} comply, based on the dimensions on the drawing?")

    def evidence(self, plan, p):
        return [p["room"], p["dim"]]


@template("rule_window_rooms", "L4", "rule", "rooms")
class RuleWindowRooms:
    KINDS = ("office", "meeting", "bedroom", "living")

    def instances(self, plan):
        return [dict()] if any(r.kind in self.KINDS for r in plan.rooms.values()) else []

    def answer(self, plan, p):
        bad = sorted(r.id for r in plan.rooms.values() if r.kind in self.KINDS and not plan.windows_of(r.id))
        return bad

    def question(self, plan, p):
        kinds = ", ".join(k for k in self.KINDS if any(r.kind == k for r in plan.rooms.values()))
        return (f"Rule: every room of type {kinds} must have at least one exterior window. "
                f"List the room numbers that violate this rule.")

    def evidence(self, plan, p):
        return [r.id for r in plan.rooms.values() if r.kind in self.KINDS]


@template("rule_egress_rooms", "L4", "rule", "rooms")
class RuleEgressRooms:
    def instances(self, plan):
        return [dict(maxd=k) for k in (2, 3)]

    def answer(self, plan, p):
        return sorted(r.id for r in _real_rooms(plan)
                      if (plan.doors_to_exit(r.id) or 99) > p["maxd"])

    def question(self, plan, p):
        return (f"Rule: from every room, occupants must reach the outside by passing through at most {p['maxd']} "
                f"door{'s' if p['maxd'] > 1 else ''}. List the room numbers that violate this rule.")

    def evidence(self, plan, p):
        return [r.id for r in _real_rooms(plan)]


# ----------------------------------------------------------------------------- generation
def make_item(plan, tname, params, uid=None):
    t = TEMPLATES[tname]
    ans = t.answer(plan, params)
    if ans is None:
        return None
    q = t.question(plan, params)
    return dict(id=uid or f"{plan.name}|{tname}|{_pkey(params)}", plan=plan.name, template=tname, level=t.level,
                kind=t.kind, answer_type=t.atype, needs=list(t.needs), params=params,
                question=q, prompt=q + " " + ANSWER_FORMAT[t.atype], answer=_canon(ans, t.atype),
                evidence=t.evidence(plan, params))


def generate(plan, density=1.0, per_template=6, seed=0, templates=None, schedule=True):
    """All instances of every applicable template, then a seeded subsample per template.
    Templates that need what the sheet does not show (symbols at density 0, the schedule) are skipped."""
    rng = random.Random(seed)
    items = []
    for name, t in TEMPLATES.items():
        if templates and name not in templates:
            continue
        if density < t.min_density or ("schedule" in t.needs and not schedule):
            continue
        cands = [make_item(plan, name, p) for p in t.instances(plan)]
        cands = [c for c in cands if c is not None]
        rng.shuffle(cands)
        items += cands[:per_template] if per_template else cands
    return items


def _pkey(p):
    return ",".join(f"{k}={v}" for k, v in sorted(p.items()))


def _canon(v, atype):
    if atype == "rooms":
        return ", ".join(v) if v else "none"
    return str(v)


# ----------------------------------------------------------------------------- scoring
ROOM_RE = r"\b(\d?[A-Z]{0,2}\d{2,3}[A-Z]?(?:-[A-Z0-9]+)?)\b"   # 104, A101, 1C19, 1E15-A


def parse(text, atype):
    t = (text or "").strip()
    if atype == "int":
        m = re.search(r"-?\d+", t.replace(",", ""))
        return m.group(0) if m else None
    if atype == "yesno":
        m = re.match(r"\W*(yes|no)\b", t.lower())
        return m.group(1) if m else None
    if atype == "tag":
        m = re.search(r"\bD\s*0*(\d+)\b", t.upper())
        return f"D{int(m.group(1)):02d}" if m else None
    if atype == "room":
        m = re.search(ROOM_RE, t.upper())
        return m.group(1) if m else None
    if atype == "rooms":
        if re.search(r"\bnone\b", t.lower()):
            return "none"
        rs = sorted(set(re.findall(ROOM_RE, t.upper())))
        return ", ".join(rs) if rs else None
    return t


def score(item, pred_text):
    return float(parse(pred_text, item["answer_type"]) == item["answer"])


def summary(items):
    by = defaultdict(Counter)
    for it in items:
        by[it["template"]][it["answer"]] += 1
    return {k: dict(v.most_common()) for k, v in by.items()}
