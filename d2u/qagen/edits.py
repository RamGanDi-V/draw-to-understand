"""Counterfactual edits: change one fact in the model, re-render, re-answer.

A model that really reads the drawing must change its answer exactly on the
questions whose rule-computed answer changed (pair accuracy), and keep it on
the rest (consistency). Edits are done on the Plan, never on pixels, so the
edited drawing is as clean as the original.
"""
from __future__ import annotations

import math
import random

from .model import EXT, Symbol
from .qa import make_item


def remove_door(plan, door_id):
    """Delete a door and close its wall gap."""
    p = plan.copy()
    d = p.doors.pop(door_id)
    u = (math.cos(d.angle), math.sin(d.angle))
    n = (-u[1], u[0])
    hw, ht = d.width / 2 + 5, d.thickness / 2
    c = d.center
    p.walls.append([(c[0] + a * u[0] * hw + b * n[0] * ht, c[1] + a * u[1] * hw + b * n[1] * ht)
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return p, f"removed door {d.tag} ({d.rooms[0]}-{d.rooms[1]})"


def set_door_width(plan, door_id, width):
    p = plan.copy()
    old = p.doors[door_id].width
    p.doors[door_id].width = width
    return p, f"door {p.doors[door_id].tag} width {old} -> {width} (schedule + leaf)"


def add_symbol(plan, room_id, kind, seed=0):
    p = plan.copy()
    r = p.rooms[room_id]
    rng = random.Random(seed)
    x0, y0, x1, y1 = r.bbox
    pts = [s.pos for s in p.symbols if s.room == room_id] + [r.label_pos or r.shape.centroid.coords[0]]
    best = max(((rng.uniform(x0 + 400, x1 - 400), rng.uniform(y0 + 400, y1 - 400)) for _ in range(200)),
               key=lambda q: min(math.dist(q, t) for t in pts))
    p.symbols.append(Symbol(f"s_cf{len(p.symbols)}", kind, best, room_id))
    return p, f"added one {kind} in room {room_id}"


def remove_window(plan, window_id):
    p = plan.copy()
    w = p.windows.pop(window_id)
    u = (math.cos(w.angle), math.sin(w.angle))
    n = (-u[1], u[0])
    hw, ht = w.width / 2 + 5, w.thickness / 2
    c = w.center
    p.walls.append([(c[0] + a * u[0] * hw + b * n[0] * ht, c[1] + a * u[1] * hw + b * n[1] * ht)
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return p, f"removed window {window_id} of room {w.room}"


def set_corridor_clear(plan, clear_mm):
    """Synthetic plans only: regenerate the same floor (same seed) with another corridor width."""
    from .synth_plan import generate
    assert plan.source == "synthetic"
    kw = dict(plan.meta["gen"])
    kw["corridor_w"] = clear_mm
    p = generate(**kw)
    p.meta["family"] = plan.meta.get("family", "corridor")
    if "renumber" in plan.meta:
        from .model import renumber
        p = renumber(p, *plan.meta["renumber"])
    return p, f"corridor clear width {plan.meta['corridor_clear']} -> {clear_mm}"


def reanswer(items, plan_cf):
    """Re-answer the same questions on the edited plan. Returns rows with old/new answers."""
    rows = []
    for it in items:
        new = make_item(plan_cf, it["template"], it["params"])
        rows.append(dict(id=it["id"], template=it["template"], question=it["question"], answer=it["answer"],
                         answer_cf=new["answer"] if new else None))
    return rows


def flipped(rows):
    return [r for r in rows if r["answer_cf"] is not None and r["answer_cf"] != r["answer"]]


def random_edit(plan, seed=0):
    """Pick an edit that flips at least one structural fact."""
    rng = random.Random(seed)
    choices = []
    inner = [d for d in plan.doors.values() if EXT not in d.rooms]
    if inner:
        d = rng.choice(inner)
        choices.append(lambda: remove_door(plan, d.id))
        choices.append(lambda: set_door_width(plan, d.id, 760 if d.width >= 850 else 1000))
    if plan.windows:
        w = rng.choice(list(plan.windows))
        choices.append(lambda: remove_window(plan, w))
    return rng.choice(choices)()
