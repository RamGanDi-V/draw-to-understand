"""Compliance demo: rule-based oracle verdicts on a Studio plan (with the violating elements marked on the
sheet), and the same rules asked to a model as questions, so model and oracle can be compared item by item."""
from __future__ import annotations

from ..qagen import qa, sheet
from ..qagen.model import EXT

RED, GREEN = "#e4002b", "#1a9e3f"
WINDOW_KINDS = ("office", "meeting", "bedroom", "living")


def _rn(plan, rid):
    r = plan.rooms[rid]
    return f"{rid} ({r.name})" if getattr(r, "name", None) else rid


def check(plan, door_min=850, corridor_min=1200, max_doors=2, window_rule=True):
    """Oracle findings: list of dict(rule, element, where, value, required, ok)."""
    rows = []
    for d in sorted(plan.doors.values(), key=lambda d: d.tag):
        where = " / ".join("outside" if r == EXT else _rn(plan, r) for r in d.rooms)
        rows.append(dict(rule="door width", element=d.tag, ids=[d.id], where=where, value=f"{d.width:.0f} mm",
                         required=f">= {door_min} mm", ok=d.width >= door_min))
    for dm in plan.dims:
        if dm.binds[2] == "clear_y":
            rows.append(dict(rule="corridor clear width", element=dm.id, ids=[dm.binds[1], dm.id],
                             where=_rn(plan, dm.binds[1]), value=f"{dm.value:.0f} mm",
                             required=f">= {corridor_min} mm", ok=dm.value >= corridor_min))
    for r in qa._real_rooms(plan):
        n = plan.doors_to_exit(r.id)
        rows.append(dict(rule="egress (doors to outside)", element=r.id, ids=[r.id], where=_rn(plan, r.id),
                         value="unreachable" if n is None else str(n), required=f"<= {max_doors}",
                         ok=n is not None and n <= max_doors))
    if window_rule:
        for r in plan.rooms.values():
            if r.kind in WINDOW_KINDS:
                k = len(plan.windows_of(r.id))
                rows.append(dict(rule="window in habitable room", element=r.id, ids=[r.id], where=_rn(plan, r.id),
                                 value=f"{k} window(s)", required=">= 1", ok=k >= 1))
    return rows


def marked_sheet(plan, style, rows, show_ok=False):
    hl = {}
    for r in rows:
        if not r["ok"]:
            for i in r["ids"]:
                hl[i] = RED
        elif show_ok:
            for i in r["ids"]:
                hl.setdefault(i, GREEN)
    st = sheet.SheetStyle(**{**{k: v for k, v in style.__dict__.items() if k != "highlight"}, "highlight": hl})
    return sheet.render(plan, st)["sheets"][0]["image"]


def summary(rows):
    by = {}
    for r in rows:
        a = by.setdefault(r["rule"], [0, 0])
        a[0] += 1
        a[1] += not r["ok"]
    return " · ".join(f"**{k}**: {v[1]} of {v[0]} fail" for k, v in by.items())


def questions(plan, door_min=850, corridor_min=1200, max_doors=2, window_rule=True):
    """The same rules as model questions (rule templates with the chosen thresholds)."""
    items = []
    for p in qa.TEMPLATES["rule_door_width"].instances(plan):
        if p["thr"] == qa.TEMPLATES["rule_door_width"].THR[0]:
            items.append(qa.make_item(plan, "rule_door_width", dict(p, thr=int(door_min))))
    for p in qa.TEMPLATES["rule_corridor_clear"].instances(plan):
        if p["thr"] == qa.TEMPLATES["rule_corridor_clear"].THR[0]:
            items.append(qa.make_item(plan, "rule_corridor_clear", dict(p, thr=int(corridor_min))))
    items.append(qa.make_item(plan, "rule_egress_rooms", dict(maxd=int(max_doors))))
    if window_rule and qa.TEMPLATES["rule_window_rooms"].instances(plan):
        items.append(qa.make_item(plan, "rule_window_rooms", {}))
    return [i for i in items if i is not None]
