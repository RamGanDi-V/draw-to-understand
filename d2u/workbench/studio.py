"""Drawing difficulty studio: source -> sheet (PNG + semantic SVG GT) -> rule QA -> counterfactual edits.

Pure functions (no Gradio) so they can be tested and reused from notebooks.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time
from dataclasses import dataclass, field

from ..qagen import edits, qa, sheet, shortcuts, synth_plan
from ..qagen.demo import DUPLEX_URL, fetch_duplex
from ..qagen.model import EXT

WORK = os.environ.get("D2U_WORK", "work/workbench")

PRESETS = {   # same ladder as qagen.demo.STYLES, as knob values
    "easy": dict(px_per_m=60, text_px=15, density=1.0, line_px=1.5),
    "medium": dict(px_per_m=40, text_px=11, density=1.0, line_px=1.5),
    "hard": dict(px_per_m=24, text_px=7, density=2.0, line_px=1.0),
}
HIGHLIGHT = "#e4002b"


@dataclass
class Session:
    """Everything the studio tab keeps between clicks."""
    plan: object = None
    style: object = None
    rendered: dict | None = None
    items: list = field(default_factory=list)
    plan_cf: object = None
    rendered_cf: dict | None = None
    cf_desc: str = ""
    cf_rows: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)   # plan name -> (plan, rendered) for batch plans beyond the first


# ----------------------------------------------------------------------------- sources
def load_plan(source, seed=0, n_rooms=12, density=1.0, ifc_path=None, storey="Level 1"):
    if source == "synthetic":
        return synth_plan.generate(seed=int(seed), n_rooms=int(n_rooms), density=float(density))
    from ..qagen import ifc_plan
    if source == "ifc_duplex":
        ifc_path = fetch_duplex(os.path.join(WORK, "_src", "Duplex_A.ifc"))
    if not ifc_path:
        raise ValueError("Upload an .ifc file first.")
    return ifc_plan.load(ifc_path, storey=storey or "Level 1", seed=int(seed), density=float(density))


def make_style(px_per_m, text_px, density, line_px, schedule, legend, highlight=None):
    return sheet.SheetStyle(px_per_m=float(px_per_m), text_px=float(text_px), density=float(density),
                            line_px=float(line_px), schedule="panel" if schedule else None, legend=bool(legend),
                            highlight=dict(highlight or {}))


def build(s: Session, plan, style, per_template=0, seed=0, templates=None, balance=False):
    s.plan, s.style = plan, style
    s.rendered = sheet.render(plan, style)
    its = qa.generate(plan, density=style.density, per_template=int(per_template), seed=int(seed),
                      templates=templates or None, schedule=style.schedule is not None)
    its = shortcuts.visible(its, s.rendered)
    if balance:
        its = shortcuts.balance(its, seed=int(seed))
    s.items = its
    s.extra = {}
    s.plan_cf = s.rendered_cf = None
    s.cf_rows, s.cf_desc = [], ""
    return s


def add_batch(s: Session, seeds, n_rooms=12, per_template=0, templates=None, balance=False):
    """Pool QA from more synthetic seeds (same style), so shortcut checks see several plans."""
    for sd in seeds:
        p = synth_plan.generate(seed=int(sd), n_rooms=int(n_rooms), density=s.style.density)
        r = sheet.render(p, s.style)
        its = qa.generate(p, density=s.style.density, per_template=int(per_template), seed=int(sd),
                          templates=templates or None, schedule=s.style.schedule is not None)
        s.items += shortcuts.visible(its, r)
        s.extra[p.name] = (p, r)
    if balance:
        s.items = shortcuts.balance(s.items, seed=0)
    return s


# ----------------------------------------------------------------------------- views
def sheet_image(rendered, k=0):
    return rendered["sheets"][k]["image"] if rendered else None


def sheet_svg(rendered, k=0):
    return rendered["sheets"][k]["svg"] if rendered else ""


def stats(s: Session):
    p, st, r = s.plan, s.style, s.rendered
    img = r["sheets"][0]["image"]
    lines = [
        f"**{p.name}** ({p.source}) · rooms {len(p.rooms)} · doors {len(p.doors)} · windows {len(p.windows)} · "
        f"symbols {len(p.symbols)} · dims {len(p.dims)}",
        f"Sheet {img.width} x {img.height} px ({img.width * img.height / 1e6:.2f} MP) · {st.px_per_m:g} px/m · "
        f"text {st.text_px:g} px · density {st.density:g}",
        f"QA items {len(s.items)} from {1 + len(s.extra)} plan(s) · blind baseline (leave-one-plan-out) "
        f"{_blind(s.items)}",
    ]
    return "\n\n".join(lines)


def _blind(items):
    """Item-weighted leave-one-plan-out majority accuracy (needs >= 2 plans to mean anything)."""
    if not items:
        return "-"
    if len({it["plan"] for it in items}) < 2:
        return "n/a (needs 2+ plans; export several seeds)"
    per = shortcuts.blind_baseline(items)
    n = {}
    for it in items:
        n[it["template"]] = n.get(it["template"], 0) + 1
    v = sum(per[t] * n[t] for t in per) / len(items)
    return f"{v:.2f}"


ITEM_COLS = ["#", "plan", "level", "template", "question", "answer", "evidence"]


def items_table(items):
    return [[i, it["plan"], it["level"], it["template"], it["question"], it["answer"], ", ".join(map(str, it["evidence"][:8]))]
            for i, it in enumerate(items)]


def answer_dist(items):
    import pandas as pd
    rows = [dict(template=t, answers=", ".join(f"{a}:{n}" for a, n in d.items()))
            for t, d in qa.summary(items).items()]
    return pd.DataFrame(rows)


def evidence_view(s: Session, idx, pad=60):
    """Re-render with the item's evidence highlighted and return (full, oracle crop)."""
    it = s.items[int(idx)]
    plan = s.extra[it["plan"]][0] if it["plan"] in s.extra else s.plan
    st = sheet.SheetStyle(**{**s.style.__dict__, "highlight": {e: HIGHLIGHT for e in it["evidence"]}})
    r = sheet.render(plan, st)
    img = r["sheets"][0]["image"]
    boxes = [r["sheets"][0]["boxes"][e] for e in it["evidence"] if e in r["sheets"][0]["boxes"]]
    if not boxes:
        return img, None
    x0 = min(b[0] for b in boxes) - pad; y0 = min(b[1] for b in boxes) - pad
    x1 = max(b[2] for b in boxes) + pad; y1 = max(b[3] for b in boxes) + pad
    crop = img.crop((max(0, int(x0)), max(0, int(y0)), min(img.width, int(x1)), min(img.height, int(y1))))
    return img, crop


# ----------------------------------------------------------------------------- counterfactuals
def edit_choices(plan):
    out = []
    for d in plan.doors.values():
        where = "/".join("EXT" if r == EXT else str(r) for r in d.rooms)
        out.append(f"remove door {d.id} ({d.tag}, {where})")
        out.append(f"door {d.id} width -> {760 if d.width >= 850 else 1000} ({d.tag}, now {d.width:.0f})")
    for w in plan.windows.values():
        out.append(f"remove window {w.id} (room {w.room})")
    if plan.source == "synthetic":
        cur = plan.meta.get("corridor_clear")
        for v in (1000, 1120, 1500, 2400):
            if v != cur:
                out.append(f"corridor clear -> {v} (now {cur})")
    return out


def apply_edit(s: Session, choice):
    tok = choice.split()
    p = s.plan
    if choice.startswith("remove door"):
        pc, desc = edits.remove_door(p, tok[2])
    elif choice.startswith("door "):
        pc, desc = edits.set_door_width(p, tok[1], int(tok[4]))
    elif choice.startswith("remove window"):
        pc, desc = edits.remove_window(p, tok[2])
    elif choice.startswith("corridor"):
        pc, desc = edits.set_corridor_clear(p, int(tok[3]))
    else:
        raise ValueError(choice)
    s.plan_cf, s.cf_desc = pc, desc
    s.rendered_cf = sheet.render(pc, s.style)
    s.cf_rows = edits.reanswer([it for it in s.items if it["plan"] == p.name], pc)   # batch: first plan only
    return s


def cf_diff(s: Session, pad=80):
    """Overlay of before/after ink (red = only before, blue = only after) and a crop around the change."""
    import numpy as np
    from PIL import Image
    a = s.rendered["sheets"][0]["image"]; b = s.rendered_cf["sheets"][0]["image"]
    W, H = max(a.width, b.width), max(a.height, b.height)
    A = np.full((H, W), 255, np.uint8); B = A.copy()
    A[:a.height, :a.width] = np.asarray(a.convert("L")); B[:b.height, :b.width] = np.asarray(b.convert("L"))
    ia, ib = A < 160, B < 160
    out = np.full((H, W, 3), 255, np.uint8)
    out[ia & ib] = (170, 170, 170)
    out[ia & ~ib] = (228, 0, 43)
    out[ib & ~ia] = (0, 90, 220)
    img = Image.fromarray(out)
    ys, xs = np.nonzero(ia ^ ib)
    if not len(xs):
        return img, None
    # the edit sits where most changed pixels are (schedule rows also change: ignore the far-right panel)
    plan_w = W - int(max(260, s.style.text_px * 26)) - 20
    m = xs < plan_w
    if m.any():
        xs, ys = xs[m], ys[m]
    x0, x1 = np.percentile(xs, [2, 98]); y0, y1 = np.percentile(ys, [2, 98])
    box = (max(0, int(x0) - pad), max(0, int(y0) - pad), min(W, int(x1) + pad), min(H, int(y1) + pad))
    return img, img.crop(box)


def cf_table(rows, only_flipped=True):
    rows = edits.flipped(rows) if only_flipped else rows
    return [[r["template"], r["question"], r["answer"], r["answer_cf"]] for r in rows]


# ----------------------------------------------------------------------------- export
def export(s: Session, name=None, factors=(1.0,), pad=60, cf_twins=True):
    """Write an item set: sheets (PNG + SVG GT, one per scale factor), qa.json, manifest; return the zip path.

    factors < 1 re-render the same plans with px/m and text px scaled down (the annotation-size ladder).
    Each item gets images {factor: file}, text_px {factor: px} and crop_box (oracle crop on the 1.0 sheet),
    so d2u.workbench.evalrun can ask models under full@f / crop / text without the Studio session.
    cf_twins: one random structural edit per plan (seeded), rendered like the 1.0 sheet; every item of that
    plan gets cf = {image, answer (recomputed on the edited plan), edit} -> condition 'cf' and cf_pair."""
    name = name or f"{s.plan.name.replace(':', '_')}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = os.path.join(WORK, "datasets", name)
    os.makedirs(out, exist_ok=True)
    factors = sorted({1.0, *map(float, factors)}, reverse=True)
    plans = {s.plan.name: (s.plan, s.rendered), **s.extra}
    base = {k: v for k, v in s.style.__dict__.items() if k != "highlight"}
    files, boxes = {}, {}
    for pname, (plan, r1) in plans.items():
        stem = pname.replace(":", "_").replace(" ", "_")
        for f in factors:
            r = r1 if f == 1.0 else sheet.render(plan, sheet.SheetStyle(
                **{**base, "px_per_m": base["px_per_m"] * f, "text_px": max(3.0, base["text_px"] * f),
                   "line_px": max(0.5, base["line_px"] * f ** 0.5)}))
            sh = r["sheets"][0]
            fn = f"{stem}_{sh['name']}@{f:.2f}.png"
            sh["image"].save(os.path.join(out, fn))
            with open(os.path.join(out, fn[:-4] + ".svg"), "w") as fh:
                fh.write(sh["svg"])
            files[(pname, f)] = fn
        boxes[pname] = r1["sheets"][0]["boxes"]
    twins = {}
    if cf_twins:
        for k, (pname, (plan, _)) in enumerate(plans.items()):
            if pname == s.plan.name and s.plan_cf is not None:      # the edit chosen in the UI
                pc, desc, rc = s.plan_cf, s.cf_desc, s.rendered_cf
            else:
                try:
                    pc, desc = edits.random_edit(plan, seed=k)
                except (IndexError, ValueError):
                    continue
                rc = sheet.render(pc, sheet.SheetStyle(**base))
            fn = f"{pname.replace(':', '_').replace(' ', '_')}_cf.png"
            rc["sheets"][0]["image"].save(os.path.join(out, fn))
            twins[pname] = (pc, desc, fn)
    keep = ("id", "plan", "template", "level", "kind", "answer_type", "question", "prompt", "answer", "evidence",
            "params")
    rows = []
    for it in s.items:
        r = {k: it[k] for k in keep if k in it}
        r["images"] = {f"{f:.2f}": files[(it["plan"], f)] for f in factors}
        r["text_px"] = {f"{f:.2f}": round(max(3.0, base["text_px"] * f), 2) for f in factors}
        bx = [boxes[it["plan"]][e] for e in it["evidence"] if e in boxes[it["plan"]]]
        if bx:
            r["crop_box"] = [int(min(b[0] for b in bx) - pad), int(min(b[1] for b in bx) - pad),
                             int(max(b[2] for b in bx) + pad), int(max(b[3] for b in bx) + pad)]
        if it["plan"] in twins:
            pc, desc, fn = twins[it["plan"]]
            new = qa.make_item(pc, it["template"], it["params"])
            if new is not None:
                r["cf"] = dict(image=fn, answer=new["answer"], edit=desc)
        rows.append(r)
    with open(os.path.join(out, "qa.json"), "w") as f:
        json.dump(rows, f, indent=1)
    if s.cf_rows:
        with open(os.path.join(out, "counterfactual.json"), "w") as f:
            json.dump(dict(edit=s.cf_desc, rows=s.cf_rows), f, indent=1)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(dict(plan=s.plan.name, source=s.plan.source, style=base, factors=factors,
                       n_items=len(rows), plans=list(plans),
                       cf_edits={k: v[1] for k, v in twins.items()},
                       cf_flipped=sum(1 for r in rows if "cf" in r and r["cf"]["answer"] != r["answer"])),
                  f, indent=1)
    return shutil.make_archive(out, "zip", out)


def ladder(plan, steps, base=None):
    """Render the same plan at several (px_per_m, text_px) steps; returns [(caption, image)]."""
    base = base or {}
    out = []
    for ppm, tpx in steps:
        st = sheet.SheetStyle(**{**base, "px_per_m": ppm, "text_px": tpx})
        img = sheet.render(plan, st)["sheets"][0]["image"]
        out.append((img, f"{ppm:g} px/m · text {tpx:g} px · {img.width}x{img.height}"))
    return out


def random_seed():
    return random.randint(0, 9999)
