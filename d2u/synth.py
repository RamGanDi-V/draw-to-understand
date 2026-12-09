"""Synthetic ADA-style regulatory figures with exact ground truth.

Every sample = (input PNG, ground-truth D2U-SVG, metadata, QA items).
Families mirror the figure types where MLLMs fail in our probe study
(binding of dimensions to datums, two-step reading, scale):

  clear_floor   ADA 305.3  clear floor space (width x depth)
  door          ADA 404.2  clear opening + pull-side maneuvering clearance
  toilet        ADA 604.2  centerline-from-side-wall (sometimes dimensioned to the
                           bowl edge instead -> a 2-step binding question)
  ramp          ADA 405    run, width, landing, slope from a RISE label
  grab_bar      ADA 604.5  (held-out family, used only in the OOD test split)

Values are sampled so that roughly half of the drawings violate the rule, so a
model that answers from its prior ("ADA says 760, so yes") scores ~50 %.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path

from .schema import Dim, Drawing, Shape, Text, to_svg
from .render import Style, render

CANVAS = 512
TRAIN_FAMILIES = ("clear_floor", "door", "toilet", "ramp")
OOD_FAMILIES = ("grab_bar",)


def r5(v):
    return int(5 * round(v / 5))


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------
class B:
    def __init__(self, mm_per_unit: float):
        self.s = mm_per_unit
        self.d = Drawing(CANVAS, CANVAS)
        self.nd = 0

    def u(self, mm):            # mm -> drawing units
        return mm / self.s

    def rect(self, id, cls, x, y, w, h):
        self.d.shapes.append(Shape(id, cls, "rect", dict(x=round(x), y=round(y), width=round(w), height=round(h))))
        return self.d.shapes[-1]

    def line(self, id, cls, x1, y1, x2, y2):
        self.d.shapes.append(Shape(id, cls, "line", dict(x1=round(x1), y1=round(y1), x2=round(x2), y2=round(y2))))
        return self.d.shapes[-1]

    def circle(self, id, cls, cx, cy, r):
        self.d.shapes.append(Shape(id, cls, "circle", dict(cx=round(cx), cy=round(cy), r=round(r))))

    def poly(self, id, cls, pts):
        self.d.shapes.append(Shape(id, cls, "polyline", dict(points=[(round(x), round(y)) for x, y in pts])))

    def text(self, t, x, y, cls="label", size=12):
        self.d.texts.append(Text(cls, t, (round(x), round(y)), size))

    def dim(self, ref_a, ref_b, orient, offset, value_mm=None, written=None):
        """Dimension between two anchors, measured along `orient` ('h' or 'v').
        offset: signed distance of the dim line from the anchors (units)."""
        _, a = self.d.resolve(ref_a)
        _, b = self.d.resolve(ref_b)
        if orient == "h":
            y = (min(a[1], b[1]) if offset < 0 else max(a[1], b[1])) + offset
            line = (a[0], y, b[0], y)
            length = abs(b[0] - a[0])
            txy = ((a[0] + b[0]) / 2, y - 4)
        else:
            x = (min(a[0], b[0]) if offset < 0 else max(a[0], b[0])) + offset
            line = (x, a[1], x, b[1])
            length = abs(b[1] - a[1])
            txy = (x - 20 if offset < 0 else x + 22, (a[1] + b[1]) / 2 + 6)
        value = value_mm if value_mm is not None else r5(length * self.s)
        self.nd += 1
        k = Dim(f"d{self.nd}", float(value), str(written if written is not None else value),
                tuple(round(v) for v in line), tuple(round(v) for v in txy), ref_a, ref_b)
        self.d.dims.append(k)
        return k


def _pick_scale(rng, need_mm, avail_units=400):
    base = rng.uniform(6.0, 9.0)
    return max(base, need_mm / avail_units)


# ---------------------------------------------------------------------------
# families
# ---------------------------------------------------------------------------
def fam_clear_floor(rng):
    W = r5(rng.uniform(610, 915)); D = r5(rng.uniform(1065, 1370))
    parallel = rng.random() < 0.4
    s = _pick_scale(rng, max(W, D) + 600)
    b = B(s)
    x0 = rng.uniform(80, 160); y0 = rng.uniform(60, 110)
    wall_len = b.u(max(W, D) + rng.uniform(400, 900))
    b.rect("w1", "wall", x0 - 30, y0 - 14, min(wall_len, 440), 14)
    cw, ch = (b.u(D), b.u(W)) if parallel else (b.u(W), b.u(D))
    cx = x0 + rng.uniform(0, 40)
    b.rect("cfs", "clear-floor-space", cx, y0 + (rng.uniform(0, 8) if parallel else 0), cw, ch)
    b.dim("cfs#bl", "cfs#br", "h", 30, D if parallel else W)
    b.dim("cfs#tr", "cfs#br", "v", 30, W if parallel else D)
    if rng.random() < 0.5:
        b.text("CLEAR FLOOR SPACE", cx + cw / 2, y0 + ch / 2, size=11)
    width_mm, depth_mm = (D, W) if parallel else (W, D)
    short, long = min(W, D), max(W, D)
    ok = short >= 760 and long >= 1220
    qa = [
        dict(type="value", kind="num", q="What is the horizontal dimension of the clear floor space, in mm?", a=width_mm),
        dict(type="value", kind="num", q="What is the vertical dimension of the clear floor space, in mm?", a=depth_mm),
        dict(type="comply", kind="yesno",
             q="ADA 305.3 requires a clear floor space of at least 760 mm by 1220 mm. Does the clear floor space shown comply?",
             a="yes" if ok else "no"),
    ]
    return b, qa, dict(W=W, D=D, parallel=parallel)


def fam_door(rng):
    cw = r5(rng.uniform(700, 950)); depth = r5(rng.uniform(1300, 1700)); latch = r5(rng.uniform(300, 650))
    s = _pick_scale(rng, max(cw + latch + 900, 0.95 * cw + depth + 600), avail_units=420)
    b = B(s)
    y = b.u(cw) * 0.95 + rng.uniform(15, 30); xj = rng.uniform(70, 130)
    t = 14
    b.rect("w1", "wall", 20, y - t, xj - 20, t)
    xo = xj + b.u(cw)
    b.rect("w2", "wall", xo, y - t, min(CANVAS - 20 - xo, 400), t)
    b.line("op", "opening", xj, y, xo, y)
    b.line("leaf", "door", xj, y, xj, max(y - b.u(cw) * 0.95, 4))
    # swing arc (on push side, above the wall)
    r = b.u(cw) * 0.95
    pts = [(xj + r * math.cos(a), y - r * math.sin(a)) for a in [i * math.pi / 2 / 8 for i in range(9)]]
    pts = [(x, max(y2, 2)) for x, y2 in pts]
    b.poly("swing", "door-swing", pts)
    b.rect("cfs", "clear-floor-space", xj, y, b.u(cw + latch), b.u(depth))
    b.dim("op#p1", "op#p2", "h", -28 - t, cw)
    b.dim("op#p2", "cfs#tr", "h", b.u(depth) + 30, latch)
    b.dim("cfs#tr", "cfs#br", "v", 30, depth)
    if rng.random() < 0.5:
        b.text("PULL SIDE", xj + b.u(cw + latch) / 2, y + b.u(depth) / 2, size=11)
    qa = [
        dict(type="value", kind="num", q="What is the clear opening width of the door, in mm?", a=cw),
        dict(type="value", kind="num", q="What is the latch-side clearance beyond the door opening, in mm?", a=latch),
        dict(type="comply", kind="yesno",
             q="ADA 404.2.3 requires a clear opening width of at least 815 mm. Does the door shown comply?",
             a="yes" if cw >= 815 else "no"),
        dict(type="comply", kind="yesno",
             q="For a front approach on the pull side, ADA requires at least 455 mm latch-side clearance and 1525 mm depth. Does the maneuvering clearance shown comply?",
             a="yes" if (latch >= 455 and depth >= 1525) else "no"),
    ]
    return b, qa, dict(cw=cw, depth=depth, latch=latch)


def fam_toilet(rng):
    c = r5(rng.uniform(370, 500)); tw = r5(rng.uniform(380, 480)); td = r5(rng.uniform(650, 760))
    clr = r5(rng.uniform(1400, 1650))
    to_edge = rng.random() < 0.45  # dimension the bowl edge instead of the centerline
    s = _pick_scale(rng, clr + 500)
    b = B(s)
    x0 = rng.uniform(50, 90); y0 = rng.uniform(50, 80); t = 14
    b.rect("sw", "wall", x0 - t, y0 - t, t, 420)
    b.rect("rw", "wall", x0 - t, y0 - t, min(b.u(clr) + 120, 430), t)
    cx = x0 + b.u(c)
    b.rect("wc", "toilet", cx - b.u(tw) / 2, y0, b.u(tw), b.u(td))
    b.line("cl", "centerline", cx, y0, cx, y0 + b.u(td) + 40)
    b.rect("cfs", "clear-floor-space", x0, y0, b.u(clr), b.u(td) + 120)
    edge = r5(c - tw / 2)
    if to_edge:
        b.dim("sw#tr", "wc#tl", "h", -24, edge)
        b.dim("wc#bl", "wc#br", "h", 40, tw)
    else:
        b.dim("sw#tr", "cl#p1", "h", -24, c)
    b.dim("cfs#bl", "cfs#br", "h", 30, clr)
    c_eff = edge + tw / 2 if to_edge else c
    ok = 405 <= c_eff <= 455
    first = b.d.dims[0]
    qa = [
        dict(type="bind", kind="choice",
             q=f"The {first.text} mm dimension at the top is measured from the side wall to which point? "
               "Answer A (the centerline of the toilet), B (the edge of the toilet) or C (the clear floor space edge).",
             a="B" if to_edge else "A"),
        dict(type="value", kind="num",
             q="What is the distance from the side wall to the toilet centerline, in mm? Compute it if it is not given directly.",
             a=c_eff),
        dict(type="comply", kind="yesno",
             q="ADA 604.2 requires the toilet centerline to be 405 to 455 mm from the side wall. Does the toilet shown comply?",
             a="yes" if ok else "no"),
    ]
    return b, qa, dict(c=c_eff, tw=tw, to_edge=to_edge, clr=clr)


def fam_ramp(rng):
    run = r5(rng.uniform(1800, 3600)); w = r5(rng.uniform(850, 1200))
    land = r5(rng.uniform(1300, 1700))
    rise = int(10 * round(run / 12 * rng.uniform(0.75, 1.3) / 10))
    s = _pick_scale(rng, run + 2 * land, avail_units=370)
    b = B(s)
    x0 = rng.uniform(30, 50); y0 = rng.uniform(150, 220)
    b.rect("l1", "landing", x0, y0, b.u(land), b.u(w))
    b.rect("rp", "ramp", x0 + b.u(land), y0, b.u(run), b.u(w))
    b.rect("l2", "landing", x0 + b.u(land + run), y0, b.u(land), b.u(w))
    b.dim("rp#tl", "rp#tr", "h", -26, run)
    b.dim("l1#bl", "l1#br", "h", 26, land)
    b.dim("l2#tr", "l2#br", "v", 26, w)
    b.text(f"RISE {rise}", x0 + b.u(land + run / 2), y0 + b.u(w) / 2 - 12, size=12)
    ok_slope = run >= 12 * rise
    qa = [
        dict(type="value", kind="num", q="What is the horizontal run length of the ramp, in mm?", a=run),
        dict(type="value", kind="num", q="What is the length of the left landing, in mm?", a=land),
        dict(type="comply", kind="yesno",
             q="ADA 405.2 limits running slope to 1:12. Using the RISE label and the dimensioned run, does the ramp comply?",
             a="yes" if ok_slope else "no"),
    ]
    return b, qa, dict(run=run, w=w, land=land, rise=rise)


def fam_grab_bar(rng):
    L = r5(rng.uniform(950, 1200)); off = r5(rng.uniform(150, 400)); c = r5(rng.uniform(405, 455))
    s = _pick_scale(rng, off + L + 400)
    b = B(s)
    x0 = rng.uniform(110, 140); y0 = rng.uniform(50, 80); t = 14
    b.rect("sw", "wall", x0 - t, y0 - t, t, 430)
    b.rect("rw", "wall", x0 - t, y0 - t, 360, t)
    b.line("gb", "grab-bar", x0 + 8, y0 + b.u(off), x0 + 8, y0 + b.u(off + L))
    b.rect("wc", "toilet", x0 + b.u(c) - b.u(220), y0, b.u(440), b.u(700))
    b.line("cl", "centerline", x0 + b.u(c), y0, x0 + b.u(c), y0 + b.u(700) + 40)
    b.dim("rw#bl", "gb#p1", "v", -40, off)
    b.dim("gb#p1", "gb#p2", "v", -40, L)
    b.dim("sw#tr", "cl#p1", "h", -24, c)
    ok = L >= 1065 and off <= 305
    qa = [
        dict(type="value", kind="num", q="What is the length of the side grab bar, in mm?", a=L),
        dict(type="value", kind="num", q="How far from the rear wall does the side grab bar start, in mm?", a=off),
        dict(type="comply", kind="yesno",
             q="ADA 604.5.1 requires the side grab bar to be at least 1065 mm long and to start no more than 305 mm from the rear wall. Does it comply?",
             a="yes" if ok else "no"),
    ]
    return b, qa, dict(L=L, off=off, c=c)


FAMILIES = dict(clear_floor=fam_clear_floor, door=fam_door, toilet=fam_toilet, ramp=fam_ramp, grab_bar=fam_grab_bar)


def sample_style(rng, ood=False) -> Style:
    if ood:
        return Style(lw=3, wall_hatch=rng.choice([4, 5]), font_size=rng.choice([16, 17, 18]),
                     blur=0.7, noise=0.006)
    return Style(lw=rng.choice([1, 2, 2]), wall_hatch=rng.choice([6, 7, 8, 9]),
                 font_size=rng.choice([12, 13, 14, 15]), blur=rng.choice([0, 0, 0.4]), noise=rng.choice([0, 0, 0.002]))


def make_sample(seed: int, family: str | None = None, ood_style=False, nts_prob=0.0):
    rng = random.Random(seed)
    fam = family or rng.choice(TRAIN_FAMILIES)
    b, qa, meta = FAMILIES[fam](rng)
    d = b.d
    # "not to scale" variant: one dimension text disagrees with the geometry,
    # the figure says NTS, and the GT carries data-not-to-scale="true".
    if nts_prob and rng.random() < nts_prob and d.dims:
        d.not_to_scale = True
        b.text("NOT TO SCALE", CANVAS - 80, CANVAS - 16, size=10)
    style = sample_style(rng, ood_style)
    img = render(d, style)
    return dict(id=f"{fam}-{seed}", family=fam, seed=seed, svg=to_svg(d), image=img,
                mm_per_unit=b.s, meta=meta, qa=qa, style=asdict(style))


def build_split(out_dir, n, seed0, families=None, ood_style=False, nts_prob=0.0, difficulty="easy"):
    """Write images + jsonl. Returns the list of records (without PIL images).
    difficulty: "easy" (v0 families), "hard" (synth_hard families) or "mix" (half/half)."""
    from .synth_hard import HARD_FAMILIES, HARD_TRAIN, make_hard_sample
    out = Path(out_dir); (out / "images").mkdir(parents=True, exist_ok=True)
    recs = []
    for i in range(n):
        fam = None if families is None else families[i % len(families)]
        hard = (fam in HARD_FAMILIES) if fam else (difficulty == "hard" or (difficulty == "mix" and i % 2 == 1))
        if hard:
            smp = make_hard_sample(seed0 + i, fam, ood_style)
        else:
            smp = make_sample(seed0 + i, fam, ood_style, nts_prob)
        p = out / "images" / f"{smp['id']}.png"
        smp["image"].save(p)
        rec = {k: v for k, v in smp.items() if k != "image"}
        rec["image_path"] = str(p.relative_to(out))
        recs.append(rec)
    with open(out / "data.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return recs


def load_split(path):
    path = Path(path)
    recs = [json.loads(l) for l in open(path / "data.jsonl")]
    for r in recs:
        r["image_abspath"] = str(path / r["image_path"])
    return recs
