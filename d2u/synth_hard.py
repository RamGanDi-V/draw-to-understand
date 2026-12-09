"""Hard synthetic figures modelled on real ADA 2010 drawings.

What makes them hard (each item mirrors something seen in the real ADA/BCA figures):
* multi-view sheets: plan + elevation, or lettered panels (a)/(b) with captions
* ADA dimension style: inches above the line, millimetres below; vertical text;
  short dimensions moved aside with a leader
* mixed units across panels or dimensions (inches only / mm only / both)
* datum traps: centerline vs edge, measured from wall face vs element end
* clutter: wheelchair/person/vehicle symbols, lavatories, approach arrows,
  stippled aisles, solid poche walls, general notes
* conditional rules (reach depth -> max reach height) and two-step arithmetic
  (rise/run, start + length)
* NOT TO SCALE sheets whose geometry disagrees with the numbers

Families: wc_multiview, door_panels, parking, reach, ramp_elev (train), alcove (held out).
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict

from .render import Style, render
from .schema import Dim, Drawing, Shape, Text, to_svg
from .synth import B

IN = 25.4
HARD_TRAIN = ("wc_multiview", "door_panels", "parking", "reach", "ramp_elev")
HARD_OOD = ("alcove",)


def mm(inches):
    return int(round(inches * IN))


def fmt_in(v):
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


class HB(B):
    """Builder with ADA-style dimensions."""

    def __init__(self, s, units="dual", rng=None):
        super().__init__(s)
        self.units = units
        self.rng = rng or random.Random(0)

    def adim(self, ref_a, ref_b, orient, offset, inches, units=None, leader=None):
        """Dimension of `inches` between two anchors. units: dual | in | mm.
        leader: None or (dx, dy) to move the text away and draw a leader."""
        u = units or self.units
        k = self.dim(ref_a, ref_b, orient, offset, value_mm=mm(inches))
        if u == "dual":
            k.text, k.text2 = fmt_in(inches), str(mm(inches))
        elif u == "in":
            k.text = fmt_in(inches)
        else:
            k.text = str(mm(inches))
        x1, y1, x2, y2 = k.line
        if orient == "h":
            mx, y = (x1 + x2) / 2, y1
            k.text_xy = (round(mx), round(y - 3))
            k.text2_xy = (round(mx), round(y + 3)) if k.text2 else None
        else:
            x, my = x1, (y1 + y2) / 2
            k.text_xy = (round(x - 3), round(my))
            k.text2_xy = (round(x + 3), round(my)) if k.text2 else None
        if leader:
            dx, dy = leader
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            tx, ty = mx + dx, my + dy
            k.text_xy = (round(tx), round(ty - 3))
            k.text2_xy = (round(tx), round(ty + 3)) if k.text2 else None
            # leader: from under the text to the dimension line
            self.poly(None, "leader", [(tx - 22 * (1 if dx > 0 else -1), ty), (tx - 30 * (1 if dx > 0 else -1), ty), (mx, my)])
            # keep the text horizontal even for vertical dims: renderer rotates by dim direction,
            # so a leadered vertical dim is drawn as a horizontal text block via a label instead.
            if orient == "v":
                self.text(k.text, k.text_xy[0], k.text_xy[1] - 6, size=13)
                if k.text2:
                    self.text(k.text2, k.text2_xy[0], k.text2_xy[1] + 6, size=10)
        return k

    def caption(self, t, x, y):
        self.text(t, x, y, size=12)


NOTES = ["NOTES: DIMENSIONS IN INCHES (MM)", "ALL DIMS TO FINISH FACE", "VERIFY IN FIELD",
         "SEE SHEET A-501 FOR DETAILS", "TYP. AT ALL STALLS", "DO NOT SCALE DRAWING"]


def _note(b, rng, x=None, y=None):
    if rng.random() < 0.6:
        b.text(rng.choice(NOTES), x or rng.uniform(150, 360), y or rng.uniform(492, 504), size=10)


# ---------------------------------------------------------------------------
def fam_wc_multiview(rng):
    c = rng.choice([15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19])     # centerline from side wall (in)
    tw = rng.choice([14, 15, 16])                                     # bowl width (in)
    to_edge = rng.random() < 0.4
    L = rng.choice([36, 38, 40, 42, 42, 44, 46])                      # grab bar length
    off = rng.choice([6, 8, 10, 12, 12, 14])                          # from rear wall
    h = rng.choice([31, 32, 33, 34, 35, 36, 37])                      # height
    W = rng.choice([56, 58, 60, 60, 62]); D = rng.choice([54, 56, 56, 58, 60])
    s = (max(W, D, off + L) + 4) * IN / 190                           # both views fit ~190 units
    b = HB(s, rng.choice(["dual", "dual", "in", "mm"]), rng)
    u = b.u
    # ---------------- plan (left half)
    x0, y0, t = 46, 70, 9
    b.rect("sw", "wall", x0 - t, y0 - t, t, u(D * IN) + 40)
    b.rect("rw", "wall", x0 - t, y0 - t, u(W * IN) + 30, t)
    cx = x0 + u(c * IN)
    b.rect("wc", "toilet", cx - u(tw * IN) / 2, y0, u(tw * IN), u(28 * IN))
    b.line("cl", "centerline", cx, y0 - 22, cx, y0 + u(28 * IN) + 18)
    b.text("CL", cx, y0 - 30, size=10)
    b.line("gbp", "handrail", x0 + 4, y0 + u(off * IN), x0 + 4, y0 + u((off + L) * IN))
    b.rect("cfs", "clear-floor-space", x0, y0, u(W * IN), u(D * IN))
    if rng.random() < 0.7:
        b.rect("lav", "lavatory", x0 + u(W * IN) - u(20 * IN), y0, u(19 * IN), u(17 * IN))
    if rng.random() < 0.6:
        b.rect("wch", "wheelchair", x0 + u(W * IN) * 0.45, y0 + u(D * IN) * 0.55, u(26 * IN), u(30 * IN))
    if to_edge:
        edge = round(c - tw / 2, 1)
        k1 = b.adim("sw#tr", "wc#tl", "h", -16, edge, leader=(-0, -26) if u(edge * IN) < 40 else None)
        b.adim("wc#bl", "wc#br", "h", 26, tw)
    else:
        k1 = b.adim("sw#tr", "cl#p1", "h", -12, c)
    b.adim("cfs#bl", "cfs#br", "h", 22, W)
    b.adim("cfs#tr", "cfs#br", "v", 22, D)
    b.caption("(a) plan", x0 + 90, 476)
    # ---------------- elevation (right half): side wall seen from the front
    ex0, fy = 290, 430
    b.rect("rwe", "wall", ex0 - t, fy - u(60 * IN), t, u(60 * IN))
    b.line("fl", "floor", ex0 - t - 8, fy, ex0 + 190, fy)
    b.rect("wce", "toilet-elev", ex0, fy - u(17 * IN) - 4, u(28 * IN), u(17 * IN) + 4)
    gy = fy - u(h * IN)
    b.line("gb", "handrail", ex0 + u(off * IN), gy, ex0 + u((off + L) * IN), gy)
    short = u(off * IN) < 32
    b.adim("rwe#tr", "gb#p1", "h", -40, off, leader=(-38, -26) if short else None)
    b.adim("gb#p1", "gb#p2", "h", -16, L)
    b.adim("gb#p2", "fl#p2", "v", 12, h)
    b.caption("(b) side wall elevation", ex0 + 90, 476)
    _note(b, rng)
    c_eff = (round(c - tw / 2, 1) + tw / 2) if to_edge else c
    qa = [
        dict(type="bind", kind="choice", q=f"In the plan view, the {k1.text} dimension at the top runs from the side wall to which point? "
             "Answer A (the water closet centerline), B (the edge of the water closet) or C (the grab bar).", a="B" if to_edge else "A"),
        dict(type="value", kind="num", q="What is the distance from the side wall to the water closet centerline, in mm? Compute it if it is not dimensioned directly.", a=mm(c_eff)),
        dict(type="comply", kind="yesno", q="ADA 604.2: the centerline must be 405 to 455 mm (16 to 18 in) from the side wall. Does the plan comply?", a="yes" if 16 <= c_eff <= 18 else "no"),
        dict(type="value", kind="num", q="What is the length of the side-wall grab bar, in mm?", a=mm(L)),
        dict(type="comply", kind="yesno", q="ADA 604.5.1: the side grab bar must be at least 42 in (1065 mm) long, start no more than 12 in (305 mm) from the rear wall, and extend at least 54 in (1370 mm) from the rear wall. Does it comply?",
             a="yes" if (L >= 42 and off <= 12 and off + L >= 54) else "no"),
        dict(type="comply", kind="yesno", q="ADA 609.4: grab bars must be 33 to 36 in (840 to 915 mm) above the floor. Does the grab bar in the elevation comply?", a="yes" if 33 <= h <= 36 else "no"),
    ]
    return b, qa, dict(c=c_eff, to_edge=to_edge, L=L, off=off, h=h, W=W, D=D, units=b.units)


def _door_panel(b, rng, x0, y, panel, cw, depth, latch, units, flip=False):
    """One door panel. pull side: clearance below the wall line, door swings into it."""
    u = b.u; t = 8
    xo = x0 + u(cw * IN)
    pid = panel
    b.rect(f"w{pid}1", "wall", x0 - 40, y - t, 40, t)
    b.rect(f"w{pid}2", "wall", xo, y - t, u((latch + 12) * IN) + 10, t)
    b.line(f"op{pid}", "opening", x0, y, xo, y)
    # the door always swings down (toward the pull side); the clearance is below the
    # wall on the pull side and above it on the push side
    r = u(cw * IN) * 0.95
    b.line(f"lf{pid}", "door", x0, y, x0, y + r)
    pts = [(x0 + r * math.cos(a), y + r * math.sin(a)) for a in [i * math.pi / 2 / 8 for i in range(9)]]
    b.poly(f"sw{pid}", "door-swing", pts)
    if panel == "pull":
        b.rect(f"c{pid}", "clear-floor-space", x0, y, u((cw + latch) * IN), u(depth * IN))
        k1 = b.adim(f"op{pid}#p2", f"c{pid}#tr", "h", u(depth * IN) * 0.35, latch, units=units,
                    leader=(36, -20) if u(latch * IN) < 34 else None)
        k2 = b.adim(f"c{pid}#tr", f"c{pid}#br", "v", 16, depth, units=units)
        b.line(None, "approach-arrow", x0 + u((cw + latch) * IN) * 0.55, y + u(depth * IN) * 0.85, x0 + u((cw + latch) * IN) * 0.55, y + u(depth * IN) * 0.55)
    else:
        b.rect(f"c{pid}", "clear-floor-space", x0, y - t - u(depth * IN), u((cw + latch) * IN), u(depth * IN))
        k1 = b.adim(f"op{pid}#p2", f"c{pid}#br", "h", -(t + u(depth * IN) + 14), latch, units=units,
                    leader=(-40, -16) if u(latch * IN) < 34 else None)
        k2 = b.adim(f"c{pid}#tr", f"c{pid}#br", "v", 16, depth, units=units)
        b.line(None, "approach-arrow", x0 + u((cw + latch) * IN) * 0.55, y - t - u(depth * IN) * 0.85, x0 + u((cw + latch) * IN) * 0.55, y - t - u(depth * IN) * 0.55)
    return k1, k2


def fam_door_panels(rng):
    cw = rng.choice([32, 34, 36])
    pull_d = rng.choice([54, 56, 58, 60, 60, 62]); pull_l = rng.choice([12, 15, 18, 18, 20, 24])
    push_d = rng.choice([42, 44, 46, 48, 48, 50]); push_l = rng.choice([0.0 + v for v in (6, 10, 12, 14)])
    s = ((cw + 24) * IN) / 150
    b = HB(s, "dual", rng)
    units = rng.sample(["dual", "in", "mm"], 2)
    left_is_pull = rng.random() < 0.5
    xa, xb = 60, 280
    panels = [("pull", pull_d, pull_l), ("push", push_d, push_l)]
    if not left_is_pull:
        panels = panels[::-1]
    letters = {}
    for (kind, dep, lat), x0, un, letter in zip(panels, (xa, xb), units, ("a", "b")):
        y = 140 if kind == "pull" else 140 + b.u(dep * IN) + 10
        _door_panel(b, rng, x0, y, kind, cw, dep, lat, un)
        b.caption(f"({letter}) front approach, {kind} side", x0 + 70, 470)
        letters[kind] = letter
    _note(b, rng, y=500)
    qa = [
        dict(type="view", kind="choice", q="Which panel shows the pull side of the door? Answer A for panel (a) or B for panel (b).",
             a="A" if letters["pull"] == "a" else "B"),
        dict(type="value", kind="num", q="On the pull side, what is the clearance beyond the latch side of the door, in mm?", a=mm(pull_l)),
        dict(type="comply", kind="yesno", q="ADA 404.2.4.1, front approach, pull side: at least 60 in (1525 mm) deep and 18 in (455 mm) beyond the latch side. Does the pull-side clearance comply?",
             a="yes" if (pull_d >= 60 and pull_l >= 18) else "no"),
        dict(type="comply", kind="yesno", q="ADA 404.2.4.1, front approach, push side (no closer, no latch): at least 48 in (1220 mm) deep. Does the push-side clearance comply?",
             a="yes" if push_d >= 48 else "no"),
    ]
    return b, qa, dict(cw=cw, pull_d=pull_d, pull_l=pull_l, push_d=push_d, left_is_pull=left_is_pull, units=units)


def fam_parking(rng):
    car = rng.choice([90, 94, 96, 96, 100]); aisle = rng.choice([48, 56, 60, 60, 72, 96])
    van = rng.choice([96, 120, 128, 132, 132, 140])
    n_spaces = rng.choice([2, 3])
    total = car + aisle + van + (car if n_spaces == 3 else 0)
    s = total * IN / 440
    b = HB(s, rng.choice(["dual", "in", "dual"]), rng)
    u = b.u
    x, y0, Lsp = 36, 70, u(216 * IN)
    xs = [x]
    widths = [("car", car), ("aisle", aisle), ("van", van)] + ([("car2", car)] if n_spaces == 3 else [])
    for name, w in widths:
        xs.append(xs[-1] + u(w * IN))
    for i, xx in enumerate(xs):
        b.line(f"st{i}", "outline", xx, y0, xx, y0 + Lsp)
    b.line("curb", "outline", xs[0] - 10, y0 - 8, xs[-1] + 10, y0 - 8)
    for (name, w), xa, xb in zip(widths, xs[:-1], xs[1:]):
        if name == "aisle":
            b.rect("ai", "access-aisle", xa + 2, y0, xb - xa - 4, Lsp)
        else:
            vw = min(u(78 * IN), (xb - xa) * 0.8)
            b.rect(f"v{name}", "vehicle", (xa + xb) / 2 - vw / 2, y0 + 12, vw, Lsp * 0.8)
    dims = {}
    for i, (name, w) in enumerate(widths):
        dims[name] = b.adim(f"st{i}#p2", f"st{i + 1}#p2", "h", 22 if i % 2 == 0 else 50, w)
    b.caption("ACCESSIBLE PARKING", (xs[0] + xs[-1]) / 2, y0 + Lsp + 92)
    _note(b, rng)
    van_ok = (van >= 132 and aisle >= 60) or (van >= 96 and aisle >= 96)
    qa = [
        dict(type="count", kind="num", q="How many vehicle parking spaces (not counting the access aisle) are shown?", a=n_spaces),
        dict(type="value", kind="num", q="What is the width of the access aisle, in mm?", a=mm(aisle)),
        dict(type="comply", kind="yesno", q="ADA 502.2/502.3: a van space must be at least 132 in (3350 mm) wide with a 60 in (1525 mm) aisle, or 96 in (2440 mm) wide with a 96 in aisle. Does the van space comply?",
             a="yes" if van_ok else "no"),
        dict(type="comply", kind="yesno", q="ADA 502.2: car parking spaces must be at least 96 in (2440 mm) wide. Does the car space comply?", a="yes" if car >= 96 else "no"),
    ]
    return b, qa, dict(car=car, aisle=aisle, van=van, n=n_spaces, units=b.units)


def fam_reach(rng):
    d = rng.choice([8, 12, 16, 18, 20, 20, 22, 24, 25, 26])          # obstruction depth (in)
    H = rng.choice([40, 42, 44, 44, 46, 48, 48, 50])                  # reach target height
    s = 60 * IN / 380
    b = HB(s, rng.choice(["dual", "in", "mm"]), rng)
    u = b.u
    wx, fy = 400, 440
    b.rect("wl", "wall", wx, fy - u(60 * IN), 10, u(60 * IN))
    b.line("fl", "floor", 40, fy, wx + 10, fy)
    ch = 34
    b.rect("ctr", "counter", wx - u(d * IN), fy - u(ch * IN), u(d * IN), 8)
    b.rect("ctl", "fixture", wx - 6, fy - u(H * IN) - 6, 6, 12)
    b.rect("wc1", "wheelchair", wx - u(d * IN) - u(30 * IN), fy - u(48 * IN), u(34 * IN), u(48 * IN))
    b.adim("ctr#tl", "ctr#tr", "h", -u((H - ch) * IN) - 20, d, leader=(-60, -22) if u(d * IN) < 40 else None)
    b.adim("fl#p2", "ctl#l", "v", 28, H)
    if rng.random() < 0.5:
        b.text("CONTROL", wx - 40, fy - u(H * IN) + 18, size=10)
    _note(b, rng)
    if d <= 20:
        ok = H <= 48
    elif d <= 25:
        ok = H <= 44
    else:
        ok = False
    qa = [
        dict(type="value", kind="num", q="What is the depth of the obstruction (counter) in front of the wall, in mm?", a=mm(d)),
        dict(type="value", kind="num", q="How high above the floor is the control, in mm?", a=mm(H)),
        dict(type="comply", kind="yesno", q="ADA 308.2.2: over an obstruction up to 20 in (510 mm) deep the high forward reach is 48 in (1220 mm) max; for 20 to 25 in (635 mm) deep it is 44 in (1120 mm) max; deeper is not allowed. Is the control reachable per this rule?",
             a="yes" if ok else "no"),
    ]
    return b, qa, dict(d=d, H=H, units=b.units)


def fam_ramp_elev(rng):
    run = rng.choice([96, 120, 144, 180, 216, 240])                   # in
    rise = rng.choice([6, 8, 10, 12, 15, 18, 20])
    land = rng.choice([48, 54, 60, 60, 66])
    ext = rng.choice([6, 9, 12, 12, 15])
    nts = rng.random() < 0.3
    s = (run + 2 * land) * IN / 420
    b = HB(s, rng.choice(["dual", "in"]), rng)
    u = b.u
    x0, fy = 40, 220
    vis_rise = u(rise * IN) * (rng.uniform(2.0, 3.5) if nts else 1.0)  # NTS: exaggerated slope
    xa, xb = x0 + u(land * IN), x0 + u((land + run) * IN)
    b.line("l1", "floor", x0, fy, xa, fy)
    b.line("rp", "outline", xa, fy, xb, fy - vis_rise)
    b.line("l2", "floor", xb, fy - vis_rise, xb + u(land * IN), fy - vis_rise)
    hr = 60
    b.poly("hr", "handrail", [(xa - u(ext * IN), fy - hr), (xa, fy - hr), (xb, fy - hr - vis_rise), (xb + u(ext * IN), fy - hr - vis_rise)])
    b.adim("rp#p1", "rp#p2", "h", 24, run)
    b.adim("rp#p1", "rp#p2", "v", 14, rise)
    b.adim("hr#p1", "rp#p1", "h", -20, ext, leader=(-30, -26) if u(ext * IN) < 34 else None)
    b.caption("(a) elevation", x0 + 200, 260)
    # plan
    py = 330; w = 44
    b.rect("pl1", "landing", x0, py, u(land * IN), u(w * IN))
    b.rect("prp", "ramp", xa, py, xb - xa, u(w * IN))
    b.rect("pl2", "landing", xb, py, u(land * IN), u(w * IN))
    b.adim("pl1#bl", "pl1#br", "h", 20, land)
    b.caption("(b) plan", x0 + 200, 470)
    if nts:
        b.d.not_to_scale = True
        b.text("NOT TO SCALE", 420, 500, size=10)
    _note(b, rng, x=180, y=500)
    qa = [
        dict(type="value", kind="num", q="What is the rise of the ramp, in mm?", a=mm(rise)),
        dict(type="comply", kind="yesno", q="ADA 405.2: running slope max 1:12. Using the dimensioned rise and run (not the drawn angle), does the ramp comply?",
             a="yes" if run >= 12 * rise else "no"),
        dict(type="comply", kind="yesno", q="ADA 505.10.1: handrails must extend at least 12 in (305 mm) horizontally beyond the top and bottom of the ramp run. Does the bottom extension comply?",
             a="yes" if ext >= 12 else "no"),
        dict(type="comply", kind="yesno", q="ADA 405.7.3: landings must be at least 60 in (1525 mm) long. Does the bottom landing comply?", a="yes" if land >= 60 else "no"),
    ]
    return b, qa, dict(run=run, rise=rise, land=land, ext=ext, nts=nts, units=b.units)


def fam_alcove(rng):
    depth = rng.choice([20, 26, 28, 30, 34]); width = rng.choice([30, 32, 34, 36, 40, 60, 62])
    forward = rng.random() < 0.6
    s = 72 * IN / 330
    b = HB(s, rng.choice(["dual", "in", "mm"]), rng)
    u = b.u
    x0, y0, t = 150, 120, 10
    W, D = u(width * IN), u(depth * IN)
    b.rect("bw", "wall", x0 - t, y0 - t, W + 2 * t, t)
    b.rect("lw", "wall", x0 - t, y0, t, D)
    b.rect("rw2", "wall", x0 + W, y0, t, D)
    b.rect("ow1", "wall", x0 - t - 90, y0 + D - t, 90, t)
    b.rect("ow2", "wall", x0 + W + t, y0 + D - t, 90, t)
    cw, cd = (30, 48) if forward else (48, 30)
    b.rect("cfs", "clear-floor-space", x0 + W / 2 - u(cw * IN) / 2, y0, u(cw * IN), u(cd * IN))
    b.rect("wch", "wheelchair", x0 + W / 2 - u(cw * IN) * 0.4, y0 + 8, u(cw * IN) * 0.8, u(cd * IN) * 0.7)
    b.adim("lw#br", "rw2#bl", "h", max(u(cd * IN) - D, 0) + 40, width)
    b.adim("bw#bl", "lw#bl", "v", -(40), depth)
    b.caption("forward approach" if forward else "parallel approach", x0 + W / 2, 470)
    _note(b, rng)
    if forward:
        ok = depth <= 24 or width >= 36
        rule = "ADA 305.7.1: for a forward approach, an alcove deeper than 24 in (610 mm) must be at least 36 in (915 mm) wide."
    else:
        ok = depth <= 15 or width >= 60
        rule = "ADA 305.7.2: for a parallel approach, an alcove deeper than 15 in (380 mm) must be at least 60 in (1525 mm) wide."
    qa = [
        dict(type="value", kind="num", q="What is the depth of the alcove, in mm?", a=mm(depth)),
        dict(type="comply", kind="yesno", q=rule + " Does the alcove shown comply?", a="yes" if ok else "no"),
    ]
    return b, qa, dict(depth=depth, width=width, forward=forward, units=b.units)


HARD_FAMILIES = dict(wc_multiview=fam_wc_multiview, door_panels=fam_door_panels, parking=fam_parking,
                     reach=fam_reach, ramp_elev=fam_ramp_elev, alcove=fam_alcove)


def hard_style(rng, ood=False):
    st = Style(scale=1.5, lw=rng.choice([1, 2]), wall_solid=rng.random() < 0.7, wall_hatch=rng.choice([5, 6, 7]),
               font_size=rng.choice([12, 13, 14]), blur=rng.choice([0, 0, 0.5]), noise=rng.choice([0, 0, 0.002]))
    if ood:  # scanned-looking
        st.lw, st.blur, st.noise, st.font_size = 3, 0.9, 0.008, 15
    return st


def make_hard_sample(seed, family=None, ood_style=False):
    rng = random.Random(10_000_019 * (seed + 1))
    fam = family or rng.choice(HARD_TRAIN)
    b, qa, meta = HARD_FAMILIES[fam](rng)
    style = hard_style(rng, ood_style)
    img = render(b.d, style)
    return dict(id=f"hard-{fam}-{seed}", family=fam, seed=seed, svg=to_svg(b.d), image=img,
                mm_per_unit=b.s, meta=meta, qa=qa, style=asdict(style), difficulty="hard")
