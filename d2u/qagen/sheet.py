"""Render a Plan to a drawing sheet (PIL image) AND its semantic SVG ground truth
from the same primitive calls, so the two can never disagree.

Difficulty knobs (all in SheetStyle):
  px_per_m   drawing scale in pixels per metre (small = tiny symbols/text)
  text_px    annotation text height in pixels (tags, dims, room labels)
  density    0 = rooms/doors only, 1 = + symbols/dims/grid, 2 = + furniture clutter/notes/areas
  schedule   "panel" (door schedule on the same sheet), "sheet" (separate image), None
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont

from .model import EXT, Plan

LEGEND = {
    "smoke_detector": "SMOKE DETECTOR",
    "extinguisher": "FIRE EXTINGUISHER",
    "outlet": "DUPLEX OUTLET",
    "sprinkler": "SPRINKLER HEAD",
}

_FONTS: dict = {}


def _font(px):
    px = max(4, int(round(px)))
    if px not in _FONTS:
        _FONTS[px] = ImageFont.load_default(size=px)
    return _FONTS[px]


@dataclass
class SheetStyle:
    px_per_m: float = 40.0
    text_px: float = 12.0
    density: float = 1.0
    schedule: str | None = "panel"
    legend: bool = True
    wall_ink: str = "#222222"
    line_px: float = 1.5
    symbol_mm: float = 380.0          # symbol size in mm (scales with px_per_m)
    min_symbol_px: float = 4.0
    sheet_no: str = "A-101"
    title: str = "FLOOR PLAN"
    highlight: dict = field(default_factory=dict)   # element id -> colour (DeepGeoCAD-style target marking)


class Canvas:
    """Draws on a PIL image and records the same primitives as SVG."""

    def __init__(self, w, h):
        self.w, self.h = int(w), int(h)
        self.img = Image.new("RGB", (self.w, self.h), "white")
        self.dr = ImageDraw.Draw(self.img)
        self.svg = []
        self.boxes = {}           # element id -> pixel bbox
        self._stack = []

    # ---- grouping (semantic layer of the SVG GT)
    @contextmanager
    def group(self, cls, gid=None, **data):
        attrs = f' class="{cls}"' + (f' id="{escape(gid)}"' if gid else "")
        for k, v in data.items():
            attrs += f' data-{k.replace("_", "-")}="{escape(str(v))}"'
        self.svg.append(f"<g{attrs}>")
        self._stack.append((gid, []))
        try:
            yield
        finally:
            gid_, pts = self._stack.pop()
            self.svg.append("</g>")
            if gid_ and pts:
                xs, ys = zip(*pts)
                self.boxes[gid_] = (min(xs), min(ys), max(xs), max(ys))
                if self._stack:
                    self._stack[-1][1].extend(pts)

    def _track(self, pts):
        if self._stack:
            self._stack[-1][1].extend(pts)

    # ---- primitives (pixel coordinates)
    def line(self, p, q, color="black", width=1.0, dash=None):
        self._track([p, q])
        w = max(1, int(round(width)))
        if dash:
            _dashed(self.dr, p, q, color, w, dash)
        else:
            self.dr.line([p, q], fill=color, width=w)
        da = f' stroke-dasharray="{",".join(str(d) for d in dash)}"' if dash else ""
        self.svg.append(f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" '
                        f'stroke="{color}" stroke-width="{width:.2f}"{da}/>')

    def polyline(self, pts, color="black", width=1.0):
        self._track(pts)
        self.dr.line(pts, fill=color, width=max(1, int(round(width))))
        s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.svg.append(f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="{width:.2f}"/>')

    def polygon(self, pts, fill=None, outline=None, width=1.0):
        self._track(pts)
        self.dr.polygon(pts, fill=fill, outline=outline, width=max(1, int(round(width))) if outline else 0)
        s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.svg.append(f'<polygon points="{s}" fill="{fill or "none"}" stroke="{outline or "none"}" '
                        f'stroke-width="{width:.2f}"/>')

    def circle(self, c, r, fill=None, outline="black", width=1.0):
        self._track([(c[0] - r, c[1] - r), (c[0] + r, c[1] + r)])
        self.dr.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=fill, outline=outline,
                        width=max(1, int(round(width))))
        self.svg.append(f'<circle cx="{c[0]:.1f}" cy="{c[1]:.1f}" r="{r:.1f}" fill="{fill or "none"}" '
                        f'stroke="{outline or "none"}" stroke-width="{width:.2f}"/>')

    def text(self, xy, s, px, anchor="mm", color="black", rot=0):
        f = _font(px)
        x, y = xy
        if rot == 0:
            self.dr.text((x, y), s, font=f, fill=color, anchor=anchor)
            bb = self.dr.textbbox((x, y), s, font=f, anchor=anchor)
        else:   # 90 deg counter-clockwise, centred on xy
            bb0 = f.getbbox(s)
            tw, th = bb0[2] - bb0[0] + 2, bb0[3] - bb0[1] + 2
            tmp = Image.new("L", (tw, th), 0)
            ImageDraw.Draw(tmp).text((tw / 2, th / 2), s, font=f, fill=255, anchor="mm")
            tmp = tmp.rotate(90, expand=True)
            ox, oy = int(x - tmp.width / 2), int(y - tmp.height / 2)
            self.img.paste(Image.new("RGB", tmp.size, color), (ox, oy), tmp)
            bb = (ox, oy, ox + tmp.width, oy + tmp.height)
        self._track([(bb[0], bb[1]), (bb[2], bb[3])])
        ta = {"l": "start", "m": "middle", "r": "end"}[anchor[0]]
        tr = f' transform="rotate(-90 {x:.1f} {y:.1f})"' if rot else ""
        self.svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{px:.1f}" text-anchor="{ta}" '
                        f'dominant-baseline="middle"{tr}>{escape(s)}</text>')
        return bb

    def to_svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'width="{self.w}" height="{self.h}">\n' + "\n".join(self.svg) + "\n</svg>")


def _dashed(dr, p, q, fill, width, pattern):
    x1, y1 = p; x2, y2 = q
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1e-6:
        return
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    t, i = 0.0, 0
    while t < L:
        s = pattern[i % len(pattern)]
        if i % 2 == 0:
            e = min(L, t + s)
            dr.line([(x1 + ux * t, y1 + uy * t), (x1 + ux * e, y1 + uy * e)], fill=fill, width=width)
        t += s; i += 1


# =============================================================================
def render(plan: Plan, style: SheetStyle | None = None):
    """Returns {"sheets": [{"name", "image", "svg", "boxes"}], "style": style}."""
    st = style or SheetStyle()
    s = st.px_per_m / 1000.0                      # px per mm
    x0, y0, x1, y1 = plan.bbox
    margin = 4600                                 # mm around the plan for dims / grid bubbles
    tp = st.text_px
    panel_w = int(max(260, tp * 26)) if (st.schedule == "panel" or st.legend) else 0
    W = int((x1 - x0 + 2 * margin) * s) + panel_w + 20
    plan_h = int((y1 - y0 + 2 * margin) * s)
    n_door = len(plan.doors)
    panel_h = (n_door + 3) * tp * 1.7 + (len(LEGEND) + 2) * tp * 2.0 + tp * 8 if panel_w else 0
    H = int(max(plan_h, panel_h) + tp * 4)
    cv = Canvas(W, H)

    def P(p):   # world mm -> pixel
        return ((p[0] - x0 + margin) * s, (y1 + margin - p[1]) * s)

    lw = st.line_px
    sym_px = max(st.min_symbol_px, st.symbol_mm * s)
    dens = st.density
    hl = st.highlight

    # ---- grid (bottom layer)
    if dens >= 1 and plan.grid:
        with cv.group("grid"):
            for lab, gx in plan.grid.get("x", []):
                a, b = P((gx, y1 + 3000)), P((gx, y0 - 900))
                cv.line(a, b, "#9a9a9a", 0.8, dash=(10, 3, 2, 3))
                cv.circle(P((gx, y1 + 3600)), max(5, tp * 0.9), outline="#555555", width=1)
                cv.text(P((gx, y1 + 3600)), lab, tp * 0.95, color="#333333")
            for lab, gy in plan.grid.get("y", []):
                a, b = P((x0 - 3000, gy)), P((x1 + 900, gy))
                cv.line(a, b, "#9a9a9a", 0.8, dash=(10, 3, 2, 3))
                cv.circle(P((x0 - 3600, gy)), max(5, tp * 0.9), outline="#555555", width=1)
                cv.text(P((x0 - 3600, gy)), lab, tp * 0.95, color="#333333")

    # ---- rooms (outline only in the SVG GT: thin, light)
    for r in plan.rooms.values():
        with cv.group("room", r.id, number=r.id, name=r.name, kind=r.kind):
            cv.polygon([P(p) for p in r.poly], fill=hl.get(r.id), outline="#d0d0d0", width=0.6)

    # ---- furniture clutter
    if dens >= 2:
        for sy in plan.symbols:
            if not sy.kind.startswith("furniture"):
                continue
            with cv.group("furniture", sy.id, kind=sy.kind.split(":")[1], room=sy.room):
                if sy.poly:
                    cv.polygon([P(p) for p in sy.poly], outline="#808080", width=0.8)
                else:
                    cv.circle(P(sy.pos), max(2, sy.size * s / 2), outline="#808080", width=0.8)

    # ---- walls
    with cv.group("walls"):
        for i, w in enumerate(plan.walls):
            with cv.group("wall", f"wall{i}"):
                cv.polygon([P(p) for p in w], fill=st.wall_ink, outline=st.wall_ink, width=0.5)

    # ---- windows
    for wd in plan.windows.values():
        u = (math.cos(wd.angle), math.sin(wd.angle))
        n = (-u[1], u[0])
        c, hw, ht = wd.center, wd.width / 2, wd.thickness / 2
        corners = [(c[0] + a * u[0] * hw + b * n[0] * ht, c[1] + a * u[1] * hw + b * n[1] * ht)
                   for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        with cv.group("window", wd.id, room=wd.room, width=wd.width):
            cv.polygon([P(p) for p in corners], fill="white", outline="black", width=lw * 0.7)
            cv.line(P((c[0] - u[0] * hw, c[1] - u[1] * hw)), P((c[0] + u[0] * hw, c[1] + u[1] * hw)), "black", lw * 0.6)

    # ---- doors
    for d in plan.doors.values():
        u = (math.cos(d.angle), math.sin(d.angle))
        n = (-u[1] * d.swing, u[0] * d.swing)
        hw = d.width / 2
        h = (d.center[0] + d.hinge * u[0] * hw, d.center[1] + d.hinge * u[1] * hw)
        back = (-d.hinge * u[0], -d.hinge * u[1])
        leaf_end = (h[0] + n[0] * d.width, h[1] + n[1] * d.width)
        arc = [(h[0] + d.width * (math.cos(t) * back[0] + math.sin(t) * n[0]),
                h[1] + d.width * (math.cos(t) * back[1] + math.sin(t) * n[1]))
               for t in [k * (math.pi / 2) / 16 for k in range(17)]]
        col = hl.get(d.id, "black")
        with cv.group("door", d.id, tag=d.tag, width=d.width, rooms="|".join(d.rooms)):
            cv.line(P(h), P(leaf_end), col, lw * 1.2)
            cv.polyline([P(p) for p in arc], col, lw * 0.6)
            # door tag on the side opposite the swing
            if dens >= 0.5:
                off = d.thickness / 2 + 420
                tc = (d.center[0] - n[0] * off, d.center[1] - n[1] * off)
                r_px = max(tp * 1.25, 6)
                cv.circle(P(tc), r_px, fill="white", outline=col, width=0.9)
                cv.text(P(tc), d.tag, tp * 0.85, color=col)

    # ---- symbols
    if dens >= 1:
        for sy in plan.symbols:
            if sy.kind not in LEGEND:
                continue
            with cv.group("symbol", sy.id, kind=sy.kind, room=sy.room):
                _symbol(cv, P(sy.pos), sy.kind, sym_px / 2, hl.get(sy.id, "black"))

    # ---- room labels
    for r in plan.rooms.values():
        lp = getattr(r, "label_pos", None)
        if lp is None:
            c = r.shape.representative_point()
            lp = (c.x, c.y)
        cx, cy = P(lp)
        with cv.group("room-tag", f"tag_{r.id}", room=r.id):
            cv.text((cx, cy - tp * 0.75), r.name.upper(), tp)
            bb = cv.text((cx, cy + tp * 0.75), r.id, tp)
            cv.polygon([(bb[0] - 3, bb[1] - 2), (bb[2] + 3, bb[1] - 2), (bb[2] + 3, bb[3] + 2), (bb[0] - 3, bb[3] + 2)],
                       outline="black", width=0.8)
            if dens >= 2:
                cv.text((cx, cy + tp * 2.2), f"{r.area_m2:.1f} m2", tp * 0.8, color="#444444")

    # ---- dimensions
    if dens >= 1:
        for dm in plan.dims:
            with cv.group("dim", dm.id, value=dm.value, binds=":".join(dm.binds)):
                _dim(cv, P, dm, tp, s, hl.get(dm.id, "black"))

    # ---- notes (distractor text with numbers)
    if dens >= 2:
        notes = ["GENERAL NOTES:", "1. ALL DIMENSIONS IN MM.", "2. DIMS TO WALL CENTRE LINES UNLESS NOTED CLR.",
                 "3. DOOR TAGS REFER TO DOOR SCHEDULE.", "4. VERIFY ALL DIMENSIONS ON SITE."]
        with cv.group("notes"):
            for i, t in enumerate(notes):
                cv.text((10, plan_h - tp * (len(notes) - i) * 1.4), t, tp * 0.85, anchor="lm")

    sheets = []
    # ---- panel: legend, schedule, title block
    px = int((x1 - x0 + 2 * margin) * s) + 10
    ypos = tp * 2
    if st.legend and dens >= 1:
        with cv.group("legend"):
            cv.text((px, ypos), "LEGEND", tp * 1.1, anchor="lm"); ypos += tp * 2
            for k, lab in LEGEND.items():
                _symbol(cv, (px + tp, ypos), k, max(tp * 0.6, 4), "black")
                cv.text((px + tp * 2.6, ypos), lab, tp * 0.9, anchor="lm"); ypos += tp * 2
        ypos += tp
    if st.schedule == "panel":
        _schedule(cv, plan, (px, ypos), tp)
    with cv.group("title-block"):
        cv.text((W - 10, H - tp * 2.8), st.title, tp * 1.2, anchor="rm")
        cv.text((W - 10, H - tp * 1.2), f"SHEET {st.sheet_no}   ({plan.name})", tp, anchor="rm")
    sheets.append(dict(name=st.sheet_no, image=cv.img, svg=cv.to_svg(), boxes=cv.boxes))

    if st.schedule == "sheet":
        rows = len(plan.doors) + 4
        cv2 = Canvas(int(tp * 30), int(rows * tp * 1.7 + tp * 6))
        _schedule(cv2, plan, (10, tp * 2), tp)
        cv2.text((cv2.w - 10, cv2.h - tp * 1.2), "SHEET A-601  DOOR SCHEDULE", tp, anchor="rm")
        sheets.append(dict(name="A-601", image=cv2.img, svg=cv2.to_svg(), boxes=cv2.boxes))
    return dict(sheets=sheets, style=st)


def _symbol(cv, c, kind, r, col):
    x, y = c
    if kind == "smoke_detector":
        cv.circle(c, r, outline=col, width=1)
        cv.circle(c, max(1, r * 0.35), fill=col, outline=col, width=1)
    elif kind == "extinguisher":
        cv.polygon([(x, y - r), (x + r * 0.9, y + r * 0.7), (x - r * 0.9, y + r * 0.7)], fill=col, outline=col)
    elif kind == "outlet":
        cv.circle(c, r * 0.7, outline=col, width=1)
        cv.line((x - r * 1.1, y - r * 0.3), (x + r * 1.1, y - r * 0.3), col, 1)
        cv.line((x - r * 1.1, y + r * 0.3), (x + r * 1.1, y + r * 0.3), col, 1)
    elif kind == "sprinkler":
        cv.circle(c, r, outline=col, width=1)
        k = r * 0.7
        cv.line((x - k, y - k), (x + k, y + k), col, 1)
        cv.line((x - k, y + k), (x + k, y - k), col, 1)


def _dim(cv, P, dm, tp, s, col):
    (ax, ay), (bx, by) = dm.p1, dm.p2
    L = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / L, (by - ay) / L
    nx, ny = -uy, ux
    o = dm.offset
    a2, b2 = (ax + nx * o, ay + ny * o), (bx + nx * o, by + ny * o)
    if abs(o) > 1:
        sg = 1 if o > 0 else -1
        for p, q in ((dm.p1, a2), (dm.p2, b2)):
            st_ = (p[0] + nx * sg * 150, p[1] + ny * sg * 150)
            en = (q[0] + nx * sg * 200, q[1] + ny * sg * 200)
            cv.line(P(st_), P(en), col, 0.7)
    cv.line(P(a2), P(b2), col, 0.8)
    t = 130
    for q in (a2, b2):   # architectural 45-degree ticks
        cv.line(P((q[0] - (ux + nx) * t, q[1] - (uy + ny) * t)), P((q[0] + (ux + nx) * t, q[1] + (uy + ny) * t)), col, 1.2)
    mid = ((a2[0] + b2[0]) / 2, (a2[1] + b2[1]) / 2)
    vertical = abs(ux) < 0.5
    side = 1 if (o >= 0 or abs(o) < 1) else -1
    gap = tp * 0.75 / s
    tpos = (mid[0] + nx * gap * side, mid[1] + ny * gap * side)
    if abs(o) < 1:            # inside dims: text beside the line
        tpos = (mid[0] + nx * gap, mid[1] + ny * gap)
    label = f"{dm.prefix}{dm.value}"
    cv.text(P(tpos), label, tp * 0.9, color=col, rot=90 if vertical else 0)


def _schedule(cv, plan, xy, tp):
    x, y = xy
    cols = [("TAG", 4), ("TYPE", 7), ("WIDTH", 6), ("HEIGHT", 6), ("FIRE", 6)]
    cw = tp * 0.62
    with cv.group("schedule"):
        cv.text((x, y), "DOOR SCHEDULE", tp * 1.1, anchor="lm")
        y += tp * 1.8
        xx = x
        for name, w in cols:
            cv.text((xx, y), name, tp * 0.85, anchor="lm"); xx += w * cw * 1.25
        total_w = xx - x
        cv.line((x, y + tp * 0.8), (x + total_w, y + tp * 0.8), "black", 1)
        y += tp * 1.7
        for d in sorted(plan.doors.values(), key=lambda d: d.tag):
            typ = "EXT" if EXT in d.rooms else ("SGL" if d.width < 1100 else "DBL")
            vals = [d.tag, typ, str(d.width), str(d.height), d.fire_rating]
            xx = x
            with cv.group("schedule-row", f"row_{d.tag}", tag=d.tag):
                for (name, w), v in zip(cols, vals):
                    cv.text((xx, y), v, tp * 0.85, anchor="lm"); xx += w * cw * 1.25
            cv.line((x, y + tp * 0.8), (x + total_w, y + tp * 0.8), "#999999", 0.6)
            y += tp * 1.7
