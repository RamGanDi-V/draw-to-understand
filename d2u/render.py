"""Deterministic rasteriser for D2U-SVG.

Why our own renderer instead of cairosvg/resvg?
* It renders exactly the schema and nothing else, so it doubles as a guard.
* Style is derived from semantics (class -> stroke, hatch, dash). The model
  cannot buy render reward with fat strokes or fills.
* It also draws dimension "furniture" (ticks + extension lines) from the
  `data-from` / `data-to` references, so a wrong binding is visible in the
  overlay, which is what a human reviewer would notice too.
* Pure Pillow + NumPy: identical on Colab, laptops and CI.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schema import Drawing


@dataclass
class Style:
    """Rendering style. The synthetic generator perturbs this to create
    visual variety (and an out-of-distribution test style)."""
    scale: float = 1.0          # pixels per drawing unit
    lw: int = 2                 # base line width
    wall_hatch: int = 7         # hatch spacing for walls
    font_size: int = 14
    dash: int = 6
    tick: int = 5
    ext_gap: int = 3
    noise: float = 0.0          # salt-and-pepper fraction (input images only)
    blur: float = 0.0           # gaussian blur radius (input images only)
    ink: int = 0                # 0 = black
    wall_solid: bool = False    # ADA-style poché walls (filled) instead of hatching
    stipple: int = 5            # dot spacing for access aisles


_FONT_CACHE: dict = {}


def font(size: int):
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = ImageFont.load_default(size=size)
    return _FONT_CACHE[size]


def _dashed(dr, p, q, fill, width, dash, pattern=(1, 1)):
    x1, y1 = p; x2, y2 = q
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1e-6:
        return
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    t, i = 0.0, 0
    seg = [dash * k for k in pattern]
    while t < L:
        s = seg[i % len(seg)]
        if i % 2 == 0:
            e = min(t + s, L)
            dr.line([(x1 + ux * t, y1 + uy * t), (x1 + ux * e, y1 + uy * e)], fill=fill, width=width)
        t += s; i += 1


def _hatch_rect(dr, x0, y0, x1, y1, step, fill, width):
    """45-degree hatching clipped to the rect (computed analytically)."""
    w, h = x1 - x0, y1 - y0
    for c in np.arange(-h, w, step):
        # line y = x - c (in local coords), clip to [0,w]x[0,h]
        xa, ya = max(c, 0), max(-c, 0)
        xb = min(w, h + c); yb = xb - c
        if xb > xa:
            dr.line([(x0 + xa, y0 + ya), (x0 + xb, y0 + yb)], fill=fill, width=width)


def _text(img, dr, xy, text, size, ink, vertical=False, anchor="mb"):
    """Draw text; vertical dimension text is rotated 90 degrees (reads bottom-to-top, as in ADA)."""
    f = font(size)
    if not vertical:
        dr.text(xy, text, fill=ink, font=f, anchor=anchor)
        return
    l, t, r, b = dr.textbbox((0, 0), text, font=f, anchor="lt")
    w, h = r - l + 2, b - t + 2
    tile = Image.new("L", (w, h), 255)
    ImageDraw.Draw(tile).text((1, 1), text, fill=ink, font=f, anchor="lt")
    tile = tile.rotate(90, expand=True)
    # anchor "mb" (text above the line) becomes "left of the point" after rotation
    x, y = xy
    off = (-tile.width, -tile.height // 2) if anchor == "mb" else (0, -tile.height // 2)
    mask = tile.point(lambda v: 255 - v)
    img.paste(ink, (int(x + off[0]), int(y + off[1])), mask)


def _double(dr, p, q, ink, gap):
    L = math.hypot(q[0] - p[0], q[1] - p[1]) or 1
    nx, ny = -(q[1] - p[1]) / L * gap / 2, (q[0] - p[0]) / L * gap / 2
    dr.line([(p[0] + nx, p[1] + ny), (q[0] + nx, q[1] + ny)], fill=ink, width=1)
    dr.line([(p[0] - nx, p[1] - ny), (q[0] - nx, q[1] - ny)], fill=ink, width=1)


def _arrowhead(dr, a, b, ink, size):
    L = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
    ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    dr.polygon([b, (b[0] - ux * size - uy * size * 0.35, b[1] - uy * size + ux * size * 0.35),
                (b[0] - ux * size + uy * size * 0.35, b[1] - uy * size - ux * size * 0.35)], fill=ink)


def _hollow_arrow(dr, p, q, ink, s):
    L = math.hypot(q[0] - p[0], q[1] - p[1]) or 1
    ux, uy = (q[0] - p[0]) / L, (q[1] - p[1]) / L
    nx, ny = -uy, ux
    w, hw, hl = 5 * s, 11 * s, 0.45 * L
    pts = [(p[0] + nx * w, p[1] + ny * w), (q[0] - ux * hl + nx * w, q[1] - uy * hl + ny * w),
           (q[0] - ux * hl + nx * hw, q[1] - uy * hl + ny * hw), q,
           (q[0] - ux * hl - nx * hw, q[1] - uy * hl - ny * hw), (q[0] - ux * hl - nx * w, q[1] - uy * hl - ny * w),
           (p[0] - nx * w, p[1] - ny * w)]
    dr.polygon(pts, outline=ink, width=1)


# --- icons: the SVG stores only a semantic box; the renderer draws the symbol ---
def _icon_toilet(dr, x0, y0, x1, y1, ink, lw, st):
    w, h = x1 - x0, y1 - y0
    if h >= w:   # tank at the top (rear wall above)
        dr.rectangle([x0, y0, x1, y0 + 0.28 * h], outline=ink, width=lw)
        dr.ellipse([x0 + 0.08 * w, y0 + 0.28 * h, x1 - 0.08 * w, y1], outline=ink, width=lw)
        dr.ellipse([x0 + 0.25 * w, y0 + 0.42 * h, x1 - 0.25 * w, y1 - 0.12 * h], outline=ink, width=1)
    else:        # tank on the left
        dr.rectangle([x0, y0, x0 + 0.28 * w, y1], outline=ink, width=lw)
        dr.ellipse([x0 + 0.28 * w, y0 + 0.08 * h, x1, y1 - 0.08 * h], outline=ink, width=lw)


def _icon_toilet_elev(dr, x0, y0, x1, y1, ink, lw, st):
    w, h = x1 - x0, y1 - y0
    dr.rectangle([x0, y0, x0 + 0.22 * w, y0 + 0.55 * h], outline=ink, width=lw)              # tank
    dr.rectangle([x0, y0 + 0.55 * h, x1, y0 + 0.66 * h], outline=ink, width=lw)              # seat
    dr.polygon([(x0 + 0.1 * w, y0 + 0.66 * h), (x1 - 0.1 * w, y0 + 0.66 * h), (x1 - 0.35 * w, y1), (x0 + 0.15 * w, y1)], outline=ink, width=lw)


def _icon_lavatory(dr, x0, y0, x1, y1, ink, lw, st):
    w, h = x1 - x0, y1 - y0
    dr.rectangle([x0, y0, x1, y1], outline=ink, width=lw)
    dr.ellipse([x0 + 0.15 * w, y0 + 0.2 * h, x1 - 0.15 * w, y1 - 0.15 * h], outline=ink, width=1)


def _icon_counter(dr, x0, y0, x1, y1, ink, lw, st):
    dr.rectangle([x0, y0, x1, y1], fill=170, outline=ink, width=lw)


def _icon_vehicle(dr, x0, y0, x1, y1, ink, lw, st):
    w, h = x1 - x0, y1 - y0
    r = 0.18 * min(w, h)
    dr.rounded_rectangle([x0, y0, x1, y1], radius=r, outline=ink, width=lw)
    if h >= w:
        dr.rectangle([x0 + 0.15 * w, y0 + 0.25 * h, x1 - 0.15 * w, y0 + 0.4 * h], outline=ink, width=1)   # windscreen
        dr.rectangle([x0 + 0.15 * w, y1 - 0.22 * h, x1 - 0.15 * w, y1 - 0.12 * h], outline=ink, width=1)
    else:
        dr.rectangle([x0 + 0.25 * w, y0 + 0.15 * h, x0 + 0.4 * w, y1 - 0.15 * h], outline=ink, width=1)
        dr.rectangle([x1 - 0.22 * w, y0 + 0.15 * h, x1 - 0.12 * w, y1 - 0.15 * h], outline=ink, width=1)


def _icon_wheelchair(dr, x0, y0, x1, y1, ink, lw, st):
    w, h = x1 - x0, y1 - y0
    r = 0.32 * min(w, h)
    cx, cy = x0 + 0.45 * w, y1 - r
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ink, width=lw)                      # wheel
    dr.ellipse([x1 - 0.12 * w, y1 - 0.12 * w, x1 - 0.02 * w, y1 - 0.02 * w], outline=ink, width=1)
    dr.line([(x0 + 0.2 * w, y0 + 0.15 * h), (x0 + 0.2 * w, y0 + 0.55 * h), (x1 - 0.1 * w, y0 + 0.55 * h)], fill=ink, width=lw)
    hx, hy = x0 + 0.38 * w, y0 + 0.08 * h                                                    # occupant
    dr.ellipse([hx - 0.08 * w, hy - 0.06 * h, hx + 0.08 * w, hy + 0.06 * h], outline=ink, width=1)
    dr.line([(hx, hy + 0.06 * h), (hx, y0 + 0.5 * h), (x1 - 0.2 * w, y0 + 0.5 * h), (x1 - 0.15 * w, y1 - 0.1 * h)], fill=ink, width=1)
    dr.line([(hx, y0 + 0.25 * h), (x1 - 0.05 * w, y0 + 0.2 * h)], fill=ink, width=1)          # reaching arm


def _icon_person(dr, x0, y0, x1, y1, ink, lw, st):
    w, h = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    dr.ellipse([cx - 0.18 * w, y0, cx + 0.18 * w, y0 + 0.12 * h], outline=ink, width=1)
    dr.line([(cx, y0 + 0.12 * h), (cx, y0 + 0.55 * h)], fill=ink, width=1)
    dr.line([(cx, y0 + 0.55 * h), (x0 + 0.15 * w, y1)], fill=ink, width=1)
    dr.line([(cx, y0 + 0.55 * h), (x1 - 0.15 * w, y1)], fill=ink, width=1)
    dr.line([(x0, y0 + 0.4 * h), (cx, y0 + 0.2 * h), (x1, y0 + 0.4 * h)], fill=ink, width=1)


def _icon_aisle(dr, x0, y0, x1, y1, ink, lw, st):
    step = st.stipple * st.scale
    y = y0 + step / 2
    i = 0
    while y < y1:
        x = x0 + (step / 2 if i % 2 else step)
        while x < x1:
            dr.point((x, y), fill=ink)
            x += step
        y += step / 1.5; i += 1
    dr.rectangle([x0, y0, x1, y1], outline=ink, width=1)


ICONS = {"toilet": _icon_toilet, "toilet-elev": _icon_toilet_elev, "lavatory": _icon_lavatory, "counter": _icon_counter,
         "vehicle": _icon_vehicle, "wheelchair": _icon_wheelchair, "person": _icon_person, "access-aisle": _icon_aisle}


def render(d: Drawing, style: Style | None = None, with_text: bool = True, size: int | None = None) -> Image.Image:
    """Render a Drawing to a grayscale PIL image (white background)."""
    st = style or Style()
    s = st.scale
    W, H = int(round(d.width * s)), int(round(d.height * s))
    img = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(img)
    ink = st.ink
    P = lambda x, y: (x * s, y * s)
    lw = max(1, int(round(st.lw * s)))

    for sh in d.shapes:
        g = sh.geom
        if sh.kind == "rect":
            x0, y0 = P(g["x"], g["y"]); x1, y1 = P(g["x"] + g["width"], g["y"] + g["height"])
            if sh.cls == "wall":
                if st.wall_solid:
                    dr.rectangle([x0, y0, x1, y1], fill=ink)
                else:
                    _hatch_rect(dr, x0, y0, x1, y1, st.wall_hatch * s, ink, max(1, lw // 2))
                    dr.rectangle([x0, y0, x1, y1], outline=ink, width=lw)
            elif sh.cls in ICONS:
                ICONS[sh.cls](dr, x0, y0, x1, y1, ink, lw, st)
            elif sh.cls == "clear-floor-space":
                for p, q in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
                    _dashed(dr, p, q, ink, max(1, lw // 2 + 1), st.dash * s)
            elif sh.cls in ("ramp", "landing"):
                dr.rectangle([x0, y0, x1, y1], outline=ink, width=lw)
                if sh.cls == "ramp":  # direction arrow along the long side
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    if (x1 - x0) >= (y1 - y0):
                        dr.line([(x0 + 10 * s, cy), (x1 - 10 * s, cy)], fill=ink, width=1)
                        dr.polygon([(x1 - 10 * s, cy), (x1 - 18 * s, cy - 4 * s), (x1 - 18 * s, cy + 4 * s)], fill=ink)
                    else:
                        dr.line([(cx, y0 + 10 * s), (cx, y1 - 10 * s)], fill=ink, width=1)
                        dr.polygon([(cx, y1 - 10 * s), (cx - 4 * s, y1 - 18 * s), (cx + 4 * s, y1 - 18 * s)], fill=ink)
            else:
                dr.rectangle([x0, y0, x1, y1], outline=ink, width=lw)
        elif sh.kind == "line":
            p, q = P(g["x1"], g["y1"]), P(g["x2"], g["y2"])
            if sh.cls == "centerline":
                _dashed(dr, p, q, ink, 1, st.dash * s, pattern=(2, 0.6, 0.4, 0.6))
            elif sh.cls == "grab-bar":
                dr.line([p, q], fill=ink, width=lw * 3)
            elif sh.cls == "opening":
                dr.line([p, q], fill=ink, width=1)
            elif sh.cls == "floor":
                dr.line([p, q], fill=ink, width=lw * 3)
            elif sh.cls == "handrail":
                _double(dr, p, q, ink, max(2, lw * 1.5))
            elif sh.cls == "approach-arrow":
                _hollow_arrow(dr, p, q, ink, s)
            else:
                dr.line([p, q], fill=ink, width=lw)
        elif sh.kind == "circle":
            cx, cy = P(g["cx"], g["cy"]); r = g["r"] * s
            dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ink, width=lw)
        elif sh.kind == "polyline":
            pts = [P(*p) for p in g["points"]]
            if sh.cls == "door-swing":
                for a, b in zip(pts[:-1], pts[1:]):
                    _dashed(dr, a, b, ink, 1, 3 * s)
            elif sh.cls == "leader":
                dr.line(pts, fill=ink, width=1)
                _arrowhead(dr, pts[-2], pts[-1], ink, 5 * s)
            elif sh.cls == "handrail":
                for a, b in zip(pts[:-1], pts[1:]):
                    _double(dr, a, b, ink, max(2, lw * 1.5))
            else:
                dr.line(pts, fill=ink, width=lw)

    # dimensions: dim line + ticks + extension lines from referenced anchors
    for k in d.dims:
        if k.line is None:
            continue
        x1, y1, x2, y2 = k.line
        p, q = P(x1, y1), P(x2, y2)
        dr.line([p, q], fill=ink, width=1)
        L = math.hypot(q[0] - p[0], q[1] - p[1]) or 1.0
        ux, uy = (q[0] - p[0]) / L, (q[1] - p[1]) / L
        nx, ny = -uy, ux
        t = st.tick * s
        for (cx, cy) in (p, q):  # architectural 45-degree ticks
            dr.line([(cx - (ux + nx) * t * 0.7, cy - (uy + ny) * t * 0.7),
                     (cx + (ux + nx) * t * 0.7, cy + (uy + ny) * t * 0.7)], fill=ink, width=max(1, lw))
        for ref, end in ((k.ref_from, p), (k.ref_to, q)):
            _, a = d.resolve(ref)
            if a is None:
                continue
            ax, ay = P(*a)
            # extension line: from anchor (with a small gap) to the dim-line end, slightly overshooting
            dx, dy = end[0] - ax, end[1] - ay
            D = math.hypot(dx, dy)
            if D < 2:
                continue
            gx, gy = dx / D, dy / D
            g0 = st.ext_gap * s
            dr.line([(ax + gx * g0, ay + gy * g0), (end[0] + gx * 3 * s, end[1] + gy * 3 * s)], fill=ink, width=1)
        vertical = abs(q[1] - p[1]) > abs(q[0] - p[0])
        if with_text and k.text and k.text_xy:
            _text(img, dr, P(*k.text_xy), k.text, max(6, int(st.font_size * s)), ink, vertical, "mb")
        if with_text and k.text2 and k.text2_xy:
            _text(img, dr, P(*k.text2_xy), k.text2, max(6, int(st.font_size * s * 0.72)), ink, vertical, "mt")

    if with_text:
        for t in d.texts:
            tx, ty = P(*t.xy)
            dr.text((tx, ty), t.text, fill=ink, font=font(max(6, int(t.size * s * st.font_size / 14))), anchor="mm")

    if st.blur > 0:
        from PIL import ImageFilter
        img = img.filter(ImageFilter.GaussianBlur(st.blur))
    if st.noise > 0:
        a = np.array(img)
        rng = np.random.default_rng(abs(hash((W, H, st.noise))) % 2**32)
        m = rng.random(a.shape) < st.noise
        a[m] = rng.choice([0, 255], size=m.sum())
        img = Image.fromarray(a)
    if size is not None and img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return img


def ink_mask(img: Image.Image, thresh: int = 160) -> np.ndarray:
    """Binary mask of 'ink' pixels (True where drawn)."""
    a = np.asarray(img.convert("L"))
    return a < thresh
