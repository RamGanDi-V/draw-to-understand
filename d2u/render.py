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
                _hatch_rect(dr, x0, y0, x1, y1, st.wall_hatch * s, ink, max(1, lw // 2))
                dr.rectangle([x0, y0, x1, y1], outline=ink, width=lw)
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
        if with_text and k.text and k.text_xy:
            tx, ty = P(*k.text_xy)
            dr.text((tx, ty), k.text, fill=ink, font=font(max(6, int(st.font_size * s))), anchor="mb")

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
