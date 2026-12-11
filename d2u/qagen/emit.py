"""Plan (mm, y up) -> plan-SVG elements in image pixels, with a map element -> plan id.

The training image is plansvg.render(plansvg.parse(svg)), i.e. rendered from the GT SVG.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .model import EXT
from .plansvg import CODE_OF, _i, panel_width, write


@dataclass
class TileStyle:
    canvas: int = 768          # square image side (px)
    text_px: float = 9.0
    density: float = 1.0       # 0 rooms/doors/windows, 1 + symbols/dims/grid, 2 + furniture
    panel: bool = True         # legend + door schedule on the right
    wall: str = "solid"        # solid | outline (OOD style)
    pad: int = 8

    def as_dict(self):
        return asdict(self)


def fit(plan, st: TileStyle):
    x0, y0, x1, y1 = plan.bbox
    m = 3800 if st.density >= 1 else 900          # dims + grid bubbles live outside the walls
    avail_w = st.canvas - (panel_width(st.text_px) if st.panel else 0) - 2 * st.pad
    avail_h = st.canvas - 2 * st.pad
    s = min(avail_w / (x1 - x0 + 2 * m), avail_h / (y1 - y0 + 2 * m))   # px per mm
    ox = st.pad + (avail_w - (x1 - x0 + 2 * m) * s) / 2
    oy = st.pad + (avail_h - (y1 - y0 + 2 * m) * s) / 2

    def P(p):
        return (ox + (p[0] - x0 + m) * s, oy + (y1 + m - p[1]) * s)
    return P, s


def emit(plan, st: TileStyle, P=None, s=None):
    """Returns (svg_string, element_ids, px_per_m). element_ids[i] = plan id of element i."""
    if P is None:
        P, s = fit(plan, st)
    els, ids = [], []

    def add(tag, a, pid, txt=None):
        els.append((tag, a, txt)); ids.append(pid)

    x0, y0, x1, y1 = plan.bbox
    if st.density >= 1 and plan.grid:
        for lab, gx in plan.grid.get("x", []):
            a, b = P((gx, y1 + 3000)), P((gx, y0 - 900))
            add("line", dict(**{"class": "grid"}, x1=_i(a[0]), y1=_i(a[1]), x2=_i(b[0]), y2=_i(b[1]), **{"data-label": lab}), f"grid_{lab}")
        for lab, gy in plan.grid.get("y", []):
            a, b = P((x0 - 3000, gy)), P((x1 + 900, gy))
            add("line", dict(**{"class": "grid"}, x1=_i(a[0]), y1=_i(a[1]), x2=_i(b[0]), y2=_i(b[1]), **{"data-label": lab}), f"grid_{lab}")
    if st.density >= 2:
        for sy in plan.symbols:
            if sy.kind == "furniture:desk" and sy.poly:
                xs = [P(p)[0] for p in sy.poly]; ys = [P(p)[1] for p in sy.poly]
                add("rect", {"class": "desk", "x": _i(min(xs)), "y": _i(min(ys)), "width": _i(max(xs) - min(xs)),
                             "height": _i(max(ys) - min(ys))}, sy.id)
    wl = plan.meta.get("wall_lines")
    if wl:                                     # synthetic: compact centre lines, openings cut by the renderer
        for k, (p, q, t) in enumerate(wl):
            a, b = P(p), P(q)
            add("line", {"class": "wall", "x1": _i(a[0]), "y1": _i(a[1]), "x2": _i(b[0]), "y2": _i(b[1]),
                         "data-t": _i(max(2, t * s))}, f"wall{k}")
    for k, w in enumerate([] if wl else plan.walls):
        pts = [P(p) for p in w]
        xs = sorted({round(x) for x, _ in pts}); ys = sorted({round(y) for _, y in pts})
        if len(w) == 4 and len(xs) == 2 and len(ys) == 2:
            add("rect", {"class": "wall", "x": xs[0], "y": ys[0], "width": max(1, xs[1] - xs[0]), "height": max(1, ys[1] - ys[0])}, f"wall{k}")
        else:
            add("polygon", {"class": "wall", "points": " ".join(f"{_i(x)},{_i(y)}" for x, y in pts)}, f"wall{k}")
    for wd in plan.windows.values():
        u = (math.cos(wd.angle), math.sin(wd.angle))
        a = P((wd.center[0] - u[0] * wd.width / 2, wd.center[1] - u[1] * wd.width / 2))
        b = P((wd.center[0] + u[0] * wd.width / 2, wd.center[1] + u[1] * wd.width / 2))
        attrs = {"class": "window", "x1": _i(a[0]), "y1": _i(a[1]), "x2": _i(b[0]), "y2": _i(b[1])}
        if not wl:
            attrs["data-t"] = _i(max(2, wd.thickness * s))
        add("line", attrs, wd.id)
    for d in plan.doors.values():
        u = (math.cos(d.angle), math.sin(d.angle))
        hw = d.width / 2
        h = (d.center[0] + d.hinge * u[0] * hw, d.center[1] + d.hinge * u[1] * hw)
        o = (d.center[0] - d.hinge * u[0] * hw, d.center[1] - d.hinge * u[1] * hw)
        n = (-u[1] * d.swing, u[0] * d.swing)
        H, O = P(h), P(o)
        leaf = P((h[0] + n[0] * d.width, h[1] + n[1] * d.width))
        ux, uy = O[0] - H[0], O[1] - H[1]
        left = (uy, -ux)                                    # left normal in image coords
        sw = "l" if (leaf[0] - H[0]) * left[0] + (leaf[1] - H[1]) * left[1] > 0 else "r"
        fire = d.fire_rating.split()[0] if d.fire_rating not in ("-", "") else "-"
        add("line", {"class": "door", "x1": _i(H[0]), "y1": _i(H[1]), "x2": _i(O[0]), "y2": _i(O[1]),
                     "data-tag": d.tag, "data-w": d.width, "data-fire": fire, "data-swing": sw}, d.id)
    if st.density >= 1:
        for sy in plan.symbols:
            if sy.kind in CODE_OF:
                c = P(sy.pos)
                add("circle", {"class": CODE_OF[sy.kind], "cx": _i(c[0]), "cy": _i(c[1])}, sy.id)
    for r in plan.rooms.values():
        lp = r.label_pos
        if lp is None:
            c = r.shape.representative_point(); lp = (c.x, c.y)
        c = P(lp)
        add("text", {"class": "room", "x": _i(c[0]), "y": _i(c[1]), "data-name": r.name.upper()}, r.id, r.id)
    if st.density >= 1:
        for dm in plan.dims:
            a, b = P(dm.p1), P(dm.p2)
            attrs = {"class": "dim", "x1": _i(a[0]), "y1": _i(a[1]), "x2": _i(b[0]), "y2": _i(b[1]),
                     "data-v": dm.value, "data-off": _i(dm.offset * s)}
            if dm.prefix.startswith("CLR"):
                attrs["data-clr"] = "1"
            add("line", attrs, dm.id)
    svg = write(els, st.canvas, st.canvas, st.text_px, panel=st.panel and any(True for _ in plan.doors), wall=st.wall)
    return svg, ids, s * 1000.0

