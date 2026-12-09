"""D2U-SVG v0: the semantic SVG schema the model must produce.

Design goals
------------
* Small and explicit, so a 2-4B VLM can emit it in < 1k tokens.
* Every visual mark carries meaning (`class`), every dimension carries its
  written value (`data-value`) and what it measures (`data-from`, `data-to`).
* Style (stroke width, hatching, arrow ticks, extension lines) is NOT the
  model's job: the renderer derives it from the semantics. This removes a whole
  family of reward hacks (e.g. fat strokes that cover the reference image).

Example
-------
<svg viewBox="0 0 512 512">
  <rect id="w1" class="wall" x="40" y="40" width="430" height="12"/>
  <rect id="cfs" class="clear-floor-space" x="150" y="60" width="122" height="196"/>
  <g id="d1" class="dim" data-value="760" data-from="cfs#tl" data-to="cfs#tr">
    <line x1="150" y1="290" x2="272" y2="290"/>
    <text x="211" y="284">760</text>
  </g>
</svg>

Anchors (what a dimension may attach to)
---------------------------------------
rect     : tl tr bl br c  t b l r (edge midpoints)
line     : p1 p2 mid
circle   : c n s e w
polyline : p1 (first point) p2 (last point)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from xml.etree import ElementTree as ET

# ----------------------------------------------------------------------------
# Vocabulary
# ----------------------------------------------------------------------------
ELEMENT_CLASSES = {
    "wall",               # rect, hatched
    "clear-floor-space",  # rect, dashed
    "door",               # line (door leaf)
    "door-swing",         # polyline (arc)
    "opening",            # line (clear opening, thin)
    "ramp",               # rect
    "landing",            # rect
    "toilet",             # rect (tank+bowl envelope)
    "fixture",            # rect or circle (lavatory, etc.)
    "grab-bar",           # line (thick)
    "centerline",         # line (dash-dot)
    "outline",            # generic line/rect/polyline
    # v1 (hard figures): elevations, clutter, annotation
    "floor",              # line, heavy ground line in elevations
    "toilet-elev",        # rect, water closet seen from the side
    "lavatory",           # rect, drawn as basin icon
    "counter",            # rect, solid shelf / obstruction
    "handrail",           # line or polyline
    "vehicle",            # rect, drawn as car icon
    "wheelchair",         # rect, drawn as wheelchair icon (plan or elevation)
    "person",             # rect, drawn as standing figure (elevation)
    "access-aisle",       # rect, stippled
    "leader",             # polyline from a note/dimension text to its target
    "approach-arrow",     # line, drawn as a hollow arrow
}
ALLOWED_TAGS = {"svg", "g", "line", "rect", "circle", "polyline", "text"}
ALLOWED_ATTRS = {
    "svg": {"viewBox", "width", "height", "xmlns", "data-not-to-scale"},
    "g": {"id", "class", "data-value", "data-from", "data-to", "data-qual", "data-upper"},
    "line": {"id", "class", "x1", "y1", "x2", "y2"},
    "rect": {"id", "class", "x", "y", "width", "height"},
    "circle": {"id", "class", "cx", "cy", "r"},
    "polyline": {"id", "class", "points"},
    "text": {"id", "class", "x", "y", "font-size"},
}
ANCHORS = {
    "rect": ("tl", "tr", "bl", "br", "c", "t", "b", "l", "r"),
    "line": ("p1", "p2", "mid"),
    "circle": ("c", "n", "s", "e", "w"),
    "polyline": ("p1", "p2"),
}

# Hacking guards (see notebooks/02): anything beyond these is rejected.
LIMITS = dict(
    max_chars=12000,
    max_elements=200,
    max_polyline_points=40,
    max_text_len=40,
    coord_margin=0.15,  # coords must stay within viewBox +/- 15 %
)


@dataclass
class Shape:
    id: str | None
    cls: str
    kind: str                 # rect | line | circle | polyline
    geom: dict                # numeric parameters

    def anchor(self, name: str):
        g, k = self.geom, self.kind
        if k == "rect":
            x, y, w, h = g["x"], g["y"], g["width"], g["height"]
            pts = dict(tl=(x, y), tr=(x + w, y), bl=(x, y + h), br=(x + w, y + h),
                       c=(x + w / 2, y + h / 2), t=(x + w / 2, y), b=(x + w / 2, y + h),
                       l=(x, y + h / 2), r=(x + w, y + h / 2))
        elif k == "line":
            pts = dict(p1=(g["x1"], g["y1"]), p2=(g["x2"], g["y2"]),
                       mid=((g["x1"] + g["x2"]) / 2, (g["y1"] + g["y2"]) / 2))
        elif k == "circle":
            cx, cy, r = g["cx"], g["cy"], g["r"]
            pts = dict(c=(cx, cy), n=(cx, cy - r), s=(cx, cy + r), e=(cx + r, cy), w=(cx - r, cy))
        elif k == "polyline":
            p = g["points"]
            pts = dict(p1=p[0], p2=p[-1])
        else:
            pts = {}
        return pts.get(name)


@dataclass
class Dim:
    id: str | None
    value: float | None       # data-value, always in mm (lower bound for ranges)
    text: str | None          # what is written (primary line, e.g. "17 min", "16-18", "X < 80")
    line: tuple | None        # (x1, y1, x2, y2)
    text_xy: tuple | None
    ref_from: str | None      # "elemid#anchor"
    ref_to: str | None
    qual: str | None = None   # None | "min" | "max" | "range" | "var"
    upper: float | None = None  # mm, for ranges
    text2: str | None = None  # optional second line (ADA: millimetres under inches)
    text2_xy: tuple | None = None


@dataclass
class Text:
    cls: str
    text: str
    xy: tuple
    size: float = 14.0


@dataclass
class Drawing:
    width: float
    height: float
    shapes: list = field(default_factory=list)
    dims: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    not_to_scale: bool = False

    def by_id(self):
        return {s.id: s for s in self.shapes if s.id}

    def resolve(self, ref: str | None):
        """'cfs#tl' -> (Shape, (x, y)) or (None, None)."""
        if not ref or "#" not in ref:
            return None, None
        eid, a = ref.split("#", 1)
        s = self.by_id().get(eid)
        if s is None:
            return None, None
        p = s.anchor(a)
        return (s, p) if p is not None else (s, None)


class SchemaError(ValueError):
    pass


_NUM = re.compile(r"^-?\d+(\.\d+)?$")


def _f(el, name):
    v = el.get(name)
    if v is None or not _NUM.match(v.strip()):
        raise SchemaError(f"<{el.tag}> needs numeric '{name}', got {v!r}")
    return float(v)


def extract_svg(text: str) -> str | None:
    """Pull the first <svg ...>...</svg> block out of a model completion."""
    m = re.search(r"<svg\b.*?</svg>", text, flags=re.S)
    return m.group(0) if m else None


def parse(svg: str, strict: bool = True) -> Drawing:
    """Parse + validate. Raises SchemaError on any guard violation."""
    if len(svg) > LIMITS["max_chars"]:
        raise SchemaError(f"too long ({len(svg)} chars)")
    low = svg.lower()
    for bad in ("<image", "base64", "<foreignobject", "<script", "<style", "href", "<use", "<path", "transform"):
        if bad in low:
            raise SchemaError(f"forbidden construct: {bad}")
    svg = re.sub(r'\sxmlns="[^"]*"', "", svg, count=1)
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as e:
        raise SchemaError(f"xml: {e}") from e
    if root.tag != "svg":
        raise SchemaError("root must be <svg>")
    vb = (root.get("viewBox") or "0 0 512 512").split()
    if len(vb) != 4:
        raise SchemaError("bad viewBox")
    W, H = float(vb[2]), float(vb[3])
    d = Drawing(W, H, not_to_scale=root.get("data-not-to-scale") == "true")

    n = 0
    ids = set()
    mx, my = LIMITS["coord_margin"] * W, LIMITS["coord_margin"] * H

    def check_xy(x, y):
        if not (-mx <= x <= W + mx and -my <= y <= H + my):
            raise SchemaError(f"coordinate out of canvas: {x},{y}")

    def visit(el, in_dim=None):
        nonlocal n
        for ch in el:
            n += 1
            if n > LIMITS["max_elements"]:
                raise SchemaError("too many elements")
            if ch.tag not in ALLOWED_TAGS or ch.tag == "svg":
                raise SchemaError(f"tag not allowed: <{ch.tag}>")
            if strict:
                extra = set(ch.attrib) - ALLOWED_ATTRS[ch.tag]
                if extra:
                    raise SchemaError(f"attribute not allowed on <{ch.tag}>: {sorted(extra)}")
            eid = ch.get("id")
            if eid:
                if eid in ids:
                    raise SchemaError(f"duplicate id {eid}")
                ids.add(eid)
            cls = (ch.get("class") or "").strip()

            if ch.tag == "g":
                if cls == "dim":
                    if in_dim is not None:
                        raise SchemaError("nested dim")
                    dim = Dim(eid, None, None, None, None, ch.get("data-from"), ch.get("data-to"))
                    dv = ch.get("data-value")
                    if dv is not None and _NUM.match(dv.strip()):
                        dim.value = float(dv)
                    q = ch.get("data-qual")
                    if q is not None:
                        if q not in ("min", "max", "range", "var"):
                            raise SchemaError(f"bad data-qual {q!r}")
                        dim.qual = q
                    du = ch.get("data-upper")
                    if du is not None and _NUM.match(du.strip()):
                        dim.upper = float(du)
                    visit(ch, in_dim=dim)
                    d.dims.append(dim)
                else:
                    visit(ch, in_dim)
                continue

            if ch.tag == "text":
                t = (ch.text or "").strip()
                if len(t) > LIMITS["max_text_len"]:
                    raise SchemaError("text too long")
                x, y = _f(ch, "x"), _f(ch, "y")
                check_xy(x, y)
                if in_dim is not None:
                    if in_dim.text is None:
                        in_dim.text, in_dim.text_xy = t, (x, y)
                    elif in_dim.text2 is None:
                        in_dim.text2, in_dim.text2_xy = t, (x, y)
                    else:
                        raise SchemaError("a dim may contain at most two <text>")
                else:
                    size = float(ch.get("font-size", 14)) if _NUM.match(ch.get("font-size", "14")) else 14.0
                    d.texts.append(Text(cls or "label", t, (x, y), min(max(size, 6), 40)))
                continue

            if in_dim is not None:
                if ch.tag != "line":
                    raise SchemaError("a dim may contain one <line> and up to two <text>")
                x1, y1, x2, y2 = (_f(ch, k) for k in ("x1", "y1", "x2", "y2"))
                check_xy(x1, y1); check_xy(x2, y2)
                in_dim.line = (x1, y1, x2, y2)
                continue

            if cls not in ELEMENT_CLASSES:
                if strict:
                    raise SchemaError(f"unknown class {cls!r} on <{ch.tag}>")
                cls = "outline"
            if ch.tag == "rect":
                g = {k: _f(ch, k) for k in ("x", "y", "width", "height")}
                if g["width"] < 0 or g["height"] < 0:
                    raise SchemaError("negative rect size")
                check_xy(g["x"], g["y"]); check_xy(g["x"] + g["width"], g["y"] + g["height"])
            elif ch.tag == "line":
                g = {k: _f(ch, k) for k in ("x1", "y1", "x2", "y2")}
                check_xy(g["x1"], g["y1"]); check_xy(g["x2"], g["y2"])
            elif ch.tag == "circle":
                g = {k: _f(ch, k) for k in ("cx", "cy", "r")}
                if g["r"] <= 0 or g["r"] > max(W, H):
                    raise SchemaError("bad circle radius")
                check_xy(g["cx"], g["cy"])
            else:  # polyline
                raw = (ch.get("points") or "").replace(",", " ").split()
                if len(raw) < 4 or len(raw) % 2 or len(raw) // 2 > LIMITS["max_polyline_points"]:
                    raise SchemaError("bad polyline points")
                try:
                    vals = [float(v) for v in raw]
                except ValueError as e:
                    raise SchemaError("bad polyline number") from e
                pts = list(zip(vals[0::2], vals[1::2]))
                for p in pts:
                    check_xy(*p)
                g = {"points": pts}
            d.shapes.append(Shape(eid, cls, ch.tag, g))

    visit(root)
    return d


# ----------------------------------------------------------------------------
# Serialisation (used by the synthetic generator to write ground truth)
# ----------------------------------------------------------------------------
def _n(v):
    return str(int(round(v)))


def _esc(t):
    return (t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_svg(d: Drawing) -> str:
    out = [f'<svg viewBox="0 0 {_n(d.width)} {_n(d.height)}"' + (' data-not-to-scale="true"' if d.not_to_scale else "") + ">"]
    for s in d.shapes:
        a = f' id="{s.id}"' if s.id else ""
        g = s.geom
        if s.kind == "rect":
            out.append(f'<rect{a} class="{s.cls}" x="{_n(g["x"])}" y="{_n(g["y"])}" width="{_n(g["width"])}" height="{_n(g["height"])}"/>')
        elif s.kind == "line":
            out.append(f'<line{a} class="{s.cls}" x1="{_n(g["x1"])}" y1="{_n(g["y1"])}" x2="{_n(g["x2"])}" y2="{_n(g["y2"])}"/>')
        elif s.kind == "circle":
            out.append(f'<circle{a} class="{s.cls}" cx="{_n(g["cx"])}" cy="{_n(g["cy"])}" r="{_n(g["r"])}"/>')
        elif s.kind == "polyline":
            pts = " ".join(f"{_n(x)},{_n(y)}" for x, y in g["points"])
            out.append(f'<polyline{a} class="{s.cls}" points="{pts}"/>')
    for t in d.texts:
        fs = f' font-size="{_n(t.size)}"' if t.size and round(t.size) != 14 else ""
        out.append(f'<text class="{t.cls}" x="{_n(t.xy[0])}" y="{_n(t.xy[1])}"{fs}>{_esc(t.text)}</text>')
    for k in d.dims:
        a = f' id="{k.id}"' if k.id else ""
        x1, y1, x2, y2 = k.line
        q = (f' data-qual="{k.qual}"' if k.qual else "") + (f' data-upper="{_n(k.upper)}"' if k.upper is not None else "")
        t2 = f'<text x="{_n(k.text2_xy[0])}" y="{_n(k.text2_xy[1])}">{_esc(k.text2)}</text>' if k.text2 else ""
        out.append(
            f'<g{a} class="dim" data-value="{_n(k.value)}"{q} data-from="{k.ref_from}" data-to="{k.ref_to}">'
            f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}"/>'
            f'<text x="{_n(k.text_xy[0])}" y="{_n(k.text_xy[1])}">{_esc(k.text)}</text>{t2}</g>'
        )
    out.append("</svg>")
    return "\n".join(out)
