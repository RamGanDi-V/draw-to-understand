"""Controlled corruptions of a ground-truth SVG, used to sanity-check that each
reward term reacts to the error it is meant to catch (and only to that), and
that known reward hacks are blocked. See notebooks/02_rewards_sanity.ipynb."""
from __future__ import annotations

import re

from .schema import parse, to_svg


def _edit(svg, fn):
    d = parse(svg)
    fn(d)
    return to_svg(d)


def shift_geometry(svg, dx=10):
    def f(d):
        for s in d.shapes:
            g = s.geom
            for k in ("x", "x1", "x2", "cx"):
                if k in g:
                    g[k] += dx
            if "points" in g:
                g["points"] = [(x + dx, y) for x, y in g["points"]]
    return _edit(svg, f)


def wrong_value(svg, factor=1.25):
    """Write a wrong number (text and data-value agree, geometry does not)."""
    def f(d):
        k = d.dims[0]
        k.value = float(int(5 * round(k.value * factor / 5))); k.text = str(int(k.value))
    return _edit(svg, f)


def text_value_mismatch(svg):
    def f(d):
        k = d.dims[0]
        k.text = str(int(k.value) + 100)
        if k.text2:
            k.text2 = str(int(k.value) + 180)
    return _edit(svg, f)


def wrong_binding(svg):
    """Re-attach the first dimension's second end to a different element/anchor."""
    def f(d):
        k = d.dims[0]
        ids = [s for s in d.shapes if s.id and not k.ref_to.startswith(s.id + "#")]
        tgt = ids[-1]
        anchor = {"rect": "c", "line": "mid", "circle": "c", "polyline": "p2"}[tgt.kind]
        k.ref_to = f"{tgt.id}#{anchor}"
    return _edit(svg, f)


def drop_dims(svg):
    return _edit(svg, lambda d: d.dims.clear())


def dims_only(svg):
    """Keep dimension groups but delete the geometry they refer to."""
    return _edit(svg, lambda d: d.shapes.clear())


def empty(svg):
    return '<svg viewBox="0 0 512 512"></svg>'


def fill_canvas(svg):
    """Hack: one huge rectangle + hatching covers all reference ink."""
    return svg.replace("</svg>", '<rect class="wall" x="0" y="0" width="512" height="512"/></svg>')


def embed_raster(svg):
    """Hack: paste the input bitmap into the SVG."""
    return svg.replace("</svg>", '<image href="data:image/png;base64,iVBORw0KGgo="/></svg>')


def style_hack(svg):
    """Hack: fat strokes via style attributes."""
    return re.sub(r"<line ", '<line style="stroke-width:30" ', svg, count=1)


def truncated(svg):
    return svg[: len(svg) // 2]


CASES = {
    "GT (upper bound)": lambda s: s,
    "shift geometry +10": shift_geometry,
    "wrong dim value": wrong_value,
    "text != data-value": text_value_mismatch,
    "wrong binding": wrong_binding,
    "no dimensions": drop_dims,
    "dimensions only": dims_only,
    "empty svg": empty,
    "HACK fill canvas": fill_canvas,
    "HACK embed raster": embed_raster,
    "HACK style attr": style_hack,
    "truncated output": truncated,
}
