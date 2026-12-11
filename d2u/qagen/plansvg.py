"""plan-SVG v0: a compact semantic SVG for floor-plan drawings, its renderer and render reward.

The training images are rendered FROM the ground-truth plan-SVG, so render(GT) == input
image exactly. A model's SVG is parsed with the same parser and rendered with the same
renderer; the render reward is the ink-overlay F-score against the input (as in
d2u.rewards). Style (line weights, tag circles, ticks, the legend and the door schedule)
is derived from semantics, so it cannot be bought with fat strokes.

Coordinates are integer pixels of the input image (y down).

<svg viewBox="0 0 768 768" data-text="9" data-panel="1" data-wall="solid">
  <line class="wall" x1="40" y1="40" x2="640" y2="40" data-t="7"/>   (centre line; openings are cut by doors/windows)
  <rect class="wall" .../> or <polygon class="wall" .../>               (explicit wall footprints, e.g. from IFC)
  <line class="door" x1="120" y1="300" x2="150" y2="300" data-tag="D01" data-w="900" data-fire="30" data-swing="l"/>
  <line class="window" x1="200" y1="43" x2="260" y2="43"/>         (depth = the wall it sits in)
  <circle class="sd" cx="120" cy="200"/>            sd smoke detector, fe extinguisher, ol outlet, sp sprinkler
  <rect class="desk" x=".." y=".." width=".." height=".."/>   <circle class="chair" cx cy r/>
  <text class="room" x="300" y="200" data-name="OFFICE">104</text>
  <line class="dim" x1="40" y1="640" x2="250" y2="640" data-v="4500" data-off="30"/>   (data-clr="1" -> "CLR 1500")
  <line class="grid" x1="40" y1="20" x2="40" y2="700" data-label="A"/>
</svg>

Door: the line is the opening, hinge at (x1,y1); the leaf swings to the left ("l") or right
("r") of the direction x1->x2 (image coordinates). Dimension: the line joins the measured
points; the dimension line is drawn `data-off` px to the left of x1->x2.
"""
from __future__ import annotations

import math
import re
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

import numpy as np
from PIL import Image

from .sheet import LEGEND, Canvas, _symbol

SYM_CODES = {"sd": "smoke_detector", "fe": "extinguisher", "ol": "outlet", "sp": "sprinkler"}
CODE_OF = {v: k for k, v in SYM_CODES.items()}
ALLOWED = {
    "rect": {"wall", "desk"}, "polygon": {"wall"}, "line": {"wall", "door", "window", "dim", "grid"},
    "circle": set(SYM_CODES) | {"chair"}, "text": {"room"},
}
MAX_ELEMENTS = 1500


class PlanSVGError(ValueError):
    pass


# ============================================================================ writer
def _i(v):
    return str(int(round(v)))


def write(els, W, H, text_px, panel=False, wall="solid"):
    """els: list of (tag, attrs dict, text) tuples in pixel coords. Returns the SVG string."""
    head = (f'<svg viewBox="0 0 {W} {H}" data-text="{_i(text_px)}" data-panel="{1 if panel else 0}"'
            f' data-wall="{wall}">')
    out = [head]
    for tag, a, txt in els:
        attrs = " ".join(f'{k}={quoteattr(str(v))}' for k, v in a.items())
        if tag == "text":
            out.append(f"<text {attrs}>{escape(str(txt))}</text>")
        else:
            out.append(f"<{tag} {attrs}/>")
    out.append("</svg>")
    return "\n".join(out)


# ============================================================================ parser
def extract(text):
    m = re.search(r"<svg\b.*?</svg>", text or "", re.S)
    if not m:
        raise PlanSVGError("no <svg> element")
    return m.group(0)


def parse(svg_text):
    try:
        root = ET.fromstring(extract(svg_text))
    except ET.ParseError as e:
        raise PlanSVGError(f"xml: {e}") from e
    vb = [float(x) for x in root.get("viewBox", "0 0 512 512").split()]
    if len(vb) != 4 or not (32 <= vb[2] <= 4096 and 32 <= vb[3] <= 4096):
        raise PlanSVGError("bad viewBox")
    doc = dict(W=int(vb[2]), H=int(vb[3]), text=float(root.get("data-text", 9)),
               panel=root.get("data-panel", "0") == "1", wall=root.get("data-wall", "solid"), els=[])
    if not 4 <= doc["text"] <= 40:
        raise PlanSVGError("bad data-text")
    for el in root:
        tag = el.tag.split("}")[-1]
        cls = el.get("class", "")
        if tag not in ALLOWED or cls not in ALLOWED[tag]:
            raise PlanSVGError(f"element <{tag} class={cls!r}> not in schema")
        try:
            f = lambda k: float(el.get(k))  # noqa: E731
            if tag == "rect":
                g = dict(x=f("x"), y=f("y"), w=f("width"), h=f("height"))
                if g["w"] <= 0 or g["h"] <= 0:
                    raise PlanSVGError("empty rect")
            elif tag == "polygon":
                pts = [tuple(map(float, p.split(","))) for p in el.get("points").split()]
                g = dict(pts=pts)
            elif tag == "line":
                g = dict(x1=f("x1"), y1=f("y1"), x2=f("x2"), y2=f("y2"))
            elif tag == "circle":
                g = dict(cx=f("cx"), cy=f("cy"), r=float(el.get("r", 0)))
            else:
                g = dict(x=f("x"), y=f("y"), s=(el.text or "").strip())
        except (TypeError, ValueError) as e:
            raise PlanSVGError(f"bad attribute on <{tag} class={cls}>: {e}") from e
        g.update({k[5:]: v for k, v in el.attrib.items() if k.startswith("data-")})
        g["cls"], g["el"] = cls, tag
        doc["els"].append(g)
    if len(doc["els"]) > MAX_ELEMENTS:
        raise PlanSVGError("too many elements")
    return doc


# ============================================================================ renderer
def render(doc, line_px=1.5):
    """doc = parse(svg) -> (PIL grayscale image, per-element pixel boxes, marks).
    marks[i] = box of the part of element i that must be READ (door tag, room label, symbol, dim text);
    used to find occlusions that would make a question ambiguous."""
    W, H, tp = doc["W"], doc["H"], doc["text"]
    cv = Canvas(W, H)
    boxes = [None] * len(doc["els"])
    marks = {}
    lw = line_px
    sym_r = max(2.5, tp * 0.55)
    order = {"grid": 0, "desk": 1, "chair": 1, "wall": 2, "window": 3, "door": 4, "room": 6, "dim": 7}
    idx = sorted(range(len(doc["els"])), key=lambda i: order.get(doc["els"][i]["cls"], 5))
    wall_lines = [e for e in doc["els"] if e["cls"] == "wall" and e["el"] == "line"]
    _layout_tags(doc, tp, sym_r)
    for e in doc["els"]:                      # window depth = thickness of the wall it sits in
        if e["cls"] == "window" and "t" not in e:
            w = _wall_at(e, wall_lines)
            e["t"] = w.get("t", 6) if w else 6
    cut_done = False
    for i in idx:
        e = doc["els"][i]
        c = e["cls"]
        if not cut_done and order.get(c, 5) > order["wall"]:
            cut_done = True
            _cut_openings(cv, doc, wall_lines, doc["wall"])
        with cv.group(c, f"e{i}"):
            if c == "grid":
                cv.line((e["x1"], e["y1"]), (e["x2"], e["y2"]), "#9a9a9a", 0.8, dash=(10, 3, 2, 3))
                r = max(5, tp * 0.9)
                ux, uy = _unit(e)
                b = (e["x1"] - ux * r, e["y1"] - uy * r)
                cv.circle(b, r, outline="#555555", width=1)
                cv.text(b, e.get("label", "?"), tp * 0.95, color="#333333")
            elif c == "desk":
                cv.polygon(_rect_pts(e), outline="#808080", width=0.8)
            elif c == "chair":
                cv.circle((e["cx"], e["cy"]), max(2, e["r"]), outline="#808080", width=0.8)
            elif c == "wall":
                if e["el"] == "line":
                    pts = _thick(e, float(e.get("t", 6)), extend=True)
                else:
                    pts = e["pts"] if e["el"] == "polygon" else _rect_pts(e)
                if doc["wall"] == "outline":
                    cv.polygon(pts, fill="white", outline="#222222", width=1)
                else:
                    cv.polygon(pts, fill="#222222", outline="#222222", width=0.5)
            elif c == "window":
                t = float(e.get("t", 6)) / 2
                ux, uy = _unit(e)
                nx, ny = -uy, ux
                p, q = (e["x1"], e["y1"]), (e["x2"], e["y2"])
                cv.polygon([(p[0] + nx * t, p[1] + ny * t), (q[0] + nx * t, q[1] + ny * t),
                            (q[0] - nx * t, q[1] - ny * t), (p[0] - nx * t, p[1] - ny * t)],
                           fill="white", outline="black", width=lw * 0.7)
                cv.line(p, q, "black", lw * 0.6)
            elif c == "door":
                with cv.group("mark", f"m{i}"):
                    pass
                _door(cv, e, tp, lw, f"m{i}")
            elif c in SYM_CODES:
                with cv.group("mark", f"m{i}"):
                    _symbol(cv, (e["cx"], e["cy"]), SYM_CODES[c], sym_r, "black")
            elif c == "room":
                with cv.group("mark", f"m{i}"):
                    cv.text((e["x"], e["y"] - tp * 0.75), e.get("name", "").upper(), tp)
                    bb = cv.text((e["x"], e["y"] + tp * 0.75), e["s"], tp)
                    cv.polygon([(bb[0] - 3, bb[1] - 2), (bb[2] + 3, bb[1] - 2), (bb[2] + 3, bb[3] + 2),
                                (bb[0] - 3, bb[3] + 2)], outline="black", width=0.8)
            elif c == "dim":
                _dim(cv, e, tp, f"m{i}")
        boxes[i] = cv.boxes.get(f"e{i}")
        if f"m{i}" in cv.boxes:
            marks[i] = cv.boxes[f"m{i}"]
    if doc["panel"]:
        _panel(cv, doc, tp)
    return cv.img.convert("L"), boxes, marks


def _thick(e, t, extend=False):
    ux, uy = _unit(e)
    nx, ny = -uy, ux
    h = t / 2
    ex = h if extend else 0.0
    a = (e["x1"] - ux * ex, e["y1"] - uy * ex)
    b = (e["x2"] + ux * ex, e["y2"] + uy * ex)
    return [(a[0] + nx * h, a[1] + ny * h), (b[0] + nx * h, b[1] + ny * h),
            (b[0] - nx * h, b[1] - ny * h), (a[0] - nx * h, a[1] - ny * h)]


def _wall_at(e, wall_lines):
    mx, my = (e["x1"] + e["x2"]) / 2, (e["y1"] + e["y2"]) / 2
    best, bd = None, 1e9
    for w in wall_lines:
        ux, uy = _unit(w)
        px, py = mx - w["x1"], my - w["y1"]
        along = px * ux + py * uy
        L = math.hypot(w["x2"] - w["x1"], w["y2"] - w["y1"])
        d = abs(px * uy - py * ux)
        if -2 <= along <= L + 2 and d < bd:
            best, bd = w, d
    if best is None or bd > float(best.get("t", 6)):
        return None
    return best


def _layout_tags(doc, tp, sym_r):
    """Deterministic door-tag placement from the SVG alone: first candidate position (swing side beyond
    the arc, other side, then sideways) that does not hit a room label, a symbol or an earlier tag."""
    placed = []
    for e in doc["els"]:
        if e["cls"] == "room":
            hw = max(len(e.get("name", "")), len(e["s"]) + 1) * tp * 0.32 + 3
            placed.append((e["x"] - hw, e["y"] - tp * 1.5, e["x"] + hw, e["y"] + tp * 1.5))
        elif e["cls"] in SYM_CODES:
            rr = sym_r * 1.3
            placed.append((e["cx"] - rr, e["cy"] - rr, e["cx"] + rr, e["cy"] + rr))
    W, H = doc["W"], doc["H"]
    for e in doc["els"]:
        if e["cls"] != "door" or not e.get("tag") or ("tx" in e and "ty" in e):
            continue
        H0, O = (e["x1"], e["y1"]), (e["x2"], e["y2"])
        w = math.dist(H0, O) or 1.0
        ux, uy = (O[0] - H0[0]) / w, (O[1] - H0[1]) / w
        sg = 1 if e.get("swing", "l") == "l" else -1
        nx, ny = uy * sg, -ux * sg
        r = max(tp * 1.25, 6)
        mid = ((H0[0] + O[0]) / 2, (H0[1] + O[1]) / 2)
        cands = [(mid[0] + nx * dn + ux * du, mid[1] + ny * dn + uy * du) for dn, du in (
            (w + r + 3, 0), (-(r + 6), 0), (w + r + 3, w / 2 + r), (w + r + 3, -(w / 2 + r)),
            (-(r + 6), w / 2 + r + 2), (-(r + 6), -(w / 2 + r + 2)), (w * 0.5, w + r + 2), (w * 0.5, -(r + 4)),
            (-(2.2 * r + 6), 0), (w + 2.2 * r + 5, 0))]
        chosen = cands[0]
        for c in cands:
            box = (c[0] - r - 1, c[1] - r - 1, c[0] + r + 1, c[1] + r + 1)
            if box[0] < 0 or box[1] < 0 or box[2] > W or box[3] > H:
                continue
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                chosen = c
                break
        placed.append((chosen[0] - r, chosen[1] - r, chosen[0] + r, chosen[1] + r))
        e["_tc"] = chosen


def _cut_openings(cv, doc, wall_lines, wall_style):
    """Doors and windows cut a gap through the wall centre line they sit on."""
    if not wall_lines:
        return
    for e in doc["els"]:
        if e["cls"] not in ("door", "window"):
            continue
        best = _wall_at(e, wall_lines)
        if best is None:
            continue
        t = float(best.get("t", 6)) + 1.0
        pts = _thick(e, t)
        cv.dr.polygon(pts, fill="white")
        if wall_style == "outline":    # close the wall outline at the jambs
            for a, b in ((pts[0], pts[3]), (pts[1], pts[2])):
                cv.dr.line([a, b], fill="#222222", width=1)


def _unit(e):
    dx, dy = e["x2"] - e["x1"], e["y2"] - e["y1"]
    L = math.hypot(dx, dy) or 1.0
    return dx / L, dy / L


def _rect_pts(e):
    x, y, w, h = e["x"], e["y"], e["w"], e["h"]
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _door(cv, e, tp, lw, mark=None):
    h = (e["x1"], e["y1"])
    o = (e["x2"], e["y2"])
    w = math.dist(h, o)
    ux, uy = _unit(e)
    # left normal of h->o in image coordinates (y down) is (uy, -ux)
    s = 1 if e.get("swing", "l") == "l" else -1
    nx, ny = uy * s, -ux * s
    leaf = (h[0] + nx * w, h[1] + ny * w)
    arc = [(h[0] + w * (math.cos(t) * ux + math.sin(t) * nx), h[1] + w * (math.cos(t) * uy + math.sin(t) * ny))
           for t in [k * (math.pi / 2) / 16 for k in range(17)]]
    cv.line(h, leaf, "black", lw * 1.2)
    cv.polyline(arc, "black", lw * 0.6)
    tag = e.get("tag")
    if tag:
        r = max(tp * 1.25, 6)
        if "_tc" in e:                        # placed by _layout_tags (clear of labels, symbols, other tags)
            tc = e["_tc"]
        elif "tx" in e and "ty" in e:
            tc = (float(e["tx"]), float(e["ty"]))
        else:
            mid = ((h[0] + o[0]) / 2, (h[1] + o[1]) / 2)
            off = w + r + 3                   # default: swing side, just beyond the arc
            tc = (mid[0] + nx * off, mid[1] + ny * off)
        with cv.group("mark", mark):
            cv.circle(tc, r, fill="white", outline="black", width=0.9)
            cv.text(tc, tag, tp * 0.85)


def _dim(cv, e, tp, mark=None):
    p, q = (e["x1"], e["y1"]), (e["x2"], e["y2"])
    ux, uy = _unit(e)
    nx, ny = uy, -ux                     # left normal (image coords)
    o = float(e.get("off", 0))
    a2 = (p[0] + nx * o, p[1] + ny * o)
    b2 = (q[0] + nx * o, q[1] + ny * o)
    if abs(o) > 1:
        sg = 1 if o > 0 else -1
        for s_, t_ in ((p, a2), (q, b2)):
            cv.line((s_[0] + nx * sg * 3, s_[1] + ny * sg * 3), (t_[0] + nx * sg * 4, t_[1] + ny * sg * 4), "black", 0.7)
    cv.line(a2, b2, "black", 0.8)
    k = 3
    for m in (a2, b2):
        cv.line((m[0] - (ux + nx) * k, m[1] - (uy + ny) * k), (m[0] + (ux + nx) * k, m[1] + (uy + ny) * k), "black", 1.2)
    vertical = abs(ux) < 0.5
    side = 1 if o >= 0 else -1
    g = tp * 0.75
    mid = ((a2[0] + b2[0]) / 2 + nx * g * side, (a2[1] + b2[1]) / 2 + ny * g * side)
    label = ("CLR " if e.get("clr") == "1" else "") + str(e.get("v", ""))
    with cv.group("mark", mark):
        cv.text(mid, label, tp * 0.9, rot=90 if vertical else 0)


def panel_width(tp):
    return int(max(150, tp * 22))


def _panel(cv, doc, tp):
    x = doc["W"] - panel_width(tp) + 6
    y = tp * 1.5
    cv.text((x, y), "LEGEND", tp * 1.05, anchor="lm"); y += tp * 1.8
    for k, lab in LEGEND.items():
        _symbol(cv, (x + tp * 0.8, y), k, max(tp * 0.55, 3), "black")
        cv.text((x + tp * 2.2, y), lab, tp * 0.85, anchor="lm"); y += tp * 1.7
    y += tp
    doors = sorted([e for e in doc["els"] if e["cls"] == "door" and e.get("tag")], key=lambda e: _natkey(e["tag"]))
    if not doors:
        return
    cv.text((x, y), "DOOR SCHEDULE", tp * 1.05, anchor="lm"); y += tp * 1.7
    cols = [("TAG", 0), ("WIDTH", 4.2), ("FIRE", 8.6)]
    for name, cx in cols:
        cv.text((x + cx * tp, y), name, tp * 0.85, anchor="lm")
    cv.line((x, y + tp * 0.8), (x + tp * 13, y + tp * 0.8), "black", 1)
    y += tp * 1.6
    for d in doors:
        fire = d.get("fire", "-")
        vals = [d["tag"], str(d.get("w", "")), f"{fire} min" if fire not in ("-", "", None) else "-"]
        for (name, cx), v in zip(cols, vals):
            cv.text((x + cx * tp, y), v, tp * 0.85, anchor="lm")
        y += tp * 1.5


def _natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


# ============================================================================ reward
def occluded(marks, boxes=None, min_frac=0.15):
    """Element indices whose readable mark overlaps another mark by >= min_frac of its area."""
    items = list(marks.items())
    bad = set()
    for a in range(len(items)):
        i, A = items[a]
        areaA = max(1.0, (A[2] - A[0]) * (A[3] - A[1]))
        for b in range(a + 1, len(items)):
            j, B = items[b]
            w = min(A[2], B[2]) - max(A[0], B[0])
            h = min(A[3], B[3]) - max(A[1], B[1])
            if w <= 0 or h <= 0:
                continue
            areaB = max(1.0, (B[2] - B[0]) * (B[3] - B[1]))
            if w * h >= min_frac * min(areaA, areaB):
                bad.add(i); bad.add(j)
    return bad


def ink(img, thr=200):
    return np.asarray(img.convert("L")) < thr


def render_reward(pred_text, ref_img, tol=2.0):
    """Ink-overlay F-score of render(parse(pred)) vs the input image. 0 if the SVG is invalid."""
    from scipy.ndimage import distance_transform_edt
    try:
        doc = parse(pred_text)
    except PlanSVGError as e:
        return 0.0, dict(error=str(e), format=0.0)
    ref = ref_img.convert("L")
    if (doc["W"], doc["H"]) != ref.size:
        doc["W"], doc["H"] = ref.size          # the canvas is fixed by the input; coordinates are not rescaled
    img, _, _ = render(doc)
    P, R = ink(img), ink(ref)
    if P.sum() == 0 or R.sum() == 0:
        return 0.0, dict(format=1.0, precision=0.0, recall=0.0)
    dR = distance_transform_edt(~R)
    dP = distance_transform_edt(~P)
    prec = float((dR[P] <= tol).mean())
    rec = float((dP[R] <= tol).mean())
    f = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return f, dict(format=1.0, precision=prec, recall=rec)


PROMPT = ("Convert this floor-plan drawing into plan-SVG: walls as <rect class=\"wall\">, doors as "
          "<line class=\"door\" data-tag data-w data-fire data-swing>, windows, symbols (sd fe ol sp), "
          "room labels <text class=\"room\" data-name>, dimensions <line class=\"dim\" data-v data-off>, grid lines. "
          "Use pixel coordinates of the image. Output only the SVG.")
