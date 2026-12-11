"""Find-the-error items (ViCrit-style proxy task for drawings).

The model sees the drawing image and a D2U-SVG transcription of it. The
transcription is either correct or has exactly one injected error. The model
must answer with the id of the wrong element, or `none`.

Why: the render-reward RL drifted from a near-ceiling SFT start and did not
transfer (overnight 2026-12-10/11). Find-the-error gives a short, exactly
verifiable answer whose difficulty we control, and it forces the model to
compare every part of the drawing to a structured description of it.

Error types (kind, levels) - the answer is always the corrupted element:
  move    shape shifted by 8/16/32 canvas units (512 canvas)
  scale   shape size x 1.15/1.3/1.6 (rect w/h, line length, circle r)
  dimval  dimension number changed by 10/25/50 % (text + data-value)
  dimref  dimension end re-attached to another element (near/far)
  cls     shape class swapped for another class of the same SVG kind
  extra   a fake shape that is not in the drawing (copy of a shape, moved)
  none    no error (answer `none`)
"""
from __future__ import annotations

import copy
import math
import random
import re

from .schema import ANCHORS, Dim, Drawing, Shape, parse, to_svg

KINDS = ("move", "scale", "dimval", "dimref", "cls", "extra")
LEVELS = {
    "move": (8, 16, 32),
    "scale": (1.15, 1.3, 1.6),
    "dimval": (0.10, 0.25, 0.50),
    "dimref": ("near", "far"),
    "cls": ("any",),
    "extra": ("any",),
}
# Classes a "cls" swap may use, per SVG kind (only ones the renderer draws differently).
SWAP = {
    "rect": ["wall", "clear-floor-space", "ramp", "landing", "toilet", "fixture", "counter",
             "lavatory", "vehicle", "wheelchair", "access-aisle", "toilet-elev", "person"],
    "line": ["wall", "door", "opening", "grab-bar", "centerline", "outline", "floor", "handrail",
             "approach-arrow"],
    "polyline": ["door-swing", "outline", "handrail", "leader"],
    "circle": ["fixture", "outline"],
}
SWAP["line"].remove("wall")  # walls are rects

PROMPT = (
    "The SVG below was transcribed from the drawing in the image. Shapes, classes, "
    "positions, sizes, dimension numbers and what each dimension measures "
    "(data-from / data-to) should all match the drawing. The transcription has at most "
    "ONE error: one element is misplaced, mis-sized, has the wrong class or number, "
    "measures the wrong thing, or is not in the drawing at all.\n"
    "Reply with only the id of the wrong element, or `none` if the transcription is correct.\n\n"
)


# Without the `none` option (pilot 2026-12-11: with it, the 2B instruct model answers `none`
# with p ~ 0.998 on every item, so GRPO would get no signal). Curriculum: start here, add
# `none` items once accuracy is up.
PROMPT_ONE = (
    "The SVG below was transcribed from the drawing in the image. Shapes, classes, "
    "positions, sizes, dimension numbers and what each dimension measures "
    "(data-from / data-to) should all match the drawing. The transcription has EXACTLY "
    "ONE error: one element is misplaced, mis-sized, has the wrong class or number, "
    "measures the wrong thing, or is not in the drawing at all.\n"
    "Reply with only the id of the wrong element.\n\n"
)


# ----------------------------------------------------------------------------
def _relabel(d: Drawing, rng: random.Random):
    """Give every shape and dimension a neutral id (e1.., k1..) in random order,
    so the id itself says nothing about the element. Refs are rewritten."""
    shapes = list(d.shapes)
    order = list(range(len(shapes)))
    rng.shuffle(order)
    new = {}
    for n, i in enumerate(order, 1):
        s = shapes[i]
        nid = f"e{n}"
        if s.id:
            new[s.id] = nid
        s.id = nid

    def fix(ref):
        if not ref or "#" not in ref:
            return ref
        a, b = ref.split("#", 1)
        return f"{new.get(a, a)}#{b}"

    korder = list(range(len(d.dims)))
    rng.shuffle(korder)
    for n, i in enumerate(korder, 1):
        k = d.dims[i]
        if k.id:
            new[k.id] = f"k{n}"
        k.id = f"k{n}"
        k.ref_from, k.ref_to = fix(k.ref_from), fix(k.ref_to)
    return new


def _translate(s: Shape, dx, dy):
    g = s.geom
    for kx, ky in (("x", "y"), ("x1", "y1"), ("x2", "y2"), ("cx", "cy")):
        if kx in g:
            g[kx] += dx
            g[ky] += dy
    if "points" in g:
        g["points"] = [(x + dx, y + dy) for x, y in g["points"]]


def _scale(s: Shape, f):
    g = s.geom
    if s.kind == "rect":
        # grow/shrink around the centre along the longer side (keeps it visible)
        if g["width"] >= g["height"]:
            c = g["x"] + g["width"] / 2; g["width"] *= f; g["x"] = c - g["width"] / 2
        else:
            c = g["y"] + g["height"] / 2; g["height"] *= f; g["y"] = c - g["height"] / 2
    elif s.kind == "line":
        mx, my = (g["x1"] + g["x2"]) / 2, (g["y1"] + g["y2"]) / 2
        for kx, ky in (("x1", "y1"), ("x2", "y2")):
            g[kx] = mx + (g[kx] - mx) * f; g[ky] = my + (g[ky] - my) * f
    elif s.kind == "circle":
        g["r"] *= f
    elif s.kind == "polyline":
        p = g["points"]; mx = sum(x for x, _ in p) / len(p); my = sum(y for _, y in p) / len(p)
        g["points"] = [(mx + (x - mx) * f, my + (y - my) * f) for x, y in p]


def _size(s: Shape):
    g = s.geom
    if s.kind == "rect":
        return max(g["width"], g["height"])
    if s.kind == "line":
        return math.hypot(g["x2"] - g["x1"], g["y2"] - g["y1"])
    if s.kind == "circle":
        return 2 * g["r"]
    p = g["points"]
    return max(math.hypot(a[0] - b[0], a[1] - b[1]) for a in p for b in p)


def _centre(s: Shape):
    g = s.geom
    if s.kind == "rect":
        return g["x"] + g["width"] / 2, g["y"] + g["height"] / 2
    if s.kind == "line":
        return (g["x1"] + g["x2"]) / 2, (g["y1"] + g["y2"]) / 2
    if s.kind == "circle":
        return g["cx"], g["cy"]
    p = g["points"]
    return sum(x for x, _ in p) / len(p), sum(y for _, y in p) / len(p)


def _visible(s: Shape, min_size=6):
    return _size(s) >= min_size


def _num_sub(text, f):
    """Scale every number in a dimension text by f (keeps fractions/units around it)."""
    def rep(m):
        v = float(m.group(0))
        nv = v * f
        if abs(nv - v) < 1:  # always change by at least 1
            nv = v + (1 if f >= 1 else -1)
        return str(int(round(nv))) if "." not in m.group(0) else f"{nv:.1f}"
    return re.sub(r"\d+(?:\.\d+)?", rep, text)


# ----------------------------------------------------------------------------
def corrupt(d: Drawing, kind: str, level, rng: random.Random):
    """Apply one error in place. Returns the answer id, or None if this kind
    cannot be applied to this drawing."""
    shapes = [s for s in d.shapes if _visible(s)]
    if kind == "move":
        if not shapes:
            return None
        s = rng.choice(shapes)
        a = rng.uniform(0, 2 * math.pi)
        _translate(s, level * math.cos(a), level * math.sin(a))
        return s.id
    if kind == "scale":
        cand = [s for s in shapes if _size(s) >= 20]
        if not cand:
            return None
        s = rng.choice(cand)
        _scale(s, level if rng.random() < 0.5 else 1 / level)
        return s.id
    if kind == "dimval":
        cand = [k for k in d.dims if k.text and re.search(r"\d", k.text)]
        if not cand:
            return None
        k = rng.choice(cand)
        f = 1 + level if rng.random() < 0.5 else 1 - level
        k.text = _num_sub(k.text, f)
        if k.text2:
            k.text2 = _num_sub(k.text2, f)
        if k.value is not None:
            k.value = float(round(k.value * f))
        return k.id
    if kind == "dimref":
        cand = [k for k in d.dims if k.ref_to and "#" in k.ref_to]
        if not cand:
            return None
        k = rng.choice(cand)
        cur_id = k.ref_to.split("#")[0]
        src, p = d.resolve(k.ref_to)
        others = [s for s in d.shapes if s.id and s.id != cur_id and s.kind in ANCHORS]
        if not others or p is None:
            return None
        others.sort(key=lambda s: math.hypot(_centre(s)[0] - p[0], _centre(s)[1] - p[1]))
        tgt = others[0] if level == "near" else others[-1]
        anchors = ANCHORS[tgt.kind]
        # pick the anchor of the new target closest to the old point (near) or any (far)
        if level == "near":
            an = min(anchors, key=lambda a: math.hypot(tgt.anchor(a)[0] - p[0], tgt.anchor(a)[1] - p[1]))
        else:
            an = rng.choice(anchors)
        k.ref_to = f"{tgt.id}#{an}"
        return k.id
    if kind == "cls":
        cand = [s for s in shapes if len([c for c in SWAP.get(s.kind, []) if c != s.cls]) > 0]
        if not cand:
            return None
        s = rng.choice(cand)
        s.cls = rng.choice([c for c in SWAP[s.kind] if c != s.cls])
        return s.id
    if kind == "extra":
        if not shapes:
            return None
        src = rng.choice(shapes)
        s = copy.deepcopy(src)
        a = rng.uniform(0, 2 * math.pi)
        r = max(40, _size(src) * 0.6)
        _translate(s, r * math.cos(a), r * math.sin(a))
        # keep inside the canvas
        cx, cy = _centre(s)
        _translate(s, min(0, d.width - 10 - cx) + max(0, 10 - cx), min(0, d.height - 10 - cy) + max(0, 10 - cy))
        s.id = "__fake__"
        d.shapes.insert(rng.randrange(len(d.shapes) + 1), s)
        return s.id
    raise ValueError(kind)


def make_item(sample: dict, kind: str, level=None, seed: int = 0, allow_none: bool = True, n_options: int | None = None,
              reason: bool = False):
    """sample: a record from synth/synth_hard (needs 'svg', 'image').
    Returns dict(image, svg, answer, kind, level) or None if not applicable.
    The image is the original drawing; only the SVG is corrupted.
    n_options: if set (no-`none` mode), the prompt names n candidate ids, one of them the answer
    (difficulty knob: chance 1/n instead of 1/#elements)."""
    rng = random.Random(seed)
    d = parse(sample["svg"], strict=False)
    # unnamed shapes/dims get temporary ids so the answer can always be an id
    for i, s in enumerate(d.shapes):
        s.id = s.id or f"__s{i}"
    for i, k in enumerate(d.dims):
        k.id = k.id or f"__k{i}"
    if kind == "none":
        ans = "none"
    else:
        lv = level if level is not None else rng.choice(LEVELS[kind])
        ans = corrupt(d, kind, lv, rng)
        if ans is None:
            return None
        level = lv
    # neutral ids AFTER the corruption, so the id never gives the answer away
    new = _relabel(d, rng)
    if ans != "none":
        ans = new[ans]
    svg = to_svg(d)
    prompt = (PROMPT if allow_none else PROMPT_ONE)
    options = None
    if n_options and ans != "none":
        others = sorted(ids_in(svg) - {ans})
        options = sorted(rng.sample(others, min(n_options - 1, len(others))) + [ans], key=lambda x: (x[0], int(x[1:])))
        prompt = prompt.replace("Reply with only the id of the wrong element.",
                                "The wrong element is one of: " + ", ".join(options) + ". Reply with only its id.")
    if reason:
        prompt = re.sub(r"Reply with only (the|its) id[^.]*\.", REASON_SUFFIX, prompt)
    return dict(id=f"{sample['id']}-{kind}-{level}-{seed}", image=sample["image"], svg=svg,
                prompt=prompt + svg, answer=ans, kind=kind, level=level, family=sample.get("family"), options=options)


REASON_SUFFIX = ("First compare the drawing with the SVG in at most three short sentences, "
                 "then give the final line exactly as `Answer: <id>`.")


def answer_of(text: str):
    """Parse a model reply -> 'none' | 'e12' | 'k3' | None (format error).
    If the reply has an `Answer:` line (reasoning mode), only what follows the last one counts."""
    if "answer:" in text.lower():
        text = text[text.lower().rindex("answer:") + 7:]
    t = text.strip().strip("`'\".").lower()
    m = re.fullmatch(r"(none|[ek]\d+)", t)
    if m:
        return m.group(1)
    m = re.findall(r"\b(none|[ek]\d+)\b", t)
    return m[-1] if len(m) == 1 or (m and len(set(m)) == 1) else None


def critic_reward(text: str, item: dict, svg_ids: set | None = None, strict: bool = False):
    """1 exact, 0.05 valid-but-wrong, 0 format error / unknown id.
    strict: the reply must be the bare id (prose that merely mentions an id gets 0)."""
    if strict and "answer:" in text.lower():
        if not re.search(r"answer:\s*[`'\"]?(none|[ek]\d+)[`'\".]*\s*$", text.lower()):
            return 0.0
    elif strict and not re.fullmatch(r"\s*[`'\"]?(none|[ek]\d+)[`'\".]?\s*", text.lower()):
        return 0.0
    a = answer_of(text)
    if a is None:
        return 0.0
    if a == item["answer"]:
        return 1.0
    if a != "none" and svg_ids is not None and a not in svg_ids:
        return 0.0
    return 0.05


def ids_in(svg: str):
    return set(re.findall(r'id="([ek]\d+)"', svg))
