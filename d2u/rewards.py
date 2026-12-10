"""Layered, verifiable rewards for image -> D2U-SVG.

Training reward (main hypothesis): r_render, gated by r_format. The other terms are
computed for diagnosis (does pixel agreement also fix numbers and bindings?) and for
one ablation (render+dimcons); they are not optimised in the main run.

            label-free?  what it checks
r_format    yes          XML parses, schema + hacking guards pass  (gate)
r_render    yes          ink-overlay F-score between render(pred) and the INPUT image  <- reward
r_dimcons   yes          each dimension is internally consistent: written text ==
                         data-value (gate per dimension), value ~= geometric length x
                         scale, and the dimension line spans the anchors it claims
r_value     no (GT)      the set of written values matches the ground truth
r_bind      no (GT)      each GT dimension is bound to the right element class and
                         the right point (edge vs centerline, etc.)

"label-free" rewards need only the raster figure, so they can also be computed
on real ADA/BCA figures that have no ground-truth SVG.

White-background collapse
-------------------------
Pixel MSE/SSIM rewards on sparse line drawings are maximised by an almost
empty canvas (most pixels are white). SymVAE (arXiv 2512.03126) reports this
collapse and fixes it with normalisation. We avoid it by construction: r_render
is an F-score over ink pixels only, with a distance tolerance. An empty SVG has
recall 0 -> reward 0; a page-filling scribble has precision ~0 -> reward ~0.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt

from .render import Style, ink_mask, render
from .schema import Drawing, SchemaError, extract_svg, parse

DEFAULT_WEIGHTS = {
    # Main hypothesis: closing the gap between the drawing and the render of the model's
    # SVG teaches the model to read the drawing. So the training reward is render only.
    "render":         dict(render=1.0),
    # Ablation: add the label-free dimension-consistency term as a light auxiliary signal.
    "render+dimcons": dict(render=0.7, dimcons=0.3),
    # Cycle-2 variant (2026-12-10 reward diagnostic): half plain render, half per-class render F1.
    # Needs the GT SVG (synthetic data); without GT the clsf1 term is dropped and render is used alone.
    # Plain render barely notices a missing symbol (-0.03) but collapses at a 4px shift (-0.43);
    # per-class F1 drops 0.11 for one missing symbol and 0.33 when all symbols are missing.
    "render+clsf1":   dict(render=0.5, clsf1=0.5),
    # Evaluation/monitoring: total = render, but dimcons/value/bind are still computed and
    # logged as diagnostics (weight 0, never optimised).
    "monitor":        dict(render=1.0, dimcons=0.0, value=0.0, bind=0.0),
}


@dataclass
class RewardResult:
    total: float
    parts: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    error: str | None = None


# ---------------------------------------------------------------------------
def render_reward(pred: Drawing, ref_img, tol: float = 3.0):
    P = ink_mask(render(pred, Style()))
    ref = ref_img.convert("L")
    if ref.size != P.shape[::-1]:
        ref = ref.resize(P.shape[::-1])
    R = ink_mask(ref)
    if P.sum() == 0 or R.sum() == 0:
        return 0.0, dict(precision=0.0, recall=0.0)
    dR = distance_transform_edt(~R)
    dP = distance_transform_edt(~P)
    prec = float((dR[P] <= tol).mean())
    rec = float((dP[R] <= tol).mean())
    f = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return f, dict(precision=prec, recall=rec)


def _f_tol(P, R, tol):
    if P.sum() == 0 or R.sum() == 0:
        return 0.0
    dR, dP = distance_transform_edt(~R), distance_transform_edt(~P)
    p, r = float((dR[P] <= tol).mean()), float((dP[R] <= tol).mean())
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _class_layers(d: Drawing):
    """One Drawing per element class, plus one with only the annotation (dimensions + text)."""
    out = {}
    for c in sorted({s.cls for s in d.shapes}):
        out[c] = Drawing(d.width, d.height, shapes=[s for s in d.shapes if s.cls == c])
    out["_annotation"] = Drawing(d.width, d.height, dims=list(d.dims), texts=list(d.texts))
    return out


def clsf1_reward(pred: Drawing, gt: Drawing, tol: float = 3.0):
    """Semantic render reward: render every class of the GT and of the prediction on its own
    canvas and average the tolerance F-score over the classes (GT classes, plus any class only
    the prediction draws, which scores 0). A symbol drawn with the wrong
    class, or missing, costs its whole class instead of a few pixels of a shared canvas."""
    G, Pd = _class_layers(gt), _class_layers(pred)
    per = {}
    for c, g in G.items():
        Rg = ink_mask(render(g, Style()))
        if Rg.sum() == 0:
            continue
        per[c] = _f_tol(ink_mask(render(Pd[c], Style())), Rg, tol) if c in Pd else 0.0
    for c in Pd:   # classes the figure does not contain count as a failed class (no free hallucination)
        if c not in G and c != "_annotation" and ink_mask(render(Pd[c], Style())).any():
            per[c] = 0.0
    return (float(np.mean(list(per.values()))) if per else 0.0), dict(per_class=per)


def _num(t):
    try:
        return float(str(t).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


_NUMS = re.compile(r"\d+(?:\.\d+)?")


def _text_matches(k) -> bool:
    """Does what is written agree with data-value (mm)? Accepts mm, or inches (x 25.4)
    as in ADA's 'inches over millimetres' convention. 'var' dimensions (X < 80) pass."""
    if k.qual == "var":
        return bool(k.text)
    if k.value is None or not k.text:
        return False
    nums = [float(n) for t in (k.text, k.text2) if t for n in _NUMS.findall(t)]
    if not nums:
        return False
    v = k.value
    return any(abs(n - v) <= max(1.0, 0.005 * v) or abs(n * 25.4 - v) <= max(13.0, 0.02 * v) for n in nums)


def _span_along(line, p, q):
    """Distance between projections of p and q onto the dim-line direction."""
    x1, y1, x2, y2 = line
    L = math.hypot(x2 - x1, y2 - y1) or 1e-9
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    return abs((q[0] - p[0]) * ux + (q[1] - p[1]) * uy)


def dimcons_reward(pred: Drawing, mm_per_unit: float | None = None, rel_tol=0.05, align_tol=6.0):
    """Label-free dimension consistency. Returns (score, per-dim details)."""
    dims = [k for k in pred.dims if k.line is not None]
    if not dims:
        return 0.0, []
    lengths = [math.hypot(k.line[2] - k.line[0], k.line[3] - k.line[1]) for k in dims]
    implied = [k.value / L for k, L in zip(dims, lengths) if k.value and L > 1]
    if mm_per_unit is None:
        mm_per_unit = float(np.median(implied)) if implied else None
    out = []
    for k, L in zip(dims, lengths):
        text_ok = _text_matches(k)
        tol = rel_tol if k.qual in (None, "") else 0.20   # min/max/range figures are only roughly to scale
        if pred.not_to_scale or mm_per_unit is None or k.qual == "var":
            scale_ok = True
        else:
            scale_ok = bool(k.value and L > 1 and abs(k.value / L / mm_per_unit - 1) <= tol)
        _, a = pred.resolve(k.ref_from)
        _, b = pred.resolve(k.ref_to)
        align_ok = a is not None and b is not None and abs(_span_along(k.line, a, b) - L) <= align_tol
        out.append(dict(id=k.id, value=k.value, text_ok=text_ok, scale_ok=scale_ok, align_ok=align_ok))
    # a dimension whose written text disagrees with its data-value is wrong as a whole
    score = float(np.mean([d["text_ok"] * (d["scale_ok"] + d["align_ok"]) / 2 for d in out]))
    return score, out


def _match_values(pred_vals, gt_vals, rel=0.01, abs_mm=5):
    used, pairs = set(), []
    for gi, g in enumerate(gt_vals):
        best = None
        for pi, p in enumerate(pred_vals):
            if pi in used or p is None:
                continue
            if abs(p - g) <= max(rel * g, abs_mm):
                best = pi; break
        if best is not None:
            used.add(best); pairs.append((gi, best))
    return pairs


def value_reward(pred: Drawing, gt: Drawing):
    pv = [k.value for k in pred.dims]
    gv = [k.value for k in gt.dims]
    pairs = _match_values(pv, gv)
    if not gv:
        return 1.0, pairs
    p = len(pairs) / max(len(pv), 1); r = len(pairs) / len(gv)
    return (0.0 if p + r == 0 else 2 * p * r / (p + r)), pairs


def bind_reward(pred: Drawing, gt: Drawing, pairs, tol=8.0):
    """For each GT dimension: is the matched predicted dimension attached to
    the same KIND of element at the same POINT (both ends, order-free)?"""
    if not gt.dims:
        return 1.0, []
    det = []
    pm = {gi: pi for gi, pi in pairs}
    for gi, g in enumerate(gt.dims):
        ends_g = [gt.resolve(g.ref_from), gt.resolve(g.ref_to)]
        if gi not in pm:
            det.append(dict(gt=g.id, matched=False, score=0.0)); continue
        k = pred.dims[pm[gi]]
        ends_p = [pred.resolve(k.ref_from), pred.resolve(k.ref_to)]

        def end_ok(ge, pe):
            (gs, gp), (ps, pp) = ge, pe
            if ps is None or pp is None or gs is None:
                return 0.0
            cls_ok = ps.cls == gs.cls
            pos_ok = math.hypot(pp[0] - gp[0], pp[1] - gp[1]) <= tol
            return 0.5 * cls_ok + 0.5 * pos_ok

        s1 = end_ok(ends_g[0], ends_p[0]) + end_ok(ends_g[1], ends_p[1])
        s2 = end_ok(ends_g[0], ends_p[1]) + end_ok(ends_g[1], ends_p[0])
        sc = max(s1, s2) / 2
        det.append(dict(gt=g.id, pred=k.id, matched=True, score=sc,
                        gt_refs=(g.ref_from, g.ref_to), pred_refs=(k.ref_from, k.ref_to)))
    return float(np.mean([d["score"] for d in det])), det


# ---------------------------------------------------------------------------
def score(completion: str, ref_img, gt_svg: str | None = None, mm_per_unit: float | None = None,
          weights: dict | str = "monitor") -> RewardResult:
    """Score one model completion. `ref_img` is the input raster image."""
    w = DEFAULT_WEIGHTS[weights] if isinstance(weights, str) else weights
    svg = extract_svg(completion)
    if svg is None:
        return RewardResult(0.0, dict(format=0.0), error="no <svg> block")
    try:
        pred = parse(svg)
    except SchemaError as e:
        return RewardResult(0.0, dict(format=0.0), error=str(e))
    parts, info = dict(format=1.0), {}
    if "render" in w:
        parts["render"], info["render"] = render_reward(pred, ref_img)
    if "dimcons" in w:
        parts["dimcons"], info["dimcons"] = dimcons_reward(pred, mm_per_unit)
    gt = parse(gt_svg) if gt_svg and ({"value", "bind", "clsf1"} & set(w)) else None
    if "clsf1" in w:
        if gt is not None:
            parts["clsf1"], info["clsf1"] = clsf1_reward(pred, gt)
        else:   # no GT (real figures): fall back to the label-free terms only
            w = {k: v for k, v in w.items() if k != "clsf1"}
    if gt is not None and ({"value", "bind"} & set(w)):
        v, pairs = value_reward(pred, gt)
        if "value" in w:
            parts["value"] = v
        if "bind" in w:
            parts["bind"], info["bind"] = bind_reward(pred, gt, pairs)
    total = sum(w[k] * parts.get(k, 0.0) for k in w) / sum(w.values())
    return RewardResult(float(total), parts, info)
