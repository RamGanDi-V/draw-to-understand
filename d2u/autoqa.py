"""Automatic, verifiable drawing questions from a vector PDF (Caltrans standard plans).

Hand-written items are few (88), too few to locate *where* models break with confidence. Every
answer here is computed from the PDF itself (text layer and vector paths), so thousands of items can
be drawn at any annotation size, and the same items can serve as verifiable rewards for training a
small model. Three task families, all pointed at with a red box (no search needed):

  read       the text of one word inside the red box                (reading tiny annotations)
  dots       how many solid dots (rebar-style symbols) in the red box  (symbol-only counting)
  label      how many times a short label (e.g. "Typ", "#6") occurs in the red box (repeated marks)

A solid dot is drawn in these sheets as a stack of concentric circles (a thick dot); a group of at
least `min_rings` concentric circles with radius below `max_r` counts as one dot. Items are filtered
for ambiguity: the read word must be unique on the sheet; dot and label boxes must have clear margins
(no dot or label occurrence within `pad` of the box edge, so a counting answer does not depend on
where exactly the box is drawn).
"""
from __future__ import annotations

import random
import re

import pymupdf as fitz

from . import diag


def plan_name(page) -> str:
    t = page.get_text()
    m = re.search(r"(RSP [A-Z0-9]+(?:-[A-Z0-9]+)?) DATED", t) or re.search(r"\n([A-Z]{1,3}\d{1,3}[A-Z0-9]*)\n2023 STA", t)
    return m.group(1) if m else f"sheet p{page.number + 1}"


def _title_block(b) -> bool:
    """Title block / border area at the right and bottom of the sheet (same layout on all sheets)."""
    x = (b[0] + b[2]) / 2
    y = (b[1] + b[3]) / 2
    return x > 0.79 or y < 0.12 or y > 0.86


def dots(page, max_r: float = 3.0, min_rings: int = 4):
    """Centres (normalised) of thick dots = groups of >= min_rings concentric small circles that
    fill the disc (the smallest ring is under 40 % of the largest), i.e. that render solid black."""
    d0 = diag._disp_rect(page)
    M = page.rotation_matrix if page.rotation else fitz.Identity
    circ = []
    for d in page.get_drawings():
        its = d["items"]
        r = fitz.Rect(d["rect"])
        if len(its) == 4 and all(i[0] == "c" for i in its) and abs(r.width - r.height) < 0.15 * max(r.width, 1e-6) \
                and r.width / 2 <= max_r:
            c = fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2) * M
            circ.append(((c.x - d0.x0) / d0.width, (c.y - d0.y0) / d0.height, r.width / 2))
    groups = []   # [x, y, rmax, n, rmin]
    tol = 0.6 / d0.width
    for x, y, rr in sorted(circ, key=lambda c: -c[2]):
        for g in groups:
            if abs(g[0] - x) < tol and abs(g[1] - y) < tol * d0.width / d0.height:
                g[3] += 1
                g[4] = min(g[4], rr)
                break
        else:
            groups.append([x, y, rr, 1, rr])
    return [(g[0], g[1]) for g in groups if g[3] >= min_rings and g[4] <= 0.4 * g[2]]


STOP = {"OF", "AND", "THE", "SEE", "FOR", "TO", "AT", "IN", "ON", "OR", "WITH", "BY", "IS", "BE", "AS", "IF", "NO", "NOT"}


def _inside(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def _clear_margin(points, b, pad):
    """No point within `pad` of the box border, so the count does not hinge on the exact box edge."""
    grown = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)
    shrunk = (b[0] + pad, b[1] + pad, b[2] - pad, b[3] - pad)
    return not any(_inside(p, grown) and not _inside(p, shrunk) for p in points)


def make_items(doc, pages=None, per_page: int = 6, seed: int = 0, pad: float = 0.008) -> list[diag.Item]:
    rng = random.Random(seed)
    items = []
    for pno in pages or range(len(doc)):
        page = doc[pno]
        plan = plan_name(page)
        ws = [w for w in diag.words(page) if not _title_block(w["b"])]
        counts = {}
        for w in ws:
            counts[w["t"]] = counts.get(w["t"], 0) + 1
        made = []
        # read: unique, 3-10 characters, letters and digits (no lone punctuation)
        cand = [w for w in ws if counts[w["t"]] == 1 and 3 <= len(w["t"]) <= 10 and re.fullmatch(r"[A-Za-z0-9#'\"./-]+", w["t"])
                and re.search(r"[A-Za-z0-9]{2}", w["t"])]
        rng.shuffle(cand)
        for w in cand[:2]:
            b = w["b"]
            mark = [b[0] - 0.003, b[1] - 0.003, b[2] + 0.003, b[3] + 0.003]
            made.append(dict(id=f"p{pno + 1}_read_{len(made)}", q="What text is written inside the red box?",
                             a=w["t"], kind="text", mark=mark, type="read"))
        # dots: boxes around clusters of thick dots
        pts = [p for p in dots(page) if not _title_block((p[0], p[1], p[0], p[1]))]
        rng.shuffle(pts)
        tried = 0
        for p in pts:
            if tried >= 30 or sum(1 for m in made if m["type"] == "dots") >= 2:
                break
            tried += 1
            hw, hh = rng.uniform(0.02, 0.07), rng.uniform(0.02, 0.09)
            b = [max(0, p[0] - hw), max(0, p[1] - hh), min(1, p[0] + hw), min(1, p[1] + hh)]
            n = sum(_inside(q, b) for q in pts)
            if 3 <= n <= 30 and _clear_margin(pts, b, pad):
                made.append(dict(id=f"p{pno + 1}_dots_{len(made)}", q="How many solid black dots (bar symbols) are inside the red box?",
                                 a=str(n), kind="count", mark=b, type="dots"))
        # label: repeated short labels
        labs = [t for t, c in counts.items() if c >= 3 and 2 <= len(t) <= 6 and re.fullmatch(r"[A-Z#][A-Z0-9#'\"-]*", t)
                and t not in STOP]
        rng.shuffle(labs)
        for t in labs[:3]:
            occ_w = [w for w in ws if w["t"] == t]
            occ = [((w["b"][0] + w["b"][2]) / 2, (w["b"][1] + w["b"][3]) / 2) for w in occ_w]
            c = rng.choice(occ)
            hw, hh = rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.12)
            b = [max(0, c[0] - hw), max(0, c[1] - hh), min(1, c[0] + hw), min(1, c[1] + hh)]
            n = sum(_inside(q, b) for q in occ)
            # look-alikes (same letters in another word or case) inside the box would make the count ambiguous
            near = [w for w in ws if t.lower() in w["t"].lower() and w["t"] != t
                    and _inside(((w["b"][0] + w["b"][2]) / 2, (w["b"][1] + w["b"][3]) / 2), b)]
            corners = [(w["b"][i], w["b"][j]) for w in occ_w for i in (0, 2) for j in (1, 3)]
            if n >= 2 and not near and _clear_margin(occ + corners, b, pad):
                made.append(dict(id=f"p{pno + 1}_label_{len(made)}",
                                 q=f"How many times does the text \"{t}\" appear inside the red box?",
                                 a=str(n), kind="count", mark=b, type="label"))
                break
        for m in made[:per_page]:
            mk = m["mark"]
            box = [max(0, mk[0] - 0.05), max(0, mk[1] - 0.05), min(1, mk[2] + 0.05), min(1, mk[3] + 0.05)]
            items.append(diag.Item(id=m["id"], page=pno + 1, plan=plan, level={"read": "L0"}.get(m["type"], "L1"),
                                   q=m["q"], a=m["a"], kind=m["kind"], box=box, mark=mk, type=m["type"]))
    return items
