"""Diagnostic benchmark: do VLMs really fail on dense regulatory drawings, and why?

Source: Caltrans 2023 Revised Standard Plans (vector PDF, 130 sheets). Questions are tied to a
sheet and to an *evidence box* (normalised x0, y0, x1, y1 on the page as displayed, i.e. after the
PDF page rotation). Each question is asked under controlled conditions that separate the causes of
a failure:

  full      the whole sheet, ~1 MP (what a user would upload)
  hires     the whole sheet, ~3 MP (is it just resolution?)
  crop      only the evidence box, rendered sharp (is it search, or understanding?)
  text      no image (is the answer guessable from the question / priors?)
  ocr       whole sheet + every word of the sheet with its position, from the PDF text layer
            (perfect OCR: if the model still fails, reading is not the problem)
  struct    whole sheet + the vector structure of the evidence box (or the sheet), read from the PDF:
            line segments, circles and words with coordinates ("oracle structure injection": if the
            model still fails, perceiving the primitives is not the problem, composing them is)
  draw      draw-then-answer: the model first redraws the relevant part as a small SVG, then answers
            (does making the structure explicit help, without any training?)
  cf        counterfactual: one number in the evidence is replaced in the PDF itself and the sheet
            is re-rendered; the answer must change with it (does the model look, or recall?)

Everything is rendered from the PDF, so the images are exact and the edits are clean.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

import pymupdf as fitz
from PIL import Image, ImageDraw

CALTRANS_URL = ("https://dot.ca.gov/-/media/dot-media/programs/design/documents/"
                "locked_entire-2023-revised-standard-plans_130-sheets-a11y.pdf")
CONDITIONS = ("full", "hires", "crop", "text", "ocr", "cf")
CONDITIONS_V2 = ("full", "crop", "text", "struct", "draw")
PIXELS = {"full": 1024 * 1024, "hires": 2200 * 1300, "crop": 1024 * 1024, "ocr": 1024 * 1024, "cf": 1024 * 1024,
          "struct": 1024 * 1024, "draw": 1024 * 1024}
NEW_TOKENS = {"draw": 1536}
# size ladder: the item's sheet placed in a k x k set of other sheets, sent at a fixed pixel budget,
# so the same annotation gets k times smaller (1x1 = 11x17 in sheet, 2x2 ~ ANSI D 22x34, 3x3 ~ 33x51)
MOSAIC = {"m1": 1, "m2": 2, "m3": 3, "m4": 4}
MOSAIC_PIXELS = 2200 * 1300
CONDITIONS_SIZE = tuple(MOSAIC)
PIXELS.update({c: MOSAIC_PIXELS for c in MOSAIC})   # draw-then-answer needs room for the sketch; everything else is short


def fetch_pdf(dest_dir: str, url: str = CALTRANS_URL) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, os.path.basename(url))
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})
        with urllib.request.urlopen(req) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


# ---------------------------------------------------------------- geometry on rotated pages
def _disp_rect(page) -> fitz.Rect:
    """The page rectangle as displayed (PyMuPDF's page.rect already includes /Rotate; the text
    layer and clip rectangles use unrotated coordinates)."""
    return page.rect


def norm_to_pdf(page, box) -> fitz.Rect:
    """Normalised box on the displayed page -> rectangle in unrotated PDF coordinates."""
    d = _disp_rect(page)
    r = fitz.Rect(d.x0 + box[0] * d.width, d.y0 + box[1] * d.height,
                  d.x0 + box[2] * d.width, d.y0 + box[3] * d.height)
    return r * page.derotation_matrix if page.rotation else r


def pdf_to_norm(page, rect) -> list[float]:
    d = _disp_rect(page)
    r = fitz.Rect(rect) * page.rotation_matrix if page.rotation else fitz.Rect(rect)
    return [round((r.x0 - d.x0) / d.width, 4), round((r.y0 - d.y0) / d.height, 4),
            round((r.x1 - d.x0) / d.width, 4), round((r.y1 - d.y0) / d.height, 4)]


# ---------------------------------------------------------------- vector structure ("oracle" perception)
def _npt(page, p):
    """PDF point -> normalised displayed-page point."""
    d = _disp_rect(page)
    q = fitz.Point(p) * page.rotation_matrix if page.rotation else fitz.Point(p)
    return (q.x - d.x0) / d.width, (q.y - d.y0) / d.height


def _clip_seg(a, b, f):
    """Liang-Barsky clip of segment a-b to frame f = (x0, y0, x1, y1); None if outside."""
    (x0, y0), (x1, y1) = a, b
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - f[0]), (dx, f[2] - x0), (-dy, y0 - f[1]), (dy, f[3] - y0)):
        if p == 0:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


_PRIM_CACHE = {}


def _page_prims(page):
    """All segments / circles / small fills of a page in normalised displayed coordinates (cached:
    a dense sheet has ~35k paths, so this is done once per page)."""
    import numpy as np
    key = (id(page.parent), page.number)
    if key in _PRIM_CACHE:
        return _PRIM_CACHE[key]
    d0 = _disp_rect(page)
    M = page.rotation_matrix if page.rotation else fitz.Identity
    pts, circ, fills = [], [], []

    def n(p):
        q = fitz.Point(p) * M
        return (q.x - d0.x0) / d0.width, (q.y - d0.y0) / d0.height
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        its = d["items"]
        if len(its) == 4 and all(i[0] == "c" for i in its) and abs(r.width - r.height) < 0.15 * max(r.width, r.height, 1e-6):
            a, b = n(r.tl), n(r.br)
            circ.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, abs(b[0] - a[0]) / 2))
            continue
        if d.get("fill") is not None and max(r.width, r.height) < 12:
            a, b = n(r.tl), n(r.br)
            fills.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        for it in its:
            if it[0] == "l":
                pts.append(n(it[1]) + n(it[2]))
            elif it[0] == "c":
                pts.append(n(it[1]) + n(it[4]))
            elif it[0] in ("re", "qu"):
                q = it[1].quad if it[0] == "re" else it[1]
                for u, v in ((q.ul, q.ur), (q.ur, q.lr), (q.lr, q.ll), (q.ll, q.ul)):
                    pts.append(n(u) + n(v))
    out = (np.array(pts or [[0, 0, 0, 0]], dtype=float), np.array(circ or [[0, 0, 0]], dtype=float),
           np.array(fills or [[-1, -1]], dtype=float))
    _PRIM_CACHE[key] = out
    return out


def primitives(page, box=None):
    """Line segments, circles and small filled shapes of the vector drawing inside `box` (or the
    whole sheet), as integers in 0-1000 of that frame (so a small box is described finely).
    Circles are paths of four Bezier curves with a square bounding box (concentric copies, used
    to draw thick dots, are merged); other curves are kept as their chords."""
    segs, circ, fil = _page_prims(page)
    f = tuple(box) if box else (0.0, 0.0, 1.0, 1.0)
    sx, sy = 1000 / (f[2] - f[0]), 1000 / (f[3] - f[1])
    to = lambda x, y: (int(round((x - f[0]) * sx)), int(round((y - f[1]) * sy)))
    lo_x, hi_x = segs[:, [0, 2]].min(1), segs[:, [0, 2]].max(1)
    lo_y, hi_y = segs[:, [1, 3]].min(1), segs[:, [1, 3]].max(1)
    keep = (hi_x >= f[0]) & (lo_x <= f[2]) & (hi_y >= f[1]) & (lo_y <= f[3])
    lines = set()
    for x0, y0, x1, y1 in segs[keep]:
        c = _clip_seg((x0, y0), (x1, y1), f)
        if c:
            a, b = to(*c[0]), to(*c[1])
            if a != b:
                lines.add(tuple(sorted((a, b))))
    ins = lambda x, y: f[0] <= x <= f[2] and f[1] <= y <= f[3]
    cs = [(*to(x, y), max(1, int(round(r * sx)))) for x, y, r in circ if r > 0 and ins(x, y)]
    merged = []   # concentric copies (thick dots): biggest radius first
    for x, y, r in sorted(cs, key=lambda c: -c[2]):
        if not any((x - u) ** 2 + (y - v) ** 2 <= min(10, max(2, 0.3 * w)) ** 2 for u, v, w in merged):
            merged.append((x, y, r))
    fills = sorted({to(x, y) for x, y in fil if ins(x, y)})
    return sorted(lines), sorted(merged), fills


def struct_prompt(page, box=None, max_lines: int = 700, max_words: int = 600) -> str:
    """The 'perfect perception' context: primitives + words of the evidence box (or whole sheet).
    Long lists keep the longest segments (short ones are mostly hatching and arrowheads)."""
    lines, circles, fills = primitives(page, box)
    if len(lines) > max_lines:
        lines = sorted(lines, key=lambda s: -((s[0][0] - s[1][0]) ** 2 + (s[0][1] - s[1][1]) ** 2))[:max_lines]
        lines.sort()
    f = tuple(box) if box else (0.0, 0.0, 1.0, 1.0)
    ws = []
    for w in words(page, box)[:max_words]:
        cx, cy = (w["b"][0] + w["b"][2]) / 2, (w["b"][1] + w["b"][3]) / 2
        ws.append(f"{w['t']}@({int(1000 * (cx - f[0]) / (f[2] - f[0]))},{int(1000 * (cy - f[1]) / (f[3] - f[1]))})")
    frame = ("the region of the sheet that holds the evidence (the image still shows the whole sheet; "
             "coordinates are relative to that region)") if box else "the whole sheet"
    return (f"Vector structure of {frame}, read from the CAD file. Coordinates x,y in 0-1000 from the "
            "top-left corner of that frame.\n"
            f"LINES x1,y1,x2,y2 ({len(lines)}): " + " ".join(f"{a[0]},{a[1]},{b[0]},{b[1]}" for a, b in lines) + "\n"
            f"CIRCLES cx,cy,r ({len(circles)}): " + " ".join(f"{x},{y},{r}" for x, y, r in circles) + "\n"
            f"FILLED small shapes x,y ({len(fills)}): " + " ".join(f"{x},{y}" for x, y in fills) + "\n"
            f"WORDS word@(x,y) ({len(ws)}): " + " ".join(ws) + "\n\n")


DRAW_HEAD = ("Before answering, redraw the part of the drawing you need for this question as a compact SVG "
             "(viewBox 0 0 1000 1000, only the relevant elements: lines, circles, simple shapes and their text "
             "labels, at their positions on the sheet). Then check the question against your SVG. ")
DRAW_TAIL = "After the SVG, write the final answer on the last line as 'Answer: <answer>'. "


def final_answer(pred: str) -> str:
    """Text after the last 'Answer:' (draw-then-answer output); the whole output if there is none."""
    if not pred:
        return pred
    m = list(re.finditer(r"answer\s*[:：]", pred, re.I))
    return pred[m[-1].end():].strip().strip("*` ") if m else pred.strip().split("\n")[-1]


# ---------------------------------------------------------------- rendering
def render(page, max_pixels: int = PIXELS["full"], box=None, mark=None) -> Image.Image:
    """Render the displayed page (or a normalised box of it) to about max_pixels.
    `mark`: optional normalised box drawn as a red rectangle (for 'read the boxed text' items)."""
    d = _disp_rect(page)
    # get_pixmap clips in displayed coordinates (unlike the text layer)
    clip = fitz.Rect(d.x0 + box[0] * d.width, d.y0 + box[1] * d.height,
                     d.x0 + box[2] * d.width, d.y0 + box[3] * d.height) if box else d
    w = d.width * ((box[2] - box[0]) if box else 1)
    h = d.height * ((box[3] - box[1]) if box else 1)
    zoom = (max_pixels / (w * h)) ** 0.5
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if mark:
        bx = box or (0, 0, 1, 1)
        sx, sy = img.width / (bx[2] - bx[0]), img.height / (bx[3] - bx[1])
        r = [(mark[0] - bx[0]) * sx, (mark[1] - bx[1]) * sy, (mark[2] - bx[0]) * sx, (mark[3] - bx[1]) * sy]
        ImageDraw.Draw(img).rectangle(r, outline=(230, 0, 0), width=max(2, img.width // 400))
    return img


# ---------------------------------------------------------------- text layer
def words(page, box=None) -> list[dict]:
    """Words of the text layer with normalised boxes on the displayed page, reading order."""
    out = []
    clip = norm_to_pdf(page, box) if box else None
    for x0, y0, x1, y1, w, *_ in page.get_text("words", clip=clip):
        if not w.strip():
            continue
        out.append({"t": w, "b": pdf_to_norm(page, (x0, y0, x1, y1))})
    out.sort(key=lambda o: (round(o["b"][1], 2), o["b"][0]))
    return out


def ocr_prompt(page, max_words: int = 900) -> str:
    """The 'perfect OCR' context: every word with its centre in 0-1000 page coordinates."""
    ws = words(page)[:max_words]
    items = [f"{w['t']}@({int(500 * (w['b'][0] + w['b'][2]))},{int(500 * (w['b'][1] + w['b'][3]))})" for w in ws]
    return ("Text found on the sheet, as word@(x,y) with x,y in 0-1000 from the top-left corner:\n"
            + " ".join(items) + "\n\n")


def find(page, text: str, box=None) -> list[list[float]]:
    """Normalised boxes of every occurrence of `text` (optionally only inside `box`)."""
    clip = norm_to_pdf(page, box) if box else None
    return [pdf_to_norm(page, r) for r in page.search_for(text, clip=clip)]


# ---------------------------------------------------------------- counterfactual edit
def replace_text(doc, page_no: int, old: str, new: str, box=None, nth: int = -1) -> fitz.Document:
    """One-page copy of `doc` with `old` replaced by `new` (nth occurrence inside `box`, or every
    occurrence with nth=-1). Vector graphics are untouched; the new text is written with the same
    size and direction as the old one (Helvetica instead of the CAD font)."""
    out = fitz.open()
    out.insert_pdf(doc, from_page=page_no, to_page=page_no)
    p = out[0]
    clip = norm_to_pdf(p, box) if box else None
    hits = p.search_for(old, clip=clip)
    if not hits or nth >= len(hits):
        raise ValueError(f"'{old}' not found on page {page_no + 1} in box {box}")
    hits = hits if nth < 0 else [hits[nth]]
    styles = []
    for r in hits:
        size, direction = 4.5, (1, 0)
        for b in p.get_text("dict", clip=r)["blocks"]:
            for l in b.get("lines", []):
                for sp in l["spans"]:
                    if sp["text"].strip():
                        size, direction = sp["size"], l["dir"]
        styles.append((r, size, direction))
        # the CAD glyphs (inch marks especially) reach past the text-layer box: pad along the text
        dx, dy = round(direction[0]), round(direction[1])
        pad = fitz.Rect(r)
        if dx:   # horizontal text
            pad.x0 -= 0.15 * size; pad.x1 += 0.15 * size
            pad.x1 += 0.45 * size if dx > 0 else 0; pad.x0 -= 0.45 * size if dx < 0 else 0
            pad.y0 -= 0.1 * size; pad.y1 += 0.1 * size
        else:    # vertical text (on rotated sheets most text is vertical in PDF space)
            pad.y0 -= 0.15 * size; pad.y1 += 0.15 * size
            pad.y1 += 0.45 * size if dy > 0 else 0; pad.y0 -= 0.45 * size if dy < 0 else 0
            pad.x0 -= 0.1 * size; pad.x1 += 0.1 * size
        p.add_redact_annot(pad, fill=(1, 1, 1))   # white patch: some CAD glyphs are vector strokes, not text
    p.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    for r, size, direction in styles:
        angle = {(1, 0): 0, (0, -1): 90, (-1, 0): 180, (0, 1): 270}.get(tuple(round(c) for c in direction), 0)
        origin = {0: r.bl + (0, -0.2 * size), 90: r.br + (-0.2 * size, 0),
                  180: r.tr + (0, 0.2 * size), 270: r.tl + (0.2 * size, 0)}[angle]
        p.insert_text(origin, new, fontsize=size, fontname="helv", rotate=angle, color=(0, 0, 0))
    return out


# ---------------------------------------------------------------- items, prompts, scoring
@dataclass
class Item:
    id: str
    page: int                 # 1-based page in the PDF
    plan: str                 # e.g. "RSP D86B"
    level: str                # L0 read, L1 perceive/count, L2 bind, L3 cross-view/table
    q: str
    a: str
    kind: str                 # num | ftin | text | count | choice | list
    box: list = field(default_factory=list)   # evidence box (normalised, displayed page)
    mark: list = field(default_factory=list)  # optional red box drawn on the image
    cf: dict = field(default_factory=dict)    # {"old","new","a","box"?,"nth"?}
    note: str = ""
    type: str = ""            # v2 failure type: search | symbol_count | line_follow | cross_view | cross_sheet


def load_items(path: str) -> list[Item]:
    with open(path) as f:
        raw = json.load(f)
    return [Item(**{k: v for k, v in r.items() if not k.startswith("_")}) for r in raw["items"]]


SUFFIX = {
    "num": "Answer with only the number.",
    "ftin": "Answer with only the dimension as written on the drawing, e.g. 2'-6\".",
    "count": "Answer with only the count as a number.",
    "choice": "Answer with only the letter of the correct option.",
    "text": "Answer with only the requested text as written on the drawing.",
    "list": "Answer with only the items, comma separated.",
}
SYSTEM = "You are reading a sheet of engineering standard plans. Answer the question about the drawing."


def prompt(item: Item, cond: str, page=None) -> str:
    head = ""
    if cond == "text":
        head = "(The drawing is not shown. Answer as best you can.)\n"
    elif cond == "ocr":
        head = ocr_prompt(page)
    elif cond == "crop":
        head = "(The image is a crop of the sheet that contains the part needed to answer.)\n"
    elif cond == "struct":
        head = struct_prompt(page, item.box or None)
    if cond == "draw":
        return (f"Sheet: Caltrans {item.plan}.\n{item.q}\n{DRAW_HEAD}{DRAW_TAIL}"
                f"In the answer line: {SUFFIX[item.kind][0].lower()}{SUFFIX[item.kind][1:]}")
    return f"{head}Sheet: Caltrans {item.plan}.\n{item.q}\n{SUFFIX[item.kind]}"


def _norm_ftin(s: str):
    s = s.replace("’", "'").replace("”", '"').replace("''", '"').replace(" ", "")
    m = re.search(r"(\d+)'-?(\d+)?(?:\s*(\d)/(\d))?\"?", s)
    if m:
        inch = float(m.group(2) or 0) + (float(m.group(3)) / float(m.group(4)) if m.group(3) else 0)
        return 12 * float(m.group(1)) + inch
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:(\d)/(\d))?\"", s)
    if m:
        return float(m.group(1)) + (float(m.group(2)) / float(m.group(3)) if m.group(2) else 0)
    return None


def _canon(s: str) -> str:
    return re.sub(r"[^a-z0-9#@/\-]", "", s.lower().replace("’", "'"))


_ECHO = re.compile(r"answer with only[^\n]*|a number(?: in inches)?, yes/no, or a letter\.?", re.I)


def _choice(ans: str):
    """Option letter from a free answer. Strict on purpose: a 2B model often echoes the
    instruction ("... or a letter") or starts with the article "A", which a plain \\b[a-e]\\b
    search scores as option A."""
    t = _ECHO.sub(" ", ans).strip()
    m = re.match(r"^\(?([A-Ea-e])\)?(?:[.):\s]|$)", t)
    if m and (len(t) <= 4 or m.group(1).isupper() and not re.match(r"^A [a-z]", t)):
        return m.group(1).upper()
    m = re.search(r"(?:answer|option)(?: is)?\W{0,4}\(?([A-E])\b", t, re.I)
    return m.group(1).upper() if m else None


def score(pred: str, gold: str, kind: str) -> bool:
    """Right if the first line or the last line holds the answer: some frontier models write a
    short explanation before the final answer even when told to answer only."""
    if pred is None:
        return False
    pred = pred.replace("**", "")      # markdown bold around the answer
    lines = [ln for ln in pred.strip().split("\n") if ln.strip()]
    if kind == "list" or len(lines) <= 1:
        return _score1(pred, gold, kind)
    last = re.sub(r"^\W*(final\s+)?answer\W*", "", lines[-1].strip(), flags=re.I).strip("*` ")
    if kind in ("num", "count"):   # "Total: 1 + 4 = **5**": the result is the last number
        nums = re.findall(r"-?\d+(?:\.\d+)?", last.replace(",", ""))
        last = nums[-1] if nums else last
    return _score1(lines[0], gold, kind) or _score1(last, gold, kind)


def _score1(pred: str, gold: str, kind: str) -> bool:
    """Lenient but exact on the value: dimensions compared in inches, counts as integers,
    text and lists case/space-insensitive (lists as sets)."""
    if pred is None:
        return False
    p = pred.strip().split("\n")[0] if kind != "list" else pred.strip()
    if kind == "ftin":
        a, b = _norm_ftin(p), _norm_ftin(gold)
        return a is not None and b is not None and abs(a - b) < 1e-6
    if kind in ("num", "count"):
        if "=" in p:                   # "1 + 4 = 5": the result follows the last '='
            p = p.rsplit("=", 1)[1]
        m = re.search(r"-?\d+(?:\.\d+)?", p.replace(",", ""))
        return bool(m) and abs(float(m.group(0)) - float(gold)) < 1e-6
    if kind == "choice":
        c = _choice(pred)
        return c is not None and c == gold.upper()
    if kind == "list":
        sp = {_canon(x) for x in re.split(r"[,;\n]| and ", p) if _canon(x)}
        sg = {_canon(x) for x in gold.split(",") if _canon(x)}
        return sp == sg
    return _canon(gold) in _canon(p) and len(_canon(p)) <= 3 * len(_canon(gold)) + 4


# ---------------------------------------------------------------- building the image for a condition
def build_input(doc, item: Item, cond: str):
    """Returns (image or None, prompt, gold answer) for one item under one condition."""
    page = doc[item.page - 1]
    if cond == "text":
        return None, prompt(item, cond), item.a
    if cond == "cf":
        if not item.cf:
            return None
        cdoc = replace_text(doc, item.page - 1, item.cf["old"], item.cf["new"],
                            box=item.cf.get("box") or item.box or None, nth=item.cf.get("nth", -1))
        img = render(cdoc[0], PIXELS["cf"], mark=item.mark or None)
        return img, prompt(item, cond), item.cf["a"]
    if cond == "crop":
        if not item.box:
            return None
        return render(page, PIXELS["crop"], box=item.box, mark=item.mark or None), prompt(item, cond), item.a
    if cond in MOSAIC:
        k = MOSAIC[cond]
        img, r, c = mosaic(doc, item, k)
        head = "" if k == 1 else (f"(The image shows a {k} x {k} set of standard plan sheets. The question is about "
                                  f"the sheet in row {r}, column {c}, counting from the top-left.)\n")
        return img, head + prompt(item, "full"), item.a
    img = render(page, PIXELS[cond], mark=item.mark or None)
    return img, prompt(item, cond, page), item.a


# ---------------------------------------------------------------- size ladder (sheet mosaics)
def _mosaic_layout(doc, item: Item, k: int):
    import random
    rng = random.Random(f"{item.id}|{k}")
    pool = [i for i in range(len(doc)) if i != item.page - 1]
    others = rng.sample(pool, k * k - 1)
    pos = rng.randrange(k * k)
    pages = others[:pos] + [item.page - 1] + others[pos:]
    d = _disp_rect(doc[item.page - 1])
    cw = int((MOSAIC_PIXELS / (k * k) * d.width / d.height) ** 0.5)
    ch = int(cw * d.height / d.width)
    return pages, pos, cw, ch


def mosaic(doc, item: Item, k: int) -> tuple:
    """(image, row, col): the item's sheet at a seeded position among k*k-1 other sheets."""
    pages, pos, cw, ch = _mosaic_layout(doc, item, k)
    img = Image.new("RGB", (k * cw + (k - 1) * 4, k * ch + (k - 1) * 4), (150, 150, 150))
    for j, pno in enumerate(pages):
        mark = item.mark if pno == item.page - 1 and item.mark else None
        tile = render(doc[pno], int(cw * ch * 1.05), mark=mark).resize((cw, ch), Image.LANCZOS)
        img.paste(tile, ((j % k) * (cw + 4), (j // k) * (ch + 4)))
    return img, pos // k + 1, pos % k + 1


def text_px(doc, item: Item, k: int) -> float:
    """Median font height, in pixels of the model input, of the text in the evidence box (whole
    sheet if no box) when the sheet is one tile of a k x k mosaic at MOSAIC_PIXELS."""
    import statistics
    page = doc[item.page - 1]
    _, _, cw, _ = _mosaic_layout(doc, item, k)
    clip = norm_to_pdf(page, item.box) if item.box else None
    sizes = [sp["size"] for b in page.get_text("dict", clip=clip)["blocks"] for ln in b.get("lines", [])
             for sp in ln["spans"] if sp["text"].strip()]
    if not sizes:
        return float("nan")
    return round(statistics.median(sizes) * cw / _disp_rect(page).width, 2)


# ---------------------------------------------------------------- runners
class HFRunner:
    """Local transformers model (Qwen3-VL / Qwen3.5 / InternVL ... with a chat template)."""

    def __init__(self, model_id: str, dtype=None, device_map="auto"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=dtype or (torch.bfloat16), device_map=device_map).eval()
        self.name = model_id.split("/")[-1]

    def __call__(self, image, text, max_pixels=PIXELS["full"], max_new_tokens=64) -> str:
        import torch
        content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": text}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": getattr(self, "system", SYSTEM)}]}, {"role": "user", "content": content}]
        kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        extra = {"images_kwargs": {"max_pixels": max_pixels}} if image is not None else {}
        try:
            enc = self.proc.apply_chat_template(msgs, enable_thinking=False, **kw, **extra)
        except TypeError:
            enc = self.proc.apply_chat_template(msgs, **kw, **extra)
        enc = enc.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def run(runner, doc, items, conds=CONDITIONS, out_path=None, log=print):
    """Ask every item under every condition; resumable (skips rows already in out_path)."""
    done = set()
    if out_path and os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["model"], r["id"], r["cond"]))
    rows = []
    for it in items:
        for c in conds:
            if (runner.name, it.id, c) in done:
                continue
            built = build_input(doc, it, c)
            if built is None:
                continue
            img, text, gold = built
            kw = {"max_new_tokens": NEW_TOKENS[c]} if c in NEW_TOKENS else {}
            ans = runner(img, text, max_pixels=PIXELS.get(c, PIXELS["full"]), **kw)
            scored = final_answer(ans) if c == "draw" else ans
            r = {"model": runner.name, "id": it.id, "cond": c, "level": it.level, "type": it.type,
                 "pred": ans, "gold": gold, "ok": score(scored, gold, it.kind)}
            r.update(getattr(runner, "last", None) or {})
            rows.append(r)
            if out_path:
                with open(out_path, "a") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            log(f"{r['model'][:14]:14s} {it.id:22s} {c:5s} ok={int(r['ok'])}  pred={ans[:40]!r}  gold={gold!r}")
    return rows


# ---------------------------------------------------------------- control: simple code figures (ADA)
# One instruction per answer kind. A shared "a number, yes/no, or a letter" instruction made
# Qwen3-VL-2B answer "Yes" to most number questions, which measures prompt following, not reading.
_ADA_SUFFIX = {"num": "Answer with only the number{unit}.", "yesno": "Answer with only yes or no.",
               "choice": "Answer with only the letter of the correct option."}


def _ada_ok(ans: str, it: dict) -> bool:
    from .vlm import parse_answer, qa_correct
    if it["kind"] == "choice":
        return _choice(ans) == str(it["a"]).upper()
    return qa_correct(parse_answer(_ECHO.sub(" ", ans), it["kind"]), it["a"], it["kind"], it.get("unit", "mm"))


def rescore_ada(rows, qa_json):
    """Re-score saved ADA rows with the current parser (rows from an older parser version)."""
    with open(qa_json) as f:
        items = json.load(f)["items"]
    by_id = {f"ada{i:02d}_{it['figure']}": it for i, it in enumerate(items)}
    for r in rows:
        if r["id"] in by_id:
            r["ok"] = bool(_ada_ok(r["pred"], by_id[r["id"]]))
    return rows


def run_ada(runner, qa_json, img_dir, conds=("full", "text"), out_path=None, log=print):
    """The same model and conditions on the hand-checked real ADA figure QA (simple figures),
    so the Caltrans numbers have a 'simple regulatory figure' reference point."""
    from .vlm import parse_answer, qa_correct
    with open(qa_json) as f:
        items = json.load(f)["items"]
    done = set()
    if out_path and os.path.exists(out_path):
        with open(out_path) as f:
            done = {(r["model"], r["id"], r["cond"]) for r in map(json.loads, f)}
    rows = []
    for i, it in enumerate(items):
        iid = f"ada{i:02d}_{it['figure']}"
        for c in conds:
            if (runner.name, iid, c) in done:
                continue
            img = Image.open(os.path.join(img_dir, it["file"])).convert("RGB") if c != "text" else None
            head = "(The figure is not shown. Answer as best you can.)\n" if c == "text" else ""
            unit = it.get("unit", "mm")
            text = (f"{head}This is a figure from the 2010 ADA Standards for Accessible Design.\n{it['q']}\n"
                    + _ADA_SUFFIX[it["kind"]].format(unit=" in inches" if unit == "in" else ""))
            ans = runner(img, text)
            ok = _ada_ok(ans, it)
            r = {"model": runner.name, "id": iid, "cond": c, "level": "ADA-" + it["type"], "pred": ans,
                 "gold": str(it["a"]), "ok": bool(ok)}
            rows.append(r)
            if out_path:
                with open(out_path, "a") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            log(f"{r['model'][:14]:14s} {iid:22s} {c:5s} ok={int(ok)}  pred={ans[:40]!r}  gold={it['a']!r}")
    return rows


def summary(rows):
    """Accuracy table: rows = level, columns = condition (pandas DataFrame)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    t = df.pivot_table(index=["model", "level"], columns="cond", values="ok", aggfunc="mean").round(2)
    n = df.groupby(["model", "level"]).id.nunique().rename("n")
    t = t.join(n)
    # counterfactual pair accuracy: right on the original AND on the edited sheet (a model that
    # repeats a wrong prior can be 'right' on the edit by luck; the pair cannot)
    w = df.pivot_table(index=["model", "level", "id"], columns="cond", values="ok", aggfunc="first")
    if {"full", "cf"} <= set(w.columns):
        pair = w.dropna(subset=["cf"])
        pair = (pair["full"].astype(bool) & pair["cf"].astype(bool)).groupby(level=[0, 1]).mean().round(2)
        t = t.join(pair.rename("cf_pair"))
    return t


class BudgetExceeded(RuntimeError):
    pass


class OpenRouterRunner:
    """Frontier models through OpenRouter (paid). Needs OPENROUTER_API_KEY.

    Reasoning models spend hidden tokens before the answer, so max_new_tokens is large and
    reasoning effort is set explicitly. Every call adds OpenRouter's reported cost to
    `spent`; the runner refuses new calls once `spent` reaches `budget_usd`."""

    spent = 0.0          # shared by all runners in the session: one budget for the whole run

    def __init__(self, model: str, api_key: str, budget_usd: float = 60.0, effort: str = "medium",
                 max_new_tokens: int = 6000, log=print):
        self.model, self.key, self.budget, self.effort = model, api_key, budget_usd, effort
        self.max_new_tokens, self.log = max_new_tokens, log
        self.name = model.split("/")[-1]

    def __call__(self, image, text, max_pixels=PIXELS["full"], max_new_tokens=None) -> str:
        import base64
        import io
        import time
        if OpenRouterRunner.spent >= self.budget:
            raise BudgetExceeded(f"spent ${OpenRouterRunner.spent:.2f} >= budget ${self.budget:.2f}")
        content = [{"type": "text", "text": text}]
        if image is not None:
            im = image.copy()
            scale = (max_pixels / (im.width * im.height)) ** 0.5
            if scale < 1:
                im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            content.insert(0, {"type": "image_url", "image_url": {"url": url}})
        body = {"model": self.model, "max_tokens": max(max_new_tokens or 0, self.max_new_tokens),
                "reasoning": {"effort": self.effort}, "usage": {"include": True},
                "messages": [{"role": "system", "content": getattr(self, "system", SYSTEM)}, {"role": "user", "content": content}]}
        for attempt in range(4):
            try:
                req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                             data=json.dumps(body).encode(),
                                             headers={"Authorization": f"Bearer {self.key}",
                                                      "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    out = json.loads(r.read())
                break
            except Exception as e:  # rate limits, provider hiccups
                detail = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
                if attempt == 3 or getattr(e, "code", 0) in (400, 401, 402, 403, 404):
                    raise RuntimeError(f"{self.model}: {e} {detail}") from e
                self.log(f"  retry {attempt + 1}: {e} {detail}")
                time.sleep(10 * (attempt + 1))
        u = out.get("usage") or {}
        OpenRouterRunner.spent += float(u.get("cost") or 0)
        ch = out["choices"][0]
        # an empty answer usually means the reasoning used up max_tokens: keep why, so it is not mistaken for a guess
        self.last = {"finish": ch.get("finish_reason"), "out_tokens": u.get("completion_tokens"),
                     "reason_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}
        return (ch["message"].get("content") or "").strip()


def openrouter_models(vendors=("openai", "google", "anthropic", "qwen")):
    """Vision-capable models on OpenRouter (free endpoint, no key), newest first, with $/1M prices."""
    import pandas as pd
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=60) as r:
        data = json.loads(r.read())["data"]
    rows = []
    for m in data:
        if m["id"].split("/")[0] not in vendors or "image" not in m.get("architecture", {}).get("input_modalities", []):
            continue
        p = m.get("pricing", {})
        rows.append({"id": m["id"], "name": m.get("name"), "created": pd.to_datetime(m.get("created", 0), unit="s"),
                     "in_per_M": float(p.get("prompt") or 0) * 1e6, "out_per_M": float(p.get("completion") or 0) * 1e6})
    return pd.DataFrame(rows).sort_values("created", ascending=False).reset_index(drop=True)


def pick_flagships(df, vendors=("openai", "google", "anthropic"),
                   skip=("mini", "nano", "flash", "lite", "haiku", "image", "audio", "search", "deep", "codex", "preview-image",
                         "banana", "cyber", "pro", "batch")):
    """Newest general-purpose vision flagship per vendor (no small, batch, -pro or domain variants)."""
    out = []
    for v in vendors:
        small = df.id.map(lambda i: bool(set(re.split(r"[-/.:_]", i.lower())) & set(skip)))  # token match: "gemini" is not "mini"
        d = df[df.id.str.startswith(v + "/") & ~small]
        if len(d):
            # newest release first; among same-day variants the dearer one (= the larger tier)
            out.append(d.assign(day=d.created.dt.floor("D")).sort_values(["day", "out_per_M"], ascending=False).id.iloc[0])
    return out


def plot_summary(rows, title=""):
    """Accuracy by level (rows) x condition (columns), one panel per model."""
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.DataFrame(rows)
    order = [c for c in ("full", "hires", "crop", "ocr", "cf", "text") if c in set(df.cond)]
    models = sorted(df.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(1.3 * len(order) * len(models) + 1, 3.2), squeeze=False)
    for ax, m in zip(axes[0], models):
        t = df[df.model == m].pivot_table(index="level", columns="cond", values="ok", aggfunc="mean").reindex(columns=order)
        ax.imshow(t.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(order)), order)
        ax.set_yticks(range(len(t.index)), t.index)
        for (i, j), v in __import__("numpy").ndenumerate(t.values):
            ax.text(j, i, "" if v != v else f"{v:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(m, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
