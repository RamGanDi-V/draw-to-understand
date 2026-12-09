"""Real regulatory figures.

ADA 2010 Standards (DOJ edition PDF): figures are embedded RASTER images. U.S. federal
work, public domain -> crops may be redistributed. No ground-truth SVG exists, so on
these only the label-free rewards (format, render, dimcons) and hand-written QA apply.

Singapore BCA Code on Accessibility 2025: figures are VECTOR drawings. Geometry and the
text spans (dimension numbers) can be pulled out of the PDF, which gives a
semi-automatic ground truth: shapes + the set of written values (r_value). What a
dimension is bound to, and element classes, are NOT in the PDF and need manual labels.
The BCA document is copyrighted by BCA Singapore: do not commit its images to a public
repo; extract them at runtime from your own copy of the PDF.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

CAP_RE = re.compile(r"^Figure\s+([0-9]+(?:\.[0-9]+)*)\s*(.*)$")


def _captions(page):
    """[(figure_number, caption_text, y_top)] for 'Figure N ...' text lines on a page."""
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            lines.append(("".join(s["text"] for s in l["spans"]).strip(), l["bbox"][1]))
    out = []
    for i, (t, y) in enumerate(lines):
        m = CAP_RE.match(t)
        if m:
            cap = m.group(2).strip() or (lines[i + 1][0] if i + 1 < len(lines) else "")
            out.append((m.group(1), cap, y))
    return out


def extract_ada(pdf_path, out_dir, first_page=100, min_px=200):
    """Extract every embedded figure image (panel) with its figure number.
    Returns a list of records; writes PNGs and index.json."""
    import pymupdf
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    recs, seen = [], {}
    for pn in range(first_page, doc.page_count):
        page = doc[pn]
        caps = _captions(page)
        if not caps:
            continue
        infos = sorted(page.get_image_info(xrefs=True), key=lambda i: (round(i["bbox"][1] / 20), i["bbox"][0]))
        for info in infos:
            if info["width"] < min_px or not info.get("xref"):
                continue
            x0, y0, x1, y1 = info["bbox"]
            below = [c for c in caps if c[2] >= y1 - 5]
            fig, cap, _ = min(below, key=lambda c: c[2] - y1) if below else caps[-1]
            k = seen.get(fig, 0); seen[fig] = k + 1
            pix = pymupdf.Pixmap(doc, info["xref"])
            if pix.n - pix.alpha > 1:
                pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
            name = f"ada_{fig.replace('.', '_')}_{k}.png"
            pix.save(out / name)
            recs.append(dict(source="ADA2010-DOJ", figure=fig, panel=k, caption=cap, page=pn + 1,
                             file=name, width=pix.width, height=pix.height))
    (out / "index.json").write_text(json.dumps(recs, indent=1))
    return recs


# ---------------------------------------------------------------------------
# letterboxing: real figures are not square; pad (never stretch) to a square canvas
# ---------------------------------------------------------------------------
def letterbox(img, size=512, fill=255):
    """Pad to square with white, then resize. Returns (image, (scale, dx, dy)) so that
    a source point (x, y) maps to (x * scale + dx, y * scale + dy)."""
    from PIL import Image
    img = img.convert("L")
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = Image.new("L", (size, size), fill)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.LANCZOS), (dx, dy))
    return canvas, (s, dx, dy)


# ---------------------------------------------------------------------------
# BCA (vector): figure regions + semi-automatic ground truth
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"^(?:[<>]?\s*)?(\d{2,5})(?:\s*[-–]\s*(\d{2,5}))?\s*(min|max|mm)?\.?$", re.I)


def _bca_regions(page):
    """[(figure_number, title, clip_rect)] using the framed boxes around BCA figures."""
    import pymupdf
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            t = "".join(s["text"] for s in l["spans"]).strip()
            if t:
                lines.append((t, pymupdf.Rect(l["bbox"]), l["spans"][0]["size"]))
    # BCA draws each figure box as four thin filled rectangles; use the wide
    # horizontal edges: the box top is the nearest wide edge above the caption.
    edges = []
    for d in page.get_drawings():
        for it in d["items"]:
            r = pymupdf.Rect(it[1]) if it[0] == "re" else None
            if r is not None and r.width > 300 and r.height < 3:
                edges.append(r)
    out = []
    for i, (t, r, size) in enumerate(lines):
        m = re.match(r"^Figure\s+(\d+)$", t)
        if not m or size < 11.5:
            continue
        title = lines[i + 1][0] if i + 1 < len(lines) else ""
        above = [e for e in edges if e.y1 < r.y0 - 5]
        if not above:
            continue
        top = max(above, key=lambda e: e.y1)
        out.append((m.group(1), title, pymupdf.Rect(top.x0 + 1, top.y1 + 1, top.x1 - 1, r.y0 - 2)))
    return out


def extract_bca(pdf_path, out_dir, dpi=200, size=512):
    """Render every framed BCA figure (without its caption) and write a semi-automatic
    GT: vector shapes and text spans mapped into the 512x512 letterboxed frame,
    plus the list of dimension values found in the text. Returns records."""
    import pymupdf
    from PIL import Image
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    recs = []
    for pn in range(doc.page_count):
        page = doc[pn]
        for fig, title, clip in _bca_regions(page):
            pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csGRAY)
            raw = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            img, (s, dx, dy) = letterbox(raw, size)
            k = dpi / 72.0
            T = lambda x, y: (round((x - clip.x0) * k * s + dx, 1), round((y - clip.y0) * k * s + dy, 1))
            shapes = []
            for d in page.get_drawings():
                if not clip.intersects(d["rect"]):
                    continue
                for it in d["items"]:
                    if it[0] == "l":
                        shapes.append(dict(kind="line", pts=[T(*it[1]), T(*it[2])]))
                    elif it[0] == "re":
                        r = pymupdf.Rect(it[1])
                        shapes.append(dict(kind="rect", pts=[T(r.x0, r.y0), T(r.x1, r.y1)]))
                    elif it[0] == "c":
                        shapes.append(dict(kind="curve", pts=[T(*p) for p in it[1:5]]))
                    elif it[0] == "qu":
                        q = it[1]
                        shapes.append(dict(kind="quad", pts=[T(q.ul.x, q.ul.y), T(q.ur.x, q.ur.y), T(q.lr.x, q.lr.y), T(q.ll.x, q.ll.y)]))
            texts, values = [], []
            for b in page.get_text("dict", clip=clip)["blocks"]:
                for l in b.get("lines", []):
                    t = "".join(sp["text"] for sp in l["spans"]).strip()
                    if not t:
                        continue
                    x0, y0, x1, y1 = l["bbox"]
                    texts.append(dict(text=t, center=T((x0 + x1) / 2, (y0 + y1) / 2), vertical=abs(l["dir"][1]) > 0.5))
                    m = NUM_RE.match(t)
                    if m:
                        values.append(dict(value=float(m.group(1)), upper=float(m.group(2)) if m.group(2) else None,
                                           qual=(m.group(3) or "").lower() or None, text=t))
            name = f"bca_fig{fig}.png"
            img.save(out / name)
            recs.append(dict(source="BCA-CoA-2025", figure=fig, caption=title, page=pn + 1, file=name,
                             n_shapes=len(shapes), n_texts=len(texts), dim_values=values,
                             gt=dict(shapes=shapes, texts=texts)))
    (out / "index.json").write_text(json.dumps(recs))
    return recs


# ---------------------------------------------------------------------------
# evaluation records for real figures
# ---------------------------------------------------------------------------
def build_real_split(img_dir, qa_json, out_dir, source, index_json=None, size=512):
    """Letterbox every figure that has QA into out_dir/images and write data.jsonl in the
    same record format as the synthetic splits (svg=None: no full GT SVG).
    For BCA, index_json (from extract_bca) adds `dim_values`, the auto-extracted
    written numbers, usable as GT for the `value` reward."""
    from PIL import Image
    img_dir, out = Path(img_dir), Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(qa_json).read_text())["items"]
    meta = {r["file"]: r for r in json.loads(Path(index_json).read_text())} if index_json else {}
    by_file = {}
    for q in items:
        by_file.setdefault(q["file"], []).append(q)
    recs = []
    for f, qs in by_file.items():
        src = img_dir / f
        if not src.exists():
            print("missing", src)
            continue
        img, _ = letterbox(Image.open(src), size)
        img.save(out / "images" / f)
        m = meta.get(f, {})
        recs.append(dict(id=f"{source}-{qs[0]['figure']}", family=f"{source}:{qs[0]['figure']}", source=source,
                         image_path=f"images/{f}", svg=None, mm_per_unit=None, qa=qs,
                         dim_values=m.get("dim_values"), caption=m.get("caption")))
    with open(out / "data.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    return recs


def value_reward_from_list(pred, values, rel=0.01, abs_mm=5):
    """`value` reward against a plain list of GT numbers (BCA auto-extraction)."""
    from .rewards import _match_values
    gv = [v["value"] for v in values]
    pv = [k.value for k in pred.dims]
    pairs = _match_values(pv, gv, rel, abs_mm)
    if not gv:
        return None
    p = len(pairs) / max(len(pv), 1); r = len(pairs) / len(gv)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def build_real_pool(img_dir, exclude_qa_jsons, out_dir, source="ada", size=512):
    """Unlabelled real figures for label-free RL (render reward needs only the image).
    Every panel of a figure that appears in any QA file is excluded, so the real-figure
    test set never leaks into training."""
    from PIL import Image
    img_dir, out = Path(img_dir), Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    held = set()
    for jf in exclude_qa_jsons:
        for q in json.loads(Path(jf).read_text())["items"]:
            held.add(q["figure"].split("(")[0])
    index = json.loads((img_dir / "index.json").read_text())
    recs = []
    for r in index:
        if r["figure"] in held:
            continue
        img, _ = letterbox(Image.open(img_dir / r["file"]), size)
        img.save(out / "images" / r["file"])
        recs.append(dict(id=f"{source}-pool-{r['file'][:-4]}", family=f"{source}-pool", source=source,
                         image_path=f"images/{r['file']}", svg=None, mm_per_unit=None, qa=[], caption=r.get("caption")))
    with open(out / "data.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    return recs
