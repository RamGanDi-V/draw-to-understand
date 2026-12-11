"""Do existing remedies fix the tiny-annotation collapse of the size ladder?

The size ladder (d2u.diag, conditions m1..m4) puts an item's sheet into a k x k set of sheets and
sends the whole set at a fixed ~2.9 MP, so annotations shrink from ~11 px (m1) to ~2.7 px (m4) and
accuracy collapses below ~4-5 px. This module asks the same items, on exactly the same sheet set
(same seeded layout), with the standard off-the-shelf remedies:

  m{k}t   overlap tiling (user-side "AnyRes"): the sheet set is rendered sharp (each sheet at the m1
          resolution), cut into a k x k grid of tiles that overlap by TILE_OVERLAP, and every tile
          is sent at the same ~2.9 MP budget, together with the overview, in ONE request. Restores
          annotations to ~9-10 px. The grid ignores sheet borders (like any generic tiler), though
          with k tiles per side for k sheets per side it happens to be close to sheet-aligned, so
          this is a favourable case for tiling.
  m{k}z   one-step agentic zoom: the model first sees the overview (the m{k} image) and returns
          the box it needs; that box is cut from the sharp render (at most the m1 resolution, at
          most ~2.9 MP) and the model answers from overview + zoom. Two calls per item.
  m{k}h   just send it big ("any-resolution encoder"): the sharp sheet set as ONE image of up to
          HIRES_PIXELS (~24 MP, under GPT's 30,000-patch cap for detail=original). Whether this helps
          depends on the provider: Claude downsizes anything above 2,576 px long edge / 4,784 tokens,
          Gemini spends a fixed 1,120 (high) or 2,240 (ultra_high) tokens per image whatever its size.
  m{k}o   oracle zoom: as m{k}z but the zoom is the item's evidence box (or the target sheet when an
          item has none), i.e. a perfect locator. Upper bound for any zoom tool.
  m{k}u   upscaled oracle zoom: the same oracle box, but cut from the LOW-resolution m{k} image and
          upscaled (Lanczos) to the size of the sharp crop. If m{k}o works and m{k}u does not, the
          detail is gone from the pixels the model was given, so zooming into / super-resolving the
          downsampled image cannot recover it; only going back to the source resolution can.

Rows have the same format as diag.run, plus 'box' (zoom box asked for) and 'n_img'.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.request

from PIL import Image

from d2u import diag

TILE_OVERLAP = 0.15
REMEDIES = ("m3z", "m4z", "m3o", "m4o", "m3u", "m4u", "m3h", "m4h", "m3t", "m4t")
HIRES_PIXELS = 24_000_000


def _k(cond: str) -> int:
    return int(cond[1])


# ---------------------------------------------------------------- images
_HIRES = {}


def mosaic_hires(doc, item, k: int):
    """The m{k} sheet set rendered with every sheet at the m1 resolution (k times sharper than m{k}).
    Returns (image, row, col, (cw, ch)) where cw, ch are the sharp size of one sheet cell."""
    key = (item.id, k)
    if key in _HIRES:
        return _HIRES[key]
    pages, pos, cw, ch = diag._mosaic_layout(doc, item, k)
    cw, ch, gap = cw * k, ch * k, 4 * k
    img = Image.new("RGB", (k * cw + (k - 1) * gap, k * ch + (k - 1) * gap), (150, 150, 150))
    for j, pno in enumerate(pages):
        mark = item.mark if pno == item.page - 1 and item.mark else None
        tile = diag.render(doc[pno], int(cw * ch * 1.05), mark=mark).resize((cw, ch), Image.LANCZOS)
        img.paste(tile, ((j % k) * (cw + gap), (j // k) * (ch + gap)))
    res = (img, pos // k + 1, pos % k + 1, (cw, ch))
    if len(_HIRES) > 8:     # a few sheet sets in memory at a time (a 4x4 set is ~45 MP)
        _HIRES.clear()
    _HIRES[key] = res
    return res


def _fit(im: Image.Image, max_pixels: int) -> Image.Image:
    s = (max_pixels / (im.width * im.height)) ** 0.5
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS) if s < 1 else im


def tiles(img: Image.Image, n: int, overlap: float = TILE_OVERLAP):
    """n x n overlapping tiles, reading order. Returns [(tile, (x0, y0, x1, y1) normalised)]."""
    W, H = img.size
    tw, th = min(W, int(W / n * (1 + overlap))), min(H, int(H / n * (1 + overlap)))
    out = []
    for r in range(n):
        for c in range(n):
            x0 = 0 if n == 1 else round(c * (W - tw) / (n - 1))
            y0 = 0 if n == 1 else round(r * (H - th) / (n - 1))
            out.append((img.crop((x0, y0, x0 + tw, y0 + th)),
                        (x0 / W, y0 / H, (x0 + tw) / W, (y0 + th) / H)))
    return out


def _sheet_box(item, k, row, col, cell, size):
    """Normalised box (on the sheet set) of the item's evidence box, or of its whole sheet."""
    cw, ch = cell
    gap = 4 * k
    W, H = size
    x0, y0 = (col - 1) * (cw + gap), (row - 1) * (ch + gap)
    b = item.box or [0, 0, 1, 1]
    pad = 0.02
    b = [max(0, b[0] - pad), max(0, b[1] - pad), min(1, b[2] + pad), min(1, b[3] + pad)]
    return ((x0 + b[0] * cw) / W, (y0 + b[1] * ch) / H, (x0 + b[2] * cw) / W, (y0 + b[3] * ch) / H)


def crop_norm(img: Image.Image, box, max_pixels: int) -> Image.Image:
    W, H = img.size
    x0, y0, x1, y1 = box
    return _fit(img.crop((int(x0 * W), int(y0 * H), max(int(x0 * W) + 8, int(x1 * W)),
                          max(int(y0 * H) + 8, int(y1 * H)))), max_pixels)


def _head(k, r, c):
    return (f"(The first image shows a {k} x {k} set of standard plan sheets. The question is about the sheet "
            f"in row {r}, column {c}, counting from the top-left.)\n")


def _fmt_box(b):
    return "[" + ", ".join(f"{round(v * 1000)}" for v in b) + "]"


ZOOM_ASK = ("You may zoom in once before answering. Reply with ONLY the region of the image that you need to "
            "see in full detail to answer the question below, as a box [x0, y0, x1, y1] in 0-1000 "
            "coordinates of the image (x to the right, y down). Do not answer the question yet.\n")


ZOOM_TAIL = 'Output only the box as JSON, e.g. {"bbox_2d": [x0, y0, x1, y1]}.'


def parse_box(s: str):
    s = s or ""
    br = re.findall(r"\[([^\[\]]*)\]", s)            # prefer the last [...] group
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", br[-1] if br else s)]
    if len(nums) < 4:
        return None
    x0, y0, x1, y1 = nums[:4] if br else nums[-4:]
    if max(x0, y0, x1, y1) <= 1.0:        # answered in 0-1 instead of 0-1000
        x0, y0, x1, y1 = (v * 1000 for v in (x0, y0, x1, y1))
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    b = [max(0.0, x0 / 1000), max(0.0, y0 / 1000), min(1.0, x1 / 1000), min(1.0, y1 / 1000)]
    return b if b[2] - b[0] > 0.002 and b[3] - b[1] > 0.002 else None


# ---------------------------------------------------------------- one item, one remedy
def ask(runner, doc, item, cond: str, log=print) -> dict:
    k = _k(cond)
    over, r, c = diag.mosaic(doc, item, k)
    hi, r2, c2, cell = mosaic_hires(doc, item, k)
    assert (r, c) == (r2, c2)
    q = diag.prompt(item, "full")
    budget = diag.MOSAIC_PIXELS
    box = None
    if cond.endswith("h"):
        imgs = [_fit(hi, HIRES_PIXELS)]
        text = _head(k, r, c).replace("The first image shows", "The image shows") + q
        ans = runner(imgs, text, max_pixels=HIRES_PIXELS)
        return {"model": runner.name, "id": item.id, "cond": cond, "level": item.level, "type": item.type,
                "pred": ans, "gold": item.a, "ok": diag.score(ans, item.a, item.kind), "box": None, "n_img": 1}
    if cond.endswith("t"):
        tl = tiles(hi, k)
        imgs = [over] + [_fit(t, budget) for t, _ in tl]
        desc = "; ".join(f"image {i + 2} = {_fmt_box(b)}" for i, (_, b) in enumerate(tl))
        text = (_head(k, r, c) + f"Images 2-{len(imgs)} are sharp, overlapping tiles of the same set, in reading "
                f"order; each tile's region of the first image as [x0, y0, x1, y1] in 0-1000: {desc}.\n" + q)
    else:
        if cond.endswith("z"):
            # the answer-format suffix is left out here: with it, small models answer instead of boxing
            ask_q = f"Sheet: Caltrans {item.plan}.\nQuestion: {item.q}\n"
            raw = runner([over], ZOOM_ASK + _head(k, r, c) + ask_q + ZOOM_TAIL, max_pixels=budget, max_new_tokens=64)
            box = parse_box(diag.final_answer(raw) if "answer" in raw.lower() else raw)
            if box is None:
                log(f"  zoom box unreadable for {item.id}: {raw[:60]!r}; using the whole image")
                box = [0, 0, 1, 1]
        else:
            box = list(_sheet_box(item, k, r, c, cell, hi.size))
        zoom = crop_norm(hi, box, budget)
        if cond.endswith("u"):
            zoom = crop_norm(over, box, budget).resize(zoom.size, Image.LANCZOS)
        imgs = [over, zoom]
        text = (_head(k, r, c) + f"The second image is a sharp zoom into region {_fmt_box(box)} "
                f"(0-1000 coordinates) of the first image.\n" + q)
    ans = runner(imgs, text, max_pixels=budget)
    return {"model": runner.name, "id": item.id, "cond": cond, "level": item.level, "type": item.type,
            "pred": ans, "gold": item.a, "ok": diag.score(ans, item.a, item.kind),
            "box": box, "n_img": len(imgs)}


def run(runner, doc, items, conds=REMEDIES, out_path=None, log=print):
    """Resumable, like diag.run."""
    done = set()
    if out_path and os.path.exists(out_path):
        with open(out_path) as f:
            done = {(j["model"], j["id"], j["cond"]) for j in map(json.loads, f)}
    rows = []
    for c in conds:                 # condition-major: a budget stop leaves whole conditions done
        for it in items:
            if (runner.name, it.id, c) in done:
                continue
            row = ask(runner, doc, it, c, log=log)
            rows.append(row)
            if out_path:
                with open(out_path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            log(f"{row['model'][:14]:14s} {it.id:22s} {c:4s} ok={int(row['ok'])} pred={row['pred'][:40]!r} gold={row['gold']!r}")
    return rows


# ---------------------------------------------------------------- multi-image runners
class OpenRouterMulti(diag.OpenRouterRunner):
    """diag.OpenRouterRunner with a list of images per request; the budget is per model (SPENT)."""

    SPENT = {}

    def __call__(self, images, text, max_pixels=diag.MOSAIC_PIXELS, max_new_tokens=None) -> str:
        if self.SPENT.get(self.model, 0.0) >= self.budget:
            raise diag.BudgetExceeded(f"{self.model} spent ${self.SPENT[self.model]:.2f} >= budget ${self.budget:.2f}")
        images = [] if images is None else (images if isinstance(images, list) else [images])
        content = []
        for im in images:
            buf = io.BytesIO()
            _fit(im, max_pixels).save(buf, format="PNG")
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}})
        content.append({"type": "text", "text": text})
        body = {"model": self.model, "max_tokens": max(max_new_tokens or 0, self.max_new_tokens),
                "reasoning": {"effort": self.effort}, "usage": {"include": True},
                "messages": [{"role": "system", "content": diag.SYSTEM}, {"role": "user", "content": content}]}
        for attempt in range(4):
            try:
                req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                             data=json.dumps(body).encode(),
                                             headers={"Authorization": f"Bearer {self.key}",
                                                      "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=900) as r:
                    out = json.loads(r.read())
                break
            except Exception as e:
                detail = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
                if attempt == 3 or getattr(e, "code", 0) in (400, 401, 402, 403, 404):
                    raise RuntimeError(f"{self.model}: {e} {detail}") from e
                self.log(f"  retry {attempt + 1}: {e} {detail}")
                time.sleep(10 * (attempt + 1))
        cost = float((out.get("usage") or {}).get("cost") or 0)
        diag.OpenRouterRunner.spent += cost
        OpenRouterMulti.SPENT[self.model] = OpenRouterMulti.SPENT.get(self.model, 0.0) + cost
        return (out["choices"][0]["message"].get("content") or "").strip()


class HFMulti(diag.HFRunner):
    """diag.HFRunner with a list of images per request (Qwen3-VL / Qwen3.5 chat templates)."""

    def __call__(self, images, text, max_pixels=diag.MOSAIC_PIXELS, max_new_tokens=64) -> str:
        import torch
        images = [] if images is None else (images if isinstance(images, list) else [images])
        content = [{"type": "image", "image": _fit(im, max_pixels)} for im in images] + [{"type": "text", "text": text}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": diag.SYSTEM}]}, {"role": "user", "content": content}]
        kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        extra = {"images_kwargs": {"max_pixels": max_pixels}} if images else {}
        try:
            enc = self.proc.apply_chat_template(msgs, enable_thinking=False, **kw, **extra)
        except TypeError:
            enc = self.proc.apply_chat_template(msgs, **kw, **extra)
        enc = enc.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def summary(rows, base_rows=()):
    """Accuracy per model x condition (base_rows: the m1..m4 rows of the size ladder, for the same items)."""
    import collections
    acc = collections.defaultdict(list)
    ids = {r["id"] for r in rows}
    for r in list(base_rows) + list(rows):
        if r["id"] in ids:
            acc[(r["model"], r["cond"])].append(bool(r["ok"]))
    return {f"{m} {c}": (round(sum(v) / len(v), 3), len(v)) for (m, c), v in sorted(acc.items())}
