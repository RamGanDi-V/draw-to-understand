"""Floor-plan counting density ladder (CubiCasa5K, research licence; images are not committed).

Frontier models are reported to fail door/window counting on real floor plans (AECV-Bench: 0.34-0.39).
Ground truth comes from the CubiCasa5K annotations (COCO conversion on the HF hub). Plans are drawn
from the validation split in door-count bins (3-4, 5-9, 10-14, 15-19, 20-29, 30+), 10 per bin where
available, with a fixed seed, so the ladder is reproducible.

Conditions: full (~1 MP), hires (~2.9 MP), draw (sketch the symbols as SVG first, then count).
Scoring: exact count, and |error| / gt for the error curve.
"""
from __future__ import annotations

import io
import json
import os
import random
import re
import urllib.request

from PIL import Image

from . import diag

PARQUET_URL = ("https://huggingface.co/datasets/phungpx/cubicassa5k-coco/resolve/main/data/"
               "valid-00000-of-00001.parquet")
NAMES = {1: "bathroom", 2: "bed", 3: "door", 4: "kitchen", 5: "room", 6: "stairs", 7: "wall", 8: "window"}
BINS = [(3, 4), (5, 9), (10, 14), (15, 19), (20, 29), (30, 99)]
QUESTIONS = {
    "door": "How many doors are shown in this floor plan? Count every door symbol (door leaf with its swing arc, "
            "sliding or double doors, and garage doors), interior and exterior.",
    "window": "How many windows are shown in this floor plan? Count each window drawn in the walls separately.",
}
CONDS = ("full", "hires", "draw")
PIXELS = {"full": 1024 * 1024, "hires": 2200 * 1300, "draw": 1024 * 1024}
SYSTEM = "You are reading an architectural floor plan. Answer the question about the drawing."


def build(dest: str, per_bin: int = 10, seed: int = 0) -> list[dict]:
    """Download the validation split once, write the ladder plans as PNG and return the items."""
    import pyarrow.parquet as pq
    os.makedirs(dest, exist_ok=True)
    pq_path = f"{dest}/valid.parquet"
    if not os.path.exists(pq_path):
        urllib.request.urlretrieve(PARQUET_URL, pq_path)
    rows = [r for r in pq.read_table(pq_path).to_pylist() if r["file_name"].startswith("high")]
    rng = random.Random(seed)
    items = []
    for lo, hi in BINS:
        cand = [r for r in rows if lo <= r["annotations"]["category_id"].count(3) <= hi]
        rng.shuffle(cand)
        for r in cand[:per_bin]:
            cats = r["annotations"]["category_id"]
            p = f"{dest}/cc_{r['image_id']}.png"
            if not os.path.exists(p):
                Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(p)
            items.append(dict(id=f"cc{r['image_id']}", file=r["file_name"], path=p, bin=f"{lo}-{hi}",
                              gt={NAMES[c]: cats.count(c) for c in NAMES}))
    with open(f"{dest}/items.json", "w") as f:
        json.dump(items, f, indent=1)
    return items


def _prompt(q: str, cond: str) -> str:
    if cond == "draw":
        return (q + " Before answering, sketch every counted symbol as a compact SVG (viewBox 0 0 1000 1000, one "
                "element per symbol at its position on the plan), then count the elements. Write the final answer on "
                "the last line as 'Answer: <number>'.")
    return q + " Answer with only the count as a number."


def _num(s: str):
    m = re.findall(r"-?\d+", (s or "").replace(",", ""))
    return int(m[-1]) if m else None


def run(runner, items, conds=CONDS, out_path=None, log=print, what=("door", "window")):
    runner.system = SYSTEM
    done = set()
    if out_path and os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["model"], r["id"], r["q"], r["cond"]))
    for it in items:
        img = None
        for q in what:
            for c in conds:
                if (runner.name, it["id"], q, c) in done:
                    continue
                img = img or Image.open(it["path"]).convert("RGB")
                kw = {"max_new_tokens": 2048} if c == "draw" else {}
                ans = runner(img, _prompt(QUESTIONS[q], c), max_pixels=PIXELS[c], **kw)
                pred = _num(diag.final_answer(ans) if c == "draw" else ans.strip().split("\n")[-1])
                gt = it["gt"][q]
                r = {"model": runner.name, "id": it["id"], "bin": it["bin"], "q": q, "cond": c, "gt": gt,
                     "pred": pred, "ok": pred == gt, "rel_err": None if pred is None else (pred - gt) / gt,
                     "raw": ans[-300:]}
                r.update(getattr(runner, "last", None) or {})
                if out_path:
                    with open(out_path, "a") as f:
                        f.write(json.dumps(r) + "\n")
                log(f"{runner.name[:14]:14s} {it['id']:8s} {q:6s} {c:5s} gt={gt:3d} pred={pred}")
    runner.system = diag.SYSTEM
