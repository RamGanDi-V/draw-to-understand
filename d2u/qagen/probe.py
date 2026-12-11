"""Small VLM probe over generated QA: full sheet vs. text-only vs. oracle crop.

  full   the rendered sheet (what the benchmark asks)
  text   no image (text-only control; items right in all k samples are shortcut-prone)
  crop   oracle crop around the evidence elements (separates "locate" from "read")

Works on CPU for 2B models (slow, ~5-15 s/answer) and on a Colab GPU.
"""
from __future__ import annotations

import json
import os
import time

from PIL import Image

from . import qa

SYS = "You are reading a technical floor-plan drawing. Follow the answer format exactly."


def load_vlm(model_id="Qwen/Qwen3-VL-2B-Instruct", device=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(dev).eval()
    return model, proc


def ask(model, proc, prompt, image=None, max_pixels=1600 * 1600, max_new_tokens=48, sample=False):
    import torch
    content = ([{"type": "image", "image": image}] if image is not None else []) + \
              [{"type": "text", "text": prompt if image is not None else "(No image is available.) " + prompt}]
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]}, {"role": "user", "content": content}]
    kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    if image is not None:
        kw["images_kwargs"] = {"max_pixels": max_pixels}
    try:
        inp = proc.apply_chat_template(msgs, enable_thinking=False, **kw)
    except TypeError:
        inp = proc.apply_chat_template(msgs, **kw)
    inp = inp.to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=sample,
                             **({"temperature": 0.8, "top_p": 0.95} if sample else {}))
    return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def run(items, image_dir, model, proc, conds=("full", "text", "crop"), out_jsonl=None, crops=None, **kw):
    """crops: {item_id: PIL image} for the 'crop' condition (see demo.crop_evidence)."""
    done = set()
    rows = []
    if out_jsonl and os.path.exists(out_jsonl):
        for line in open(out_jsonl):
            r = json.loads(line); rows.append(r); done.add((r["id"], r["cond"]))
    for it in items:
        for c in conds:
            if (it["id"], c) in done or (c == "crop" and not (crops and it["id"] in crops)):
                continue
            img = None
            if c == "full":
                img = Image.open(os.path.join(image_dir, it["images"][0])).convert("RGB")
            elif c == "crop":
                img = crops[it["id"]].convert("RGB")
            t = time.time()
            pred = ask(model, proc, it["prompt"], img, **kw)
            r = dict(id=it["id"], template=it["template"], level=it["level"], cond=c, pred=pred,
                     answer=it["answer"], correct=qa.score(it, pred), sec=round(time.time() - t, 1))
            rows.append(r)
            if out_jsonl:
                with open(out_jsonl, "a") as f:
                    f.write(json.dumps(r) + "\n")
    return rows


def table(rows):
    """Accuracy per level x condition."""
    from collections import defaultdict
    acc = defaultdict(list)
    for r in rows:
        acc[(r["level"], r["cond"])].append(r["correct"])
        acc[("all", r["cond"])].append(r["correct"])
    levels = sorted({k[0] for k in acc})
    conds = sorted({k[1] for k in acc})
    lines = ["level  " + "  ".join(f"{c:>10}" for c in conds)]
    for lv in levels:
        cells = []
        for c in conds:
            v = acc.get((lv, c))
            cells.append(f"{sum(v) / len(v):>6.2f} ({len(v):>2})" if v else " " * 10)
        lines.append(f"{lv:<6} " + "  ".join(cells))
    return "\n".join(lines)
