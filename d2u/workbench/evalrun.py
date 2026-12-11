"""Ask a model every item of a Studio item set under several conditions, write standard result rows.

Conditions
  full@F  the sheet re-rendered at scale factor F (1.00 = as designed; 0.50 = half px/m and half text px)
  crop    oracle crop around the evidence on the 1.00 sheet (locate vs. read)
  text    no image (shortcut / prior control)

Runners
  baseline:majority    leave-one-plan-out majority answer per template (free, no model; = a text-only prior)
  hf:<model id>        local transformers VLM (GPU recommended; 2B models run on CPU at ~5-15 s/answer)
  openrouter:<model>   paid API; OPENROUTER_API_KEY; hard budget cap in USD per session
"""
from __future__ import annotations

import glob
import json
import os
import time
from collections import Counter

from PIL import Image

from ..qagen import qa

WORK = os.environ.get("D2U_WORK", "work/workbench")
HF_DEFAULTS = ["hf:Qwen/Qwen3-VL-2B-Instruct", "hf:Qwen/Qwen3.5-2B", "hf:Qwen/Qwen3-VL-8B-Instruct"]
OR_DEFAULTS = ["openrouter:openai/gpt-6.2-astra", "openrouter:google/gemini-4-neon",
               "openrouter:anthropic/claude-fable-5.2"]
SYS = "You are reading a technical floor-plan drawing. Follow the answer format exactly."


def item_sets():
    return sorted(glob.glob(os.path.join(WORK, "datasets", "*", "qa.json")), key=os.path.getmtime, reverse=True)


def load_set(path):
    with open(path) as f:
        items = json.load(f)
    return items, os.path.dirname(path)


def conditions(items):
    fs = sorted({f for it in items for f in it.get("images", {})}, key=float, reverse=True)
    return [f"full@{f}" for f in fs] + ["crop", "text"]


# ----------------------------------------------------------------------------- runners
class Majority:
    """Leave-one-plan-out majority answer per template: what priors alone get."""
    name = "baseline-majority"

    def __init__(self, items):
        self.items = items

    def answer(self, it, image):
        c = Counter(o["answer"] for o in self.items if o["template"] == it["template"] and o["plan"] != it["plan"])
        return c.most_common(1)[0][0] if c else ""


class HF:
    _cache = {}

    def __init__(self, model_id, max_pixels=1600 * 1600):
        from ..qagen import probe
        if model_id not in HF._cache:
            HF._cache[model_id] = probe.load_vlm(model_id)
        self.model, self.proc = HF._cache[model_id]
        self.name, self.max_pixels = model_id.split("/")[-1], max_pixels

    def answer(self, it, image):
        from ..qagen import probe
        return probe.ask(self.model, self.proc, it["prompt"], image, max_pixels=self.max_pixels)


class OpenRouter:
    def __init__(self, model, key, budget):
        from .. import diag
        self.r = diag.OpenRouterRunner(model, key, budget_usd=float(budget), effort="low", max_new_tokens=2000)
        self.r.system = SYS
        self.name = self.r.name

    def answer(self, it, image):
        p = it["prompt"] if image is not None else "(No image is available.) " + it["prompt"]
        return self.r(image, p, max_pixels=1600 * 1600)

    @property
    def spent(self):
        from .. import diag
        return diag.OpenRouterRunner.spent


def make_runner(spec, items, key=None, budget=5.0):
    kind, _, arg = spec.partition(":")
    if kind == "baseline":
        return Majority(items)
    if kind == "hf":
        try:
            import torch, transformers  # noqa: F401
        except ImportError:
            raise ValueError("hf: models need torch + transformers: pip install torch transformers accelerate "
                             "(on Windows: .venv\\Scripts\\python -m pip install ...). A GPU is strongly recommended.")
        return HF(arg)
    if kind == "openrouter":
        key = key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OpenRouter needs an API key (field or OPENROUTER_API_KEY).")
        return OpenRouter(arg, key, budget)
    raise ValueError(spec)


# ----------------------------------------------------------------------------- run
def image_for(it, cond, set_dir):
    if cond == "text":
        return None
    if cond == "crop":
        if "crop_box" not in it:
            return None
        im = Image.open(os.path.join(set_dir, it["images"]["1.00"])).convert("RGB")
        x0, y0, x1, y1 = it["crop_box"]
        return im.crop((max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)))
    f = cond.split("@")[1]
    return Image.open(os.path.join(set_dir, it["images"][f])).convert("RGB")


def out_path(set_dir, runner_name):
    d = os.path.join(WORK, "results")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{os.path.basename(set_dir)}__{runner_name}.jsonl")


def run(set_path, runner, conds, limit=0, log=None):
    """Generator: yields (n_done, n_total, last_row). Resumable: skips rows already in the output file."""
    items, set_dir = load_set(set_path)
    if limit:
        items = items[:int(limit)]
    path = out_path(set_dir, runner.name)
    done = set()
    if os.path.exists(path):
        done = {(r["id"], r["cond"]) for r in map(json.loads, open(path))}
    todo = [(it, c) for it in items for c in conds if (it["id"], c) not in done]
    for k, (it, c) in enumerate(todo):
        img = image_for(it, c, set_dir)
        if img is None and c != "text":
            continue
        t = time.time()
        pred = runner.answer(it, img)
        f = c.split("@")[1] if "@" in c else "1.00"
        row = dict(model=runner.name, id=it["id"], cond=c, level=it["level"], template=it["template"],
                   pred=pred, gold=it["answer"], ok=bool(qa.score(it, pred)),
                   text_px=it.get("text_px", {}).get(f), sec=round(time.time() - t, 2),
                   set=os.path.basename(set_dir))
        with open(path, "a") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        yield k + 1, len(todo), row
    yield len(todo), len(todo), None
