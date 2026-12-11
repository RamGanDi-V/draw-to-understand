"""Ask a model every item of an item set under several conditions; write standard result rows
(model, id, cond, level, pred, gold, ok, ...) to work/workbench/results/<set>__<model>.jsonl.

Item sets
  Studio export (work/workbench/datasets/<name>/qa.json)
      full@F   sheet re-rendered at scale factor F (1.00 = as designed, 0.50 = half px/m and text px)
      crop     oracle crop around the evidence on the 1.00 sheet (locate vs. read)
      text     no image (shortcut / prior control)
      cf       counterfactual twin: same question on the edited plan, its own rule answer
               (cf_pair = right on full@1.00 AND on cf)
  builtin:ada               hand-checked ADA figure QA (full, text)
  builtin:caltrans[_v2]     Caltrans standard-plan diagnostic (d2u.diag conditions; downloads the PDF once)

Runners
  baseline:majority    majority answer per template/level from the other plans (free; a prior-only control)
  hf:<model id>        local transformers VLM (GPU recommended; 2B models run on CPU at ~5-60 s/answer)
  openrouter:<model>   paid API; OPENROUTER_API_KEY; hard USD cap for the whole session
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
BUILTIN = ["builtin:ada", "builtin:ada_v2", "builtin:caltrans", "builtin:caltrans_v2"]
PLAN_SYS = "You are reading a technical floor-plan drawing. Follow the answer format exactly."


# ============================================================================ item sets
class StudioSet:
    system = PLAN_SYS

    def __init__(self, path):
        with open(path) as f:
            self.items = json.load(f)
        self.dir = os.path.dirname(path)
        self.name = os.path.basename(self.dir)
        for it in self.items:
            it.setdefault("a", it["answer"])

    def conditions(self):
        fs = sorted({f for it in self.items for f in it.get("images", {})}, key=float, reverse=True)
        cs = [f"full@{f}" for f in fs] + ["crop", "text"]
        return cs + (["cf"] if any("cf" in it for it in self.items) else [])

    def level(self, it):
        return it["level"]

    def _open(self, fn):
        return Image.open(os.path.join(self.dir, fn)).convert("RGB")

    def input(self, it, cond):
        """(image or None, prompt, gold) or None if the item has no such condition."""
        p, g = it["prompt"], it["answer"]
        if cond == "text":
            return None, "(No image is available.) " + p, g
        if cond == "crop":
            if "crop_box" not in it:
                return None
            im = self._open(it["images"]["1.00"])
            x0, y0, x1, y1 = it["crop_box"]
            return im.crop((max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1))), p, g
        if cond == "cf":
            if "cf" not in it:
                return None
            return self._open(it["cf"]["image"]), p, it["cf"]["answer"]
        f = cond.split("@")[1]
        return self._open(it["images"][f]), p, g

    def ok(self, it, cond, pred, gold):
        return qa.parse(pred, it["answer_type"]) == gold

    def extra(self, it, cond):
        f = cond.split("@")[1] if "@" in cond else "1.00"
        out = dict(template=it["template"], text_px=it.get("text_px", {}).get(f))
        if cond == "cf":
            out.update(cf_flipped=it["cf"]["answer"] != it["answer"], edit=it["cf"]["edit"])
        return out

    def majority_key(self, it):
        return it["template"], it["plan"]


ADA_FILES = {"builtin:ada": "data/real/ada_qa.json", "builtin:ada_v2": "data/real/ada_qa_v2.json"}


class AdaSet:
    system = "You are reading a figure from accessibility building standards. Follow the answer format exactly."

    def __init__(self, path="data/real/ada_qa.json"):
        with open(path) as f:
            raw = json.load(f)["items"]
        self.name = os.path.splitext(os.path.basename(path))[0].replace("_qa", "")    # ada / ada_v2
        # v1 ids are positional (ada00_604.2); v2 items carry a stable id
        self.items = [dict(it, id=it.get("id") or f"ada{i:02d}_{it['figure']}") for i, it in enumerate(raw)]

    def conditions(self):
        return ["full", "text"]

    def level(self, it):
        return "ADA-" + it["type"]

    def input(self, it, cond):
        from .. import diag
        unit = it.get("unit", "mm")
        head = "(The figure is not shown. Answer as best you can.)\n" if cond == "text" else ""
        text = (f"{head}This is a figure from the 2010 ADA Standards for Accessible Design.\n{it['q']}\n"
                + diag._ADA_SUFFIX[it["kind"]].format(unit=" in inches" if unit == "in" else ""))
        img = None if cond == "text" else Image.open(os.path.join("data/real/ada", it["file"])).convert("RGB")
        return img, text, str(it["a"])

    def ok(self, it, cond, pred, gold):
        from .. import diag
        return bool(diag._ada_ok(pred, it))

    def extra(self, it, cond):
        return {}

    def majority_key(self, it):
        return it["type"] + it["kind"], it["figure"]


class CaltransSet:
    def __init__(self, v2=False):
        from .. import diag
        import pymupdf as fitz
        self.name = "caltrans_v2" if v2 else "caltrans"
        self.items = diag.load_items(f"data/diag/caltrans_items{'_v2' if v2 else ''}.json")
        self.conds = list(diag.CONDITIONS_V2 if v2 else diag.CONDITIONS)
        self.conds = [c for c in self.conds if c not in ("draw", "struct")] + list(diag.CONDITIONS_SIZE)
        self.doc = fitz.open(diag.fetch_pdf(os.path.join(WORK, "_src")))
        self.system = diag.SYSTEM

    def conditions(self):
        return self.conds

    def level(self, it):
        return it.level

    def input(self, it, cond):
        from .. import diag
        return diag.build_input(self.doc, it, cond)

    def ok(self, it, cond, pred, gold):
        from .. import diag
        return bool(diag.score(pred, gold, it.kind))

    def extra(self, it, cond):
        return {"type": it.type} if it.type else {}

    def majority_key(self, it):
        return it.level + it.kind, it.plan


def item_sets():
    studio = sorted(glob.glob(os.path.join(WORK, "datasets", "*", "qa.json")), key=os.path.getmtime, reverse=True)
    return studio + [b for b in BUILTIN if b not in ADA_FILES or os.path.exists(ADA_FILES[b])]


def open_set(spec):
    if spec in ADA_FILES:
        return AdaSet(ADA_FILES[spec])
    if spec.startswith("builtin:caltrans"):
        return CaltransSet(v2=spec.endswith("_v2"))
    return StudioSet(spec)


def conditions(spec):
    return _builtin_conds(spec) if spec.startswith("builtin:") else open_set(spec).conditions()


def _builtin_conds(spec):
    from .. import diag
    if spec in ADA_FILES:
        return ["full", "text"]
    base = diag.CONDITIONS_V2 if spec.endswith("_v2") else diag.CONDITIONS
    return [c for c in base if c not in ("draw", "struct")] + list(diag.CONDITIONS_SIZE)


# ============================================================================ runners
def _iid(it):
    return it["id"] if isinstance(it, dict) else it.id


def _gold(it):
    return str(it["a"]) if isinstance(it, dict) else it.a


class Majority:
    """Most common gold answer among items of the same kind from OTHER plans/figures (leave-one-out)."""
    name = "baseline-majority"

    def __init__(self, s):
        self.s = s

    def __call__(self, it, image, prompt, system):
        k, own = self.s.majority_key(it)
        c = Counter(_gold(o) for o in self.s.items if self.s.majority_key(o)[0] == k
                    and self.s.majority_key(o)[1] != own)
        return c.most_common(1)[0][0] if c else ""


class HF:
    _cache = {}

    def __init__(self, model_id, max_pixels=1600 * 1600, max_new_tokens=64):
        if model_id not in HF._cache:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            proc = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
            HF._cache[model_id] = (model, proc)
        self.model, self.proc = HF._cache[model_id]
        self.name, self.max_pixels, self.max_new_tokens = model_id.split("/")[-1], max_pixels, max_new_tokens

    def __call__(self, it, image, prompt, system):
        import torch
        content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": prompt}]
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
        kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        if image is not None:
            kw["images_kwargs"] = {"max_pixels": self.max_pixels}
        try:
            enc = self.proc.apply_chat_template(msgs, enable_thinking=False, **kw)
        except TypeError:
            enc = self.proc.apply_chat_template(msgs, **kw)
        enc = enc.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


class OpenRouter:
    def __init__(self, model, key, budget):
        from .. import diag
        self.r = diag.OpenRouterRunner(model, key, budget_usd=float(budget), effort="low", max_new_tokens=2000)
        self.name = self.r.name

    def __call__(self, it, image, prompt, system):
        self.r.system = system
        return self.r(image, prompt, max_pixels=1600 * 1600)

    @property
    def spent(self):
        from .. import diag
        return diag.OpenRouterRunner.spent


def make_runner(spec, s, key=None, budget=5.0):
    kind, _, arg = spec.partition(":")
    if kind == "baseline":
        return Majority(s)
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


# ============================================================================ run
def out_path(set_name, runner_name):
    d = os.path.join(WORK, "results")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{set_name}__{runner_name}.jsonl")


def run(s, runner, conds, limit=0):
    """Generator over (n_done, n_total, row). Resumable: skips (id, cond) already in the output file."""
    items = s.items[:int(limit)] if limit else s.items
    path = out_path(s.name, runner.name)
    done = set()
    if os.path.exists(path):
        done = {(r["id"], r["cond"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    todo = [(it, c) for it in items for c in conds if (_iid(it), c) not in done]
    for k, (it, c) in enumerate(todo):
        inp = s.input(it, c)
        if not inp:
            continue
        img, prompt, gold = inp
        t = time.time()
        pred = runner(it, img, prompt, s.system)
        row = dict(model=runner.name, id=_iid(it), cond=c, level=s.level(it), pred=pred, gold=gold,
                   ok=bool(s.ok(it, c, pred, gold)), sec=round(time.time() - t, 2), set=s.name, **s.extra(it, c))
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        yield k + 1, len(todo), row
    yield len(todo), len(todo), None
