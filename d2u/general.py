"""Forgetting check: does training on drawings hurt general visual QA?

A small, fixed, category-balanced subset of MME (yes/no perception + cognition questions,
lmms-lab/MME on the Hugging Face Hub) is downloaded once, saved next to the data, and
evaluated greedily for every checkpoint. Matters most for full fine-tuning, which can
drift further from the base model than LoRA."""
from __future__ import annotations

import json
import os
import random

from . import vlm


def build_mme_subset(out_dir, per_category=10, seed=0, cache_dir=None):
    """Download MME once and keep `per_category` questions per category (~140 in total)."""
    idx = os.path.join(out_dir, "index.json")
    if os.path.exists(idx):
        return json.load(open(idx))
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/MME", split="test", cache_dir=cache_dir)
    by_cat = {}
    for i, c in enumerate(ds["category"]):
        by_cat.setdefault(c, []).append(i)
    rng = random.Random(seed)
    os.makedirs(os.path.join(out_dir, "img"), exist_ok=True)
    items = []
    for c in sorted(by_cat):
        for i in sorted(rng.sample(by_cat[c], min(per_category, len(by_cat[c])))):
            r = ds[i]
            p = os.path.join(out_dir, "img", f"{len(items):04d}.png")
            r["image"].convert("RGB").save(p)
            items.append(dict(id=str(r.get("question_id", i)), category=c, q=r["question"],
                              a=str(r["answer"]).strip().lower(), image=p))
    json.dump(items, open(idx, "w"), indent=1)
    print(f"[mme] saved {len(items)} items in {len(by_cat)} categories -> {out_dir}")
    return items


def eval_mme(model, proc, items, batch_size=16):
    """Greedy yes/no accuracy. Returns dict(acc, per_category, n)."""
    if vlm._ENGINE is not None:
        batch_size = max(batch_size, 128)
    hits = []
    for i in range(0, len(items), batch_size):
        b = items[i:i + batch_size]
        texts, _, _ = vlm.generate(model, proc, [r["image"] for r in b], [r["q"] for r in b], max_new_tokens=8)
        for r, t in zip(b, texts):
            t = t.strip().lower()
            pred = "yes" if t.startswith("yes") else "no" if t.startswith("no") else None
            hits.append((r["category"], pred == r["a"]))
    per = {}
    for c, h in hits:
        per.setdefault(c, []).append(h)
    return dict(acc=sum(h for _, h in hits) / max(1, len(hits)), n=len(hits),
                per_category={c: sum(v) / len(v) for c, v in sorted(per.items())})
