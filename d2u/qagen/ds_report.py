"""Figures and sanity checks for a built plan dataset (see dataset.py).

    python -m d2u.qagen.ds_report --root work/plan_ds --out work/plan_ds/report
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

from PIL import Image

from . import plansvg


def load(root, split):
    recs = [json.loads(l) for l in open(os.path.join(root, split, "data.jsonl"))]
    for r in recs:
        r["image_abspath"] = os.path.join(root, split, r["image_path"])
    return recs


def perturb(svg, kind, rng):
    """Corrupted copies of a GT plan-SVG, to check that the render reward ranks them below the GT."""
    lines = svg.split("\n")
    body = [i for i, l in enumerate(lines) if l.startswith("<") and not l.startswith(("<svg", "</svg"))]
    if kind == "drop_door":
        idx = [i for i in body if 'class="door"' in lines[i]]
        if idx:
            lines.pop(rng.choice(idx))
    elif kind == "drop_10pct":
        for i in sorted(rng.sample(body, max(1, len(body) // 10)), reverse=True):
            lines.pop(i)
    elif kind == "shift_walls_4px":
        lines = [re.sub(r'(x[12]?)="(\d+)"', lambda m: f'{m.group(1)}="{int(m.group(2)) + 4}"', l) if 'class="wall"' in l else l
                 for l in lines]
    elif kind == "wrong_tag":
        idx = [i for i in body if 'data-tag="' in lines[i]]
        if idx:
            i = rng.choice(idx)
            lines[i] = re.sub(r'data-tag="D(\d+)"', lambda m: f'data-tag="D{int(m.group(1)) + 7:02d}"', lines[i])
    elif kind == "wrong_dim_value":
        idx = [i for i in body if 'class="dim"' in lines[i]]
        if idx:
            i = rng.choice(idx)
            lines[i] = re.sub(r'data-v="(\d+)"', lambda m: f'data-v="{int(m.group(1)) + 1350}"', lines[i])
    elif kind == "empty":
        lines = [lines[0], "</svg>"]
    return "\n".join(lines)


def reward_sanity(recs, n=60, seed=0):
    rng = random.Random(seed)
    kinds = ["gt", "wrong_tag", "wrong_dim_value", "drop_door", "shift_walls_4px", "drop_10pct", "empty"]
    acc = {k: [] for k in kinds}
    for r in rng.sample([r for r in recs if "pair_id" not in r], min(n, len(recs))):
        img = Image.open(r["image_abspath"])
        for k in kinds:
            svg = r["svg"] if k == "gt" else perturb(r["svg"], k, rng)
            acc[k].append(plansvg.render_reward(svg, img)[0])
    return {k: round(sum(v) / len(v), 4) for k, v in acc.items()}


def gallery(root, out_png, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = random.Random(seed)
    panels = []
    tr = load(root, "train")
    base = [r for r in tr if "pair_id" not in r]
    for dens in (0, 1, 2):
        for fam in ("plan_corridor", "plan_cluster"):
            c = [r for r in base if r["style"]["density"] == dens and r["family"] == fam]
            if c:
                r = rng.choice(c)
                panels.append((r, f"train {fam[5:]} d={dens} {r['style']['canvas']}px text={r['style']['text_px']}px "
                                  f"{r['px_per_m']:.0f}px/m"))
    for sp in ("test_ood_style", "test_ood_size", "test_ifc"):
        if os.path.exists(os.path.join(root, sp)):
            rr = load(root, sp)
            r = rng.choice([x for x in rr if "pair_id" not in x])
            panels.append((r, f"{sp} {r['family']} {r['style']['canvas']}px"))
    tw = [r for r in tr if "pair_id" in r and any(q.get("flipped") for q in r["qa"])]
    t = rng.choice(tw)
    b = next(r for r in tr if r["id"] == t["pair_id"])
    panels += [(b, "pair: original"), (t, f"pair: {t['edit']}")]
    n = len(panels)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5.3), dpi=110)
    for ax in axs.flat:
        ax.axis("off")
    for ax, (r, title) in zip(axs.flat, panels):
        ax.imshow(Image.open(r["image_abspath"]), cmap="gray")
        ax.set_title(title, fontsize=8, loc="left")
        q = r["qa"][0] if r["qa"] else None
        if r.get("pair_id"):
            q = next((x for x in r["qa"] if x.get("flipped")), q)
        if q:
            ax.text(0, -0.02, (q["q"][:95] + ("..." if len(q["q"]) > 95 else "")) + f"\n-> {q['a']}",
                    transform=ax.transAxes, fontsize=6.5, va="top", family="monospace")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="work/plan_ds")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "report")
    os.makedirs(out, exist_ok=True)
    print(gallery(a.root, os.path.join(out, "dataset_gallery.png")))
    s = reward_sanity(load(a.root, "val"))
    json.dump(s, open(os.path.join(out, "reward_sanity.json"), "w"), indent=1)
    print("render reward sanity (val, mean):", s)
