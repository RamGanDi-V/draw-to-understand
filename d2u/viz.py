"""Visualisations used across notebooks."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .render import Style, ink_mask, render
from .schema import SchemaError, extract_svg, parse

# colour-blind-safe pair: reference = orange, prediction = blue, both = black
REF_C = np.array([230, 120, 20]); PRED_C = np.array([30, 100, 220])
PARTS = ["format", "render", "dimcons", "value", "bind"]
PART_COLORS = dict(format="#888888", render="#1f77b4", dimcons="#2ca02c", value="#9467bd", bind="#d62728", total="#000000")


def try_render(svg_or_completion: str, size=512):
    svg = extract_svg(svg_or_completion or "")
    if svg is None:
        return None, "no <svg>"
    try:
        d = parse(svg)
    except SchemaError as e:
        return None, str(e)
    return render(d, Style()), None


def overlay(ref_img, pred_img):
    """RGB overlay: orange = only in reference, blue = only in prediction, black = both."""
    R = ink_mask(ref_img.convert("L").resize((512, 512)))
    out = np.full(R.shape + (3,), 255, np.uint8)
    out[R] = REF_C
    if pred_img is not None:
        P = ink_mask(pred_img)
        out[P & ~R] = PRED_C
        out[P & R] = 0
    return Image.fromarray(out)


def case_panel(ref_img, completion, gt_svg=None, reward=None, title=None, ax_row=None):
    """[input | GT render | prediction render | overlay] (+ reward text)."""
    pred_img, err = try_render(completion)
    gt_img = try_render(gt_svg)[0] if gt_svg else None
    ims = [("input", ref_img), ("GT SVG render", gt_img), ("prediction render", pred_img),
           ("overlay (orange=missed, blue=extra)", overlay(ref_img, pred_img))]
    own = ax_row is None
    if own:
        fig, ax_row = plt.subplots(1, 4, figsize=(16, 4.3))
    for ax, (name, im) in zip(ax_row, ims):
        ax.axis("off")
        if im is None:
            ax.text(0.5, 0.5, f"{name}\n(invalid)\n{(err or '')[:60]}", ha="center", va="center", fontsize=8, color="crimson")
        else:
            ax.imshow(im, cmap="gray" if im.mode == "L" else None)
            ax.set_title(name, fontsize=9)
    head = title or ""
    if reward is not None:
        head += ("   |   " if head else "") + f"reward {reward.total:.2f}  (" + ", ".join(
            f"{k} {v:.2f}" for k, v in reward.parts.items()) + ")"
        if reward.error:
            head += f"   error: {reward.error[:50]}"
    if head:
        ax_row[0].text(0, 1.12, head, transform=ax_row[0].transAxes, fontsize=10, weight="bold")
    if own:
        plt.tight_layout()
        return fig


def reward_heatmap(rows, case_names, part_names=("render", "dimcons", "value", "bind", "total"), title=None):
    """rows: list of dict per case with keys in part_names (mean over samples)."""
    M = np.array([[r.get(p, np.nan) for p in part_names] for r in rows])
    fig, ax = plt.subplots(figsize=(1.3 * len(part_names) + 3, 0.42 * len(case_names) + 1.2))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(part_names)), part_names)
    ax.set_yticks(range(len(case_names)), case_names)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < 0.55 else "black")
    plt.colorbar(im, ax=ax, fraction=0.03)
    if title:
        ax.set_title(title)
    plt.tight_layout()
    return fig


def training_curves(metrics_path, smooth=5):
    allm = [json.loads(l) for l in open(metrics_path)]
    m = [r for r in allm if "reward/total" in r]
    val = [r for r in allm if "val/total" in r]
    if not m:
        return None
    steps = np.array([r["step"] for r in m])

    def sm(y):
        y = np.asarray(y, float)
        if smooth <= 1 or len(y) < smooth:
            return y
        k = np.ones(smooth) / smooth
        return np.convolve(np.pad(y, (smooth - 1, 0), mode="edge"), k, mode="valid")

    fig, axes = plt.subplots(1, 4 if val else 3, figsize=(22 if val else 17, 4))
    ax = axes[0]
    for p in ["total"] + PARTS[1:]:
        key = f"reward/{p}"
        if any(key in r for r in m):   # a fully invalid group logs no part rewards: count it as 0
            ax.plot(steps, sm([r.get(key, 0.0) for r in m]), label=p, color=PART_COLORS[p], lw=2.4 if p == "total" else 1.4)
    ax.set_title("mean reward per component (smoothed)"); ax.set_xlabel("step"); ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(steps, sm([r.get("valid_rate", np.nan) for r in m]), label="valid SVG rate", color="#444")
    ax.plot(steps, sm([r.get("zero_var_frac", np.nan) for r in m]), label="groups w/o signal", color="#e377c2")
    if "trunc_rate" in m[0]:
        ax.plot(steps, sm([r.get("trunc_rate", np.nan) for r in m]), label="truncated (no EOS)", color="#d62728")
    if "group_std" in m[0]:
        ax.plot(steps, sm([r.get("group_std", np.nan) for r in m]), label="within-group reward std", color="#9467bd", ls="--")
    ax.set_ylim(0, 1.02); ax.set_title("validity / learning signal"); ax.set_xlabel("step"); ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(steps, sm([r.get("completion_len", np.nan) for r in m]), color="#17becf", label="completion tokens")
    ax.set_title("completion length"); ax.set_xlabel("step")
    if "kl" in m[0]:
        ax2 = ax.twinx(); ax2.plot(steps, sm([r.get("kl", np.nan) for r in m]), color="#bcbd22", label="KL"); ax2.set_ylabel("KL")
    if val:
        ax = axes[3]
        vs = [r["step"] for r in val]
        for k, c in [("val/render", PART_COLORS.get("render", "#1f77b4")), ("val/dimcons", PART_COLORS.get("dimcons", "#2ca02c")),
                     ("val/value", PART_COLORS.get("value", "#ff7f0e")), ("val/format", "#444")]:
            if k in val[0]:
                ax.plot(vs, [r[k] for r in val], "o-", color=c, label=k.split("/")[1])
        ax.set_title("FIXED val images, greedy  <- trust this curve"); ax.set_xlabel("step"); ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


def qa_bars(results: dict, by="type", title="Transfer: drawing QA accuracy"):
    """results: {model_name: {group: acc}}"""
    models = list(results)
    groups = sorted({g for r in results.values() for g in r})
    x = np.arange(len(groups)); w = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(groups) * len(models) / 2), 4))
    for i, mname in enumerate(models):
        vals = [results[mname].get(g, np.nan) for g in groups]
        b = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=mname)
        for rect, v in zip(b, vals):
            if not np.isnan(v):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, groups); ax.set_ylim(0, 1.08); ax.set_ylabel("accuracy"); ax.set_title(title)
    ax.axhline(0.5, color="#999", ls=":", lw=1)
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    return path
