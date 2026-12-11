"""Training run viewer: any folder written by d2u.logger.RunLogger (config.json, metrics.jsonl,
samples/step_XXXX/*.png, REPORT.md)."""
from __future__ import annotations

import glob
import json
import os

RUN_ROOTS = ["runs", "runs_lora_lm_vis", "runs_full", "/content/drive/MyDrive/draw-to-understand"]


def find_runs(roots=None):
    out = []
    for r in roots or RUN_ROOTS:
        out += [os.path.dirname(p) for p in glob.glob(os.path.join(r, "**", "metrics.jsonl"), recursive=True)]
    return sorted(set(out))


def metrics(run):
    p = os.path.join(run, "metrics.jsonl")
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def metric_keys(run):
    keys = []
    for r in metrics(run):
        for k, v in r.items():
            if isinstance(v, (int, float)) and k not in ("step", "elapsed_min") and k not in keys:
                keys.append(k)
    return keys


def plot(runs, keys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = keys or []
    n = max(1, len(keys))
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3), squeeze=False)
    for ax, k in zip(axes[0], keys or [None]):
        for run in runs:
            rows = [r for r in metrics(run) if k in r]
            if rows:
                ax.plot([r["step"] for r in rows], [r[k] for r in rows], label=os.path.basename(run), lw=1.2)
        ax.set_title(k or "pick a metric", fontsize=9)
        ax.set_xlabel("step", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def text_file(run, name):
    p = os.path.join(run, name)
    return open(p, encoding="utf-8").read() if os.path.exists(p) else f"_(no {name})_"


def sample_steps(run):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(run, "samples", "step_*")))


def sample_images(run, step):
    d = os.path.join(run, "samples", step)
    return [(p, os.path.basename(p)) for p in sorted(glob.glob(os.path.join(d, "*.png")))]


def sample_text(run, step):
    d = os.path.join(run, "samples", step)
    parts = []
    for p in sorted(glob.glob(os.path.join(d, "*.json")) + glob.glob(os.path.join(d, "*.txt")))[:6]:
        parts.append(f"### {os.path.basename(p)}\n```\n{open(p, encoding='utf-8').read()[:3000]}\n```")
    return "\n\n".join(parts) or "_(no text files)_"
