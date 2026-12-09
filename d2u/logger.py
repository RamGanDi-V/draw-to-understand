"""Run logging that both humans and LLM assistants can read.

runs/<name>/
  config.json        exact configuration
  metrics.jsonl      one JSON object per logged step (machine readable)
  samples/step_XXXX/ input/overlay PNGs + raw completions + reward breakdown
  REPORT.md          human/LLM-readable summary with tables and figure links
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class RunLogger:
    def __init__(self, run_dir, config: dict | None = None):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "samples").mkdir(exist_ok=True)
        (self.dir / "figures").mkdir(exist_ok=True)
        self.t0 = time.time()
        if config is not None:
            (self.dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    def log(self, step: int, **metrics):
        rec = dict(step=step, elapsed_min=round((time.time() - self.t0) / 60, 2), **metrics)
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        return rec

    def metrics(self):
        p = self.dir / "metrics.jsonl"
        return [json.loads(l) for l in open(p)] if p.exists() else []

    def sample_dir(self, step: int):
        d = self.dir / "samples" / f"step_{step:05d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_json(self, name, obj):
        (self.dir / name).write_text(json.dumps(obj, indent=2, default=float))

    def write_report(self, title: str, sections: list[tuple[str, str]]):
        md = [f"# {title}", ""]
        for h, body in sections:
            md += [f"## {h}", "", body, ""]
        (self.dir / "REPORT.md").write_text("\n".join(md))
        return self.dir / "REPORT.md"


def md_table(rows: list[dict], cols: list[str] | None = None, fmt="{:.3f}"):
    if not rows:
        return "_(empty)_"
    cols = cols or list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(fmt.format(v) if isinstance(v, float) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
