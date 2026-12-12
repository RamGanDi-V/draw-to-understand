"""Rescore saved diagnostic rows with the current parser: python tools/rescore.py rows.jsonl [items.json ...]

Prints accuracy by model x cond (old vs new) and writes <rows>.rescored.jsonl next to the input."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d2u import diag  # noqa: E402

src = sys.argv[1]
item_files = sys.argv[2:] or [os.path.join(os.path.dirname(diag.__file__), "..", "data", "diag", f)
                              for f in ("caltrans_items.json", "caltrans_items_v2.json")]
kind = {}
for p in item_files:
    for it in diag.load_items(p):
        kind[it.id] = it.kind
rows = [json.loads(line) for line in open(src)]
for r in rows:
    if r["id"] not in kind:
        continue
    pred = diag.final_answer(r["pred"]) if r["cond"] == "draw" else r["pred"]
    r["ok_old"], r["ok"] = r["ok"], bool(diag.score(pred, r["gold"], kind[r["id"]]))
out = src.replace(".jsonl", ".rescored.jsonl")
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
d = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(d.pivot_table("ok", "model", "cond").round(2).to_string())
print("changed rows:", int((d["ok"] != d.get("ok_old", d["ok"])).sum()), "->", out)
