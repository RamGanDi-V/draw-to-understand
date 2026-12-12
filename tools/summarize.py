"""Compact text summaries of diagnostic jsonl files, for copying numbers out of a Colab terminal.

python tools/summarize.py cc FILE       -> floor-plan counting: acc and signed rel. error by door bin
python tools/summarize.py ladder FILE   -> accuracy by model x cond (x type if present)
"""
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
mode, path = sys.argv[1], sys.argv[2]
d = pd.read_json(path, lines=True)
if mode == "cc":
    d = d[d.pred.notna()]
    d["m"] = d.model.str.replace("-Instruct", "").str[-12:]
    d["b"] = d["bin"].str.split("-").str[0].astype(int)
    for col in ("ok", "rel_err"):
        print(col)
        print(d.pivot_table(col, ["q", "m", "cond"], "b").round(2).to_string())
    print(d.groupby(["q", "m", "cond"]).agg(acc=("ok", "mean"), rel=("rel_err", "mean"),
                                           mae=("rel_err", lambda s: s.abs().mean()), n=("ok", "size")).round(2).to_string())
else:
    d["m"] = d.model.str[:10]
    keys = ["m", "type"] if "type" in d and d["type"].astype(str).str.len().gt(0).any() else ["m"]
    print(d.pivot_table("ok", keys, "cond").round(2).to_string())
    print(d.groupby("m").size().to_string())
