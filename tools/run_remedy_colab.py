"""Frontier models on the size-ladder remedies (d2u/remedy.py: tiling, one-step zoom, oracle zoom).
API only, so a CPU runtime is enough. Use from a notebook after cloning the repo (no Drive needed):

    FRONTIER = ["openai/gpt-6.2-astra"]; CONDS = ("m3z", "m4z", "m3o", "m4o", "m3t", "m4t"); BUDGET_USD = 60
    %run -i tools/run_remedy_colab.py

Rows go to OUT/remedy_frontier.jsonl (resumable), progress to OUT/remedy_log.txt.
"""
import os
import sys
import time

import pymupdf as fitz

g = globals()
CODE = g.get("CODE", "/content/draw-to-understand")
sys.path.insert(0, CODE)
from d2u import diag, remedy  # noqa: E402

OUT = g.get("OUT", "/content/work/diag")
FRONTIER = g.get("FRONTIER", ["openai/gpt-6.2-astra"])
CONDS = g.get("CONDS", remedy.REMEDIES)
BUDGET_USD = g.get("BUDGET_USD", 60.0)
IDS = g.get("IDS")          # optional subset of item ids
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/remedy_log.txt", "a", buffering=1)


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    LOG.write(line + "\n")
    print(line, flush=True)


def key():
    try:
        from google.colab import userdata
        for n in ("OPENROUTER_API_KEY", "OPENROUTER"):
            try:
                if userdata.get(n):
                    return userdata.get(n)
            except Exception:
                pass
    except ImportError:
        pass
    return os.environ.get("OPENROUTER_API_KEY")


pdf = diag.fetch_pdf(f"{os.path.dirname(OUT)}/sources")
doc = fitz.open(pdf)
ITEMS = (diag.load_items(f"{CODE}/data/diag/caltrans_items.json")
         + diag.load_items(f"{CODE}/data/diag/caltrans_items_v2.json"))
if IDS:
    ITEMS = [it for it in ITEMS if it.id in set(IDS)]
K = key()
for m in FRONTIER:
    try:
        r = remedy.OpenRouterMulti(m, K, budget_usd=BUDGET_USD, log=log)
        remedy.run(r, doc, ITEMS, conds=CONDS, out_path=f"{OUT}/remedy_frontier.jsonl", log=log)
        log(f"done {m}: spent ${diag.OpenRouterRunner.spent:.2f}")
    except diag.BudgetExceeded as e:
        log(f"budget stop: {e}")
        break
    except Exception as e:
        log(f"{m} failed: {e!r}")
log(f"all done, spent ${diag.OpenRouterRunner.spent:.2f}")
