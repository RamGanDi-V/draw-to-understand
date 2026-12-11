"""Frontier models on the size-ladder remedies (d2u/remedy.py). API only: a CPU runtime is enough,
no Drive needed. After cloning the repo:

    FRONTIER = ["openai/gpt-6.2-astra"]; CONDS = remedy.REMEDIES; BUDGET_USD = 60; WORKERS = 6
    %run -i tools/run_remedy_colab.py

Calls run in WORKERS threads (each with its own PDF handle). Rows go to OUT/remedy_frontier.jsonl
(resumable), progress to OUT/remedy_log.txt; the cell returns at once, call status() to follow.
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pymupdf as fitz

g = globals()
CODE = g.get("CODE", "/content/draw-to-understand")
sys.path.insert(0, CODE)
from d2u import diag, remedy  # noqa: E402

OUT = g.get("OUT", "/content/work/diag")
FRONTIER = g.get("FRONTIER", ["openai/gpt-6.2-astra"])
CONDS = g.get("CONDS", remedy.REMEDIES)
BUDGET_USD = g.get("BUDGET_USD", 60.0)
WORKERS = g.get("WORKERS", 6)
IDS = g.get("IDS")
os.makedirs(OUT, exist_ok=True)
OUTF = f"{OUT}/remedy_frontier.jsonl"
LOG = open(f"{OUT}/remedy_log.txt", "a", buffering=1)
_lock = threading.Lock()


def log(msg):
    with _lock:
        LOG.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def key():
    try:
        from google.colab import userdata
        for n in ("OPENROUTER_API_KEY", "OPENROUTER"):
            try:
                v = userdata.get(n)
                if v:
                    return v
            except Exception:
                pass
    except ImportError:
        pass
    return os.environ.get("OPENROUTER_API_KEY")


PDF = diag.fetch_pdf(f"{os.path.dirname(OUT)}/sources")
ITEMS = (diag.load_items(f"{CODE}/data/diag/caltrans_items.json")
         + diag.load_items(f"{CODE}/data/diag/caltrans_items_v2.json"))
if IDS:
    ITEMS = [it for it in ITEMS if it.id in set(IDS)]
K = key()
assert K, "no OpenRouter secret"
DONE = set()
if os.path.exists(OUTF):
    DONE = {(j["model"], j["id"], j["cond"]) for j in map(json.loads, open(OUTF))}
_tl = threading.local()
STATS = {"ok": 0, "err": 0, "rows": 0}


def job(model, cond, it):
    if not hasattr(_tl, "doc"):
        _tl.doc = fitz.open(PDF)
    r = remedy.OpenRouterMulti(model, K, budget_usd=BUDGET_USD, log=log)
    if (r.name, it.id, cond) in DONE:
        return
    try:
        row = remedy.ask(r, _tl.doc, it, cond, log=log)
    except diag.BudgetExceeded:
        return
    except Exception as e:
        STATS["err"] += 1
        log(f"ERR {model} {it.id} {cond}: {e!r}"[:400])
        return
    with _lock:
        with open(OUTF, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        STATS["rows"] += 1
        STATS["ok"] += int(row["ok"])
    log(f"{r.name[:14]:14s} {it.id:22s} {cond:4s} ok={int(row['ok'])} pred={row['pred'][:40]!r} gold={row['gold']!r} ${remedy.OpenRouterMulti.SPENT.get(model, 0):.2f}")


POOL = ThreadPoolExecutor(WORKERS)
FUTS = [POOL.submit(job, m, c, it) for c in CONDS for it in ITEMS for m in FRONTIER]


def status():
    done = sum(f.done() for f in FUTS)
    print(f"{done}/{len(FUTS)} tasks, rows {STATS['rows']}, errors {STATS['err']}, spent {dict((k, round(v, 2)) for k, v in remedy.OpenRouterMulti.SPENT.items())}")


status()
