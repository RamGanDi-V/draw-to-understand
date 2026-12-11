"""Run the Caltrans diagnostic in Colab: open models on the GPU and frontier models via OpenRouter
at the same time (frontier calls are network-bound, so they run in a background thread).

Use from notebook 06 after the setup cell:  %run -i tools/run_diag_colab.py
Reads MODELS, CONDS, RUN_OPEN, RUN_FRONTIER, FRONTIER, BUDGET_USD, OUT, DEVICE_MAP, CODE, V2 from the
notebook if set. V2=True runs the v2 item set (data/diag/caltrans_items_v2.json, five frontier
failure types, conditions full/crop/text/struct/draw), writes *_v2.jsonl files and skips ADA. Open-model rows go to OUT/caltrans.jsonl and OUT/ada.jsonl, frontier rows to
OUT/caltrans_frontier.jsonl and OUT/ada_frontier.jsonl (separate files: two writers). Progress is
logged to OUT/run_log.txt so it can be followed from the Colab terminal (tail -f).
"""
import os
import sys
import threading
import time

import pymupdf as fitz
import torch

from d2u import diag

g = globals()
CODE = g.get("CODE", "/content/draw-to-understand")
OUT = g.get("OUT", "/content/drive/MyDrive/draw-to-understand/diag")
MODELS = g.get("MODELS", ["Qwen/Qwen3.5-2B", "Qwen/Qwen3-VL-2B-Instruct"])
CONDS = g.get("CONDS", ("full", "text", "crop", "cf", "hires", "ocr"))
FRONTIER = g.get("FRONTIER", "auto")
BUDGET_USD = g.get("BUDGET_USD", 60.0)
DEVICE_MAP = g.get("DEVICE_MAP", "auto" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/run_log.txt", "a", buffering=1)


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    LOG.write(line + "\n")
    print(line, flush=True)


def openrouter_key():
    try:
        from google.colab import userdata
    except ImportError:
        return os.environ.get("OPENROUTER_API_KEY")
    for name in ("OPENROUTER_API_KEY", "OPENROUTER", "OPENROUTER_KEY"):
        try:
            k = userdata.get(name)
            if k:
                return k
        except Exception:
            pass
    return None


V2 = g.get("V2", False)
if V2:
    CONDS = g.get("CONDS_V2", diag.CONDITIONS_V2)
TAG = "_v2" if V2 else ""
pdf = diag.fetch_pdf(f"{os.path.dirname(OUT)}/sources")
ITEMS = diag.load_items(f"{CODE}/data/diag/caltrans_items{TAG}.json")
# CC=True: floor-plan counting density ladder (CubiCasa5K), see d2u/cc.py
CC = g.get("CC", False)
if CC:
    from d2u import cc
    V2, TAG = True, "_cc"
    CC_ITEMS = cc.build(f"{os.path.dirname(OUT)}/cubicasa")
ITEMS_FRONTIER = None
# AUTOQA=True: auto-generated read / dots / label items (data/diag/autoqa_items.json) on the size
# ladder; frontier models get only the core subset (AUTOQA_CORE_FRONTIER, default True)
if g.get("AUTOQA", False):
    import json as _json
    V2, TAG = True, "_autoqa"
    CONDS = g.get("CONDS_AUTOQA", diag.CONDITIONS_SIZE)
    _raw = _json.load(open(f"{CODE}/data/diag/autoqa_items.json"))["items"]
    ITEMS = [diag.Item(**{k: v for k, v in r.items() if k != "core"}) for r in _raw]
    ITEMS_FRONTIER = [it for it, r in zip(ITEMS, _raw) if r["core"]] if g.get("AUTOQA_CORE_FRONTIER", True) else ITEMS
# SIZE=True: size ladder on all items of v1 + v2 (sheet mosaics 1x1 .. 4x4 at a fixed pixel budget)
if g.get("SIZE", False):
    V2, TAG = True, "_size"     # V2 only to skip ADA
    CONDS = g.get("CONDS_SIZE", diag.CONDITIONS_SIZE)
    ITEMS = (diag.load_items(f"{CODE}/data/diag/caltrans_items.json")
             + diag.load_items(f"{CODE}/data/diag/caltrans_items_v2.json"))
ADA_QA, ADA_IMG = f"{CODE}/data/real/ada_qa.json", f"{CODE}/data/real/ada"


def frontier_job():
    try:
        doc = fitz.open(pdf)        # own handle: PyMuPDF documents are not thread-safe
        df = diag.openrouter_models()
        front = diag.pick_flagships(df) if FRONTIER == "auto" else list(FRONTIER)
        log("frontier models: " + ", ".join(front))
        log(df[df.id.isin(front)].to_string())
        key = openrouter_key()
        if not key:
            log("frontier: no OpenRouter secret found, skipped")
            return
        for m in front:
            try:
                r = diag.OpenRouterRunner(m, key, budget_usd=BUDGET_USD, log=log)
                if CC:
                    cc.run(r, CC_ITEMS, out_path=f"{OUT}/cc_frontier.jsonl", log=log)
                else:
                    diag.run(r, doc, g.get("ITEMS_FRONTIER") or ITEMS, conds=CONDS,
                             out_path=f"{OUT}/caltrans_frontier{TAG}.jsonl", log=log)
                if not (V2 or CC or g.get("SIZE") or g.get("AUTOQA")):  # ADA only in the v1 run
                    diag.run_ada(r, ADA_QA, ADA_IMG, out_path=f"{OUT}/ada_frontier.jsonl", log=log)
                log(f"frontier done {m}: spent ${diag.OpenRouterRunner.spent:.2f}")
            except diag.BudgetExceeded:
                raise
            except Exception as e:
                log(f"frontier {m} failed, next model: {e!r}")
    except diag.BudgetExceeded as e:
        log(f"frontier stopped: {e}")
    except Exception as e:
        log(f"frontier crashed: {e!r}")


def open_job():
    doc = fitz.open(pdf)
    for m in MODELS:
        try:
            log(f"open model {m}")
            r = diag.HFRunner(m, device_map=DEVICE_MAP)
            if CC:
                cc.run(r, CC_ITEMS, out_path=f"{OUT}/cc.jsonl", log=log)
            else:
                diag.run(r, doc, ITEMS, conds=CONDS, out_path=f"{OUT}/caltrans{TAG}.jsonl", log=log)
            if not (V2 or CC or g.get("SIZE") or g.get("AUTOQA")):  # ADA only in the v1 run
                diag.run_ada(r, ADA_QA, ADA_IMG, out_path=f"{OUT}/ada.jsonl", log=log)
            del r
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            log(f"open model {m} crashed: {e!r}")


threads = []
if g.get("RUN_FRONTIER", False):
    t = threading.Thread(target=frontier_job, daemon=True)
    t.start()
    threads.append(t)
if g.get("RUN_OPEN", True):
    open_job()
for t in threads:
    t.join()
log("all done")
