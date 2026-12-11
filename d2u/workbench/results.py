"""Model diagnostic results: load any of our result JSONL formats into one row shape, pivot, plot,
and resolve the image an item was asked about (for the error gallery).

Row shape: model, id, cond, level, pred, gold, ok (+ template, source file).
"""
from __future__ import annotations

import glob
import json
import os

RESULT_DIRS = ["data/diag/results", "work/workbench/results", "work/diag", "/content/drive/MyDrive/draw-to-understand/diag"]
ERROR_TYPES = ["locate (did not find the region)", "read (OCR / small text)", "count / perceive",
               "bind (dimension or label to feature)", "cross-ref (table, schedule, other view)",
               "topology / spatial", "domain knowledge", "answer format / parse", "gold is wrong", "other"]
LABELS = os.path.join(os.environ.get("D2U_WORK", "work/workbench"), "error_labels.jsonl")


def find_files(extra_dirs=()):
    out = []
    for d in list(extra_dirs) + RESULT_DIRS:
        out += sorted(glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True))
    return list(dict.fromkeys(out))


def _norm(r, src):
    model = r.get("model") or os.path.splitext(os.path.basename(src))[0].replace("probe_", "")
    ok = r.get("ok")
    if ok is None and "correct" in r:
        ok = float(r["correct"]) > 0.5
    iid = str(r.get("id"))
    level = r.get("level") or r.get("template", "?")
    # the same level names (L1..L4) mean different item sets: prefix the dataset
    ds = "qagen" if iid.startswith("synth-") or "|" in iid else ("" if level.startswith("ADA") else "caltrans")
    return dict(model=model, id=iid, cond=r.get("cond", "full"), dataset=ds or "ada",
                level=f"{ds}:{level}" if ds else level, template=r.get("template", ""),
                pred=str(r.get("pred", ""))[:400], gold=str(r.get("gold", r.get("answer", ""))),
                ok=bool(ok), text_px=r.get("text_px"), cf_flipped=r.get("cf_flipped"), set=r.get("set"),
                source=os.path.basename(src))


def load(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(_norm(json.loads(line), p))
    return rows


def frame(rows, models=None, conds=None):
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if models:
        df = df[df.model.isin(models)]
    if conds:
        df = df[df.cond.isin(conds)]
    return df


def pivot(df):
    """model x level accuracy per condition, n, and counterfactual pair accuracy (right on both)."""
    if df.empty:
        return df
    t = df.pivot_table(index=["model", "level"], columns="cond", values="ok", aggfunc="mean").round(2)
    t = t.join(df.groupby(["model", "level"]).id.nunique().rename("n"))
    w = df.pivot_table(index=["model", "level", "id"], columns="cond", values="ok", aggfunc="first")
    base = "full" if "full" in w.columns else "full@1.00"
    if {base, "cf"} <= set(w.columns):
        pr = w.dropna(subset=["cf", base])
        pr = (pr[base].astype(bool) & pr["cf"].astype(bool)).groupby(level=[0, 1]).mean().round(2)
        t = t.join(pr.rename("cf_pair"))
        if "cf_flipped" in df:   # pair accuracy only where the edit changed the answer (the hard pairs)
            fl = df[(df.cond == "cf") & (df.cf_flipped == True)][["model", "id"]]  # noqa: E712
            wf = w.reset_index().merge(fl, on=["model", "id"]).set_index(["model", "level", "id"])
            if len(wf):
                pf = (wf[base].astype(bool) & wf["cf"].astype(bool)).groupby(level=[0, 1]).mean().round(2)
                t = t.join(pf.rename("cf_pair_flipped"))
    return t.reset_index()


def bias_warnings(df, thr=0.6):
    """Levels where the prior-only majority baseline already scores >= thr: the answers are guessable."""
    b = df[df.model == "baseline-majority"]
    if b.empty:
        return []
    acc = b.groupby("level").agg(acc=("ok", "mean"), n=("id", "nunique"))
    return [f"`{lv}`: majority guess {r.acc:.2f} on {int(r.n)} items" for lv, r in acc.iterrows() if r.acc >= thr]


def heatmap(df, cond="full"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Studio sets name the as-designed sheet full@1.00: show it under "full" too
    d = df[df.cond.isin(["full", "full@1.00"])] if cond == "full" else df[df.cond == cond]
    ncol = d.level.nunique() if not d.empty else 1
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * ncol + 3), max(2.4, 0.45 * d.model.nunique() + 1.6)))
    if d.empty:
        ax.text(0.5, 0.5, f"no rows for condition '{cond}'", ha="center"); ax.axis("off")
        return fig
    m = d.pivot_table(index="model", columns="level", values="ok", aggfunc="mean")
    im = ax.imshow(m.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(m.shape[0]), m.index, fontsize=8)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"accuracy, condition = {cond}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    return fig


def breakdown(df):
    """Accuracy vs. annotation text size (px) per model, from full@F ladder rows; None if there are none."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df.cond.str.startswith("full@") & df.text_px.notna()] if "text_px" in df else df.iloc[:0]
    if d.empty:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for m, g in d.groupby("model"):
        a = g.groupby("text_px").ok.agg(["mean", "count"]).sort_index()
        ax.plot(a.index, a["mean"], marker="o", label=f"{m}")
    if "crop" in set(df.cond):
        for m, g in df[df.cond == "crop"].groupby("model"):
            ax.axhline(g.ok.mean(), ls=":", lw=1, color="gray")
    ax.set_xlabel("annotation text height on the image (px)"); ax.set_ylabel("accuracy")
    ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    ax.set_title("where reading breaks (dotted: oracle crop)", fontsize=9)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- images for the gallery
_CACHE = {}


def item_image(row):
    """Best-effort: the image the model saw for this row (None for text-only or unknown sources)."""
    if row.get("cond") == "text":
        return None, "(text-only condition: no image)"
    iid = row["id"]
    try:
        st = _studio_set(row.get("set"))
        if st is not None:
            it = next(i for i in st.items if i["id"] == iid)
            img, prompt, gold = st.input(it, row["cond"])
            extra = f"\n\n_edit: {it['cf']['edit']}_" if row["cond"] == "cf" else ""
            return img, prompt + extra
        if iid.startswith("ada"):
            return _ada_image(iid)
        if iid.startswith("synth-"):
            return _qagen_image(iid)
        return _caltrans_image(iid, row.get("cond", "full"))
    except Exception as e:  # missing download, offline, unknown id
        return None, f"(image not available: {e})"


def item_compare(row):
    """A second view for the gallery: the original sheet for a cf row (what changed), the oracle crop
    for a full-sheet row of a Studio set (was the evidence readable at all?)."""
    try:
        st = _studio_set(row.get("set"))
        if st is None:
            return None, ""
        it = next(i for i in st.items if i["id"] == row["id"])
        if row["cond"] == "cf":
            return st.input(it, "full@1.00")[0], f"original (gold {it['answer']}); edited gold {it['cf']['answer']}"
        if row["cond"].startswith("full@"):
            v = st.input(it, "crop")
            return (v[0], "oracle crop of the evidence (1.00 sheet)") if v else (None, "")
    except Exception as e:
        return None, f"({e})"
    return None, ""


def _studio_set(name):
    from . import evalrun
    if not name:
        return None
    p = os.path.join(evalrun.WORK, "datasets", name, "qa.json")
    if not os.path.exists(p):
        return None
    if ("studio", p) not in _CACHE:
        _CACHE[("studio", p)] = evalrun.open_set(p)
    return _CACHE[("studio", p)]


def _ada_image(iid):
    """v1 ids are positional (ada00_604.2), v2 ids are stable (ada-604.2-1)."""
    from PIL import Image
    if "ada" not in _CACHE:
        idx = {}
        for path in ("data/real/ada_qa.json", "data/real/ada_qa_v2.json"):
            if os.path.exists(path):
                for i, it in enumerate(json.load(open(path))["items"]):
                    idx[it.get("id") or f"ada{i:02d}_{it['figure']}"] = it
        _CACHE["ada"] = idx
    it = _CACHE["ada"][iid]
    return Image.open(os.path.join("data/real/ada", it["file"])).convert("RGB"), it["q"]


def _qagen_image(iid):
    from ..qagen import qa, sheet, synth_plan
    from ..qagen.demo import STYLES
    plan_name, tname, _ = iid.split("|")
    seed = int(plan_name.split("-")[1])
    st = STYLES["hard"]
    key = ("qagen", seed)
    if key not in _CACHE:
        plan = synth_plan.generate(seed=seed, n_rooms=12, density=st.density)
        _CACHE[key] = (plan, sheet.render(plan, st))
    plan, r = _CACHE[key]
    q = next((it["question"] for it in qa.generate(plan, density=st.density, per_template=0) if it["id"] == iid), "")
    return r["sheets"][0]["image"], q + "  (re-rendered at the demo's 'hard' style)"


def _caltrans_image(iid, cond):
    from .. import diag
    if "caltrans" not in _CACHE:
        items = {}
        for p in ("data/diag/caltrans_items.json", "data/diag/caltrans_items_v2.json"):
            if os.path.exists(p):
                items.update({i.id: i for i in diag.load_items(p)})
        pdf = diag.fetch_pdf(os.path.join(os.environ.get("D2U_WORK", "work/workbench"), "_src"))
        import pymupdf as fitz
        _CACHE["caltrans"] = (items, fitz.open(pdf))
    items, doc = _CACHE["caltrans"]
    it = items[iid]
    c = cond if cond in diag.PIXELS else "full"
    out = diag.build_input(doc, it, c)
    if not out or out[0] is None:
        return None, it.q
    return out[0], out[1]


# ----------------------------------------------------------------------------- labels
def save_label(row, label, note):
    os.makedirs(os.path.dirname(LABELS), exist_ok=True)
    with open(LABELS, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(model=row["model"], id=row["id"], cond=row["cond"], label=label, note=note),
                           ensure_ascii=False) + "\n")


def labels():
    if not os.path.exists(LABELS):
        return {}
    out = {}
    for line in open(LABELS, encoding="utf-8"):
        r = json.loads(line)
        out[(r["model"], r["id"], r["cond"])] = r   # last label wins
    return out
