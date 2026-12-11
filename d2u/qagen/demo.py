"""End-to-end draft demo: source -> sheet (PNG + SVG GT) -> QA JSON -> checks -> gallery.

    python -m d2u.qagen.demo --out work/qagen_demo            # CPU, ~30 s
    python -m d2u.qagen.demo --out work/qagen_demo --no-ifc   # skip the IFC download
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request

from . import edits, qa, sheet, shortcuts, synth_plan

# buildingSMART "Duplex Apartment" sample (IFC2x3, Revit export), mirrored on GitHub.
DUPLEX_URL = "https://raw.githubusercontent.com/youshengCode/IfcSampleFiles/main/Ifc2x3_Duplex_Architecture.ifc"

STYLES = {   # difficulty ladder: the same model, drawn bigger/cleaner or smaller/denser
    "easy": sheet.SheetStyle(px_per_m=60, text_px=15, density=1.0),
    "medium": sheet.SheetStyle(px_per_m=40, text_px=11, density=1.0),
    "hard": sheet.SheetStyle(px_per_m=24, text_px=7, density=2.0, line_px=1.0),
}


def fetch_duplex(dst):
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        urllib.request.urlretrieve(DUPLEX_URL, dst)
    return dst


def save_render(rendered, out_dir, stem):
    paths = []
    for sh in rendered["sheets"]:
        p = os.path.join(out_dir, f"{stem}_{sh['name']}")
        sh["image"].save(p + ".png")
        with open(p + ".svg", "w") as f:
            f.write(sh["svg"])
        paths.append(os.path.basename(p) + ".png")
    return paths


def crop_evidence(rendered, item, pad=40):
    """Oracle crop around the item's evidence elements (diagnostic control: locate vs. read)."""
    boxes = []
    for sh in rendered["sheets"]:
        boxes += [sh["boxes"][e] for e in item["evidence"] if e in sh["boxes"]]
        img = rendered["sheets"][0]["image"]
    if not boxes:
        return img
    x0 = min(b[0] for b in boxes) - pad; y0 = min(b[1] for b in boxes) - pad
    x1 = max(b[2] for b in boxes) + pad; y1 = max(b[3] for b in boxes) + pad
    return img.crop((max(0, int(x0)), max(0, int(y0)), min(img.width, int(x1)), min(img.height, int(y1))))


def build_synthetic(out_dir, seeds=range(3), level="hard", per_template=3):
    items, renders = [], {}
    for seed in seeds:
        plan = synth_plan.generate(seed=seed, n_rooms=12, density=STYLES[level].density)
        r = sheet.render(plan, STYLES[level])
        imgs = save_render(r, out_dir, f"synth{seed}_{level}")
        its = qa.generate(plan, density=STYLES[level].density, per_template=0, seed=seed)
        its = shortcuts.visible(its, r)
        for it in its:
            it["images"] = imgs
            it["style"] = level
        items += its
        renders[plan.name] = (plan, r)
    return items, renders


def build_ifc(out_dir, ifc_path, level="medium"):
    from . import ifc_plan
    plan = ifc_plan.load(ifc_path, storey="Level 1", seed=0, density=1.0)
    st = STYLES[level]
    r = sheet.render(plan, sheet.SheetStyle(px_per_m=st.px_per_m * 1.5, text_px=st.text_px, density=2.0))
    imgs = save_render(r, out_dir, f"duplex_L1_{level}")
    its = shortcuts.visible(qa.generate(plan, density=2.0, per_template=0), r)
    for it in its:
        it["images"] = imgs
        it["style"] = level
    return plan, r, its


def counterfactual_demo(out_dir, seed=3, level="medium"):
    plan = synth_plan.generate(seed=seed, n_rooms=12)
    its = qa.generate(plan, per_template=0)
    st = STYLES[level]
    pairs = []
    for k, (pc, desc) in enumerate([edits.remove_door(plan, _first_inner_door(plan)),
                                    edits.set_corridor_clear(plan, 1050 if plan.meta["corridor_clear"] >= 1120 else 1500)]):
        rows = edits.flipped(edits.reanswer(its, pc))
        r0 = sheet.render(plan, st)
        r1 = sheet.render(pc, st)
        a = save_render(r0, out_dir, f"cf{k}_before")
        b = save_render(r1, out_dir, f"cf{k}_after")
        pairs.append(dict(edit=desc, images_before=a, images_after=b, flipped=rows))
    return pairs, plan


def _first_inner_door(plan):
    from .model import EXT
    # a door whose removal disconnects a room: the strongest counterfactual
    for d in plan.doors.values():
        if EXT not in d.rooms:
            p, _ = edits.remove_door(plan, d.id)
            if any(p.doors_to_exit(r) is None for r in p.rooms):
                return d.id
    return next(d.id for d in plan.doors.values() if EXT not in d.rooms)


def strip(it):
    keep = ("id", "plan", "images", "style", "template", "level", "kind", "answer_type", "question", "prompt",
            "answer", "evidence", "params")
    return {k: it[k] for k in keep if k in it}


def main(out="work/qagen_demo", ifc=True, ifc_path=None):
    os.makedirs(out, exist_ok=True)
    report = {}
    syn, renders = build_synthetic(out)
    report["synthetic_raw"] = shortcuts.answer_stats(syn)
    report["blind_baseline_raw"] = shortcuts.blind_baseline(syn)
    bal = shortcuts.balance(syn)
    report["blind_baseline_balanced"] = shortcuts.blind_baseline(bal)
    report["leakage"] = shortcuts.leakage(bal)
    # The text-only filter needs a stochastic text-only answerer (an LLM, or the VLM with no image, k>=3
    # samples). The deterministic prior stand-in would just delete the majority answer, so here we only
    # report how many items it gets right; the notebook runs the real filter with a VLM.
    _, hit = shortcuts.text_only_filter(bal, shortcuts.prior_guess_fn(bal), k=1)
    report["prior_guess_correct"] = f"{len(hit)}/{len(bal)}"
    kept = bal
    sample = []
    import random
    rng = random.Random(0)
    by = {}
    for it in kept:
        by.setdefault(it["template"], []).append(it)
    for t, its in sorted(by.items()):
        rng.shuffle(its)
        sample += its[:3]
    ifc_items = []
    if ifc:
        try:
            path = ifc_path or fetch_duplex(os.path.join(out, "_src", "Duplex_A.ifc"))
            plan, r, ifc_items = build_ifc(out, path)
            report["ifc"] = dict(rooms=len(plan.rooms), doors=len(plan.doors), windows=len(plan.windows),
                                 open_links=plan.links, dropped_doors=plan.meta.get("dropped_doors", []),
                                 n_items=len(ifc_items))
            renders[plan.name] = (plan, r)
        except Exception as e:   # keep the demo usable offline
            report["ifc"] = f"skipped: {e!r}"
    pairs, _ = counterfactual_demo(out)
    with open(os.path.join(out, "qa_synthetic_all.json"), "w") as f:
        json.dump([strip(i) for i in kept], f, indent=1)
    with open(os.path.join(out, "qa_sample.json"), "w") as f:
        json.dump(dict(synthetic=[strip(i) for i in sample],
                       ifc_duplex=[strip(i) for i in _per_template(ifc_items, 2)],
                       counterfactual_pairs=pairs), f, indent=1)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report, renders, sample, ifc_items, pairs


def _per_template(items, n):
    out, seen = [], {}
    for it in items:
        if seen.get(it["template"], 0) < n:
            out.append(it); seen[it["template"]] = seen.get(it["template"], 0) + 1
    return out


def gallery(out, path=None, seed=0):
    """One figure: difficulty ladder, zoom, IFC source, counterfactual pair, QA examples."""
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    J = json.load(open(os.path.join(out, "qa_sample.json")))
    fig = plt.figure(figsize=(20, 13), dpi=110)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1, 1])

    def show(ax, img, title):
        ax.imshow(img); ax.set_title(title, fontsize=11, loc="left"); ax.axis("off")

    hard = Image.open(os.path.join(out, f"synth{seed}_hard_A-101.png"))
    show(fig.add_subplot(gs[0, 0:2]), hard, f"(a) synthetic office floor, 'hard' style ({hard.width}x{hard.height}px, "
                                             f"7px text, density 2) + SVG GT from the same draw calls")
    w, h = hard.size
    show(fig.add_subplot(gs[0, 2]), hard.crop((int(w * 0.33), int(h * 0.15), int(w * 0.56), int(h * 0.55))).resize(
        (int(w * 0.23 * 3), int(h * 0.40 * 3)), Image.NEAREST), "(b) 3x zoom of (a): tags, symbols, dims at native size")
    p = os.path.join(out, "duplex_L1_medium_A-101.png")
    if os.path.exists(p):
        im = Image.open(p)
        from PIL import ImageOps
        left = im.crop((0, 0, int(im.width * 0.72), int(im.height * 0.85)))
        bb = ImageOps.invert(left.convert("L")).getbbox()
        show(fig.add_subplot(gs[1:, 0]), left.crop((max(0, bb[0] - 20), max(0, bb[1] - 20), bb[2] + 20, bb[3] + 20)),
             "(c) public IFC (buildingSMART Duplex, Level 1)\n    -> same Plan model -> same renderer + QA")
    b0 = Image.open(os.path.join(out, "cf0_before_A-101.png")); b1 = Image.open(os.path.join(out, "cf0_after_A-101.png"))
    box = (int(b0.width * 0.08), int(b0.height * 0.40), int(b0.width * 0.45), int(b0.height * 0.78))
    cf = J["counterfactual_pairs"][0]
    show(fig.add_subplot(gs[1, 1]), b0.crop(box), "(d) counterfactual: before")
    show(fig.add_subplot(gs[1, 2]), b1.crop(box), f"(e) after: {cf['edit']}")
    ax = fig.add_subplot(gs[2, 1:]); ax.axis("off")
    lines = ["(f) templated QA (answers computed from the model, never from pixels)", ""]
    want = ["count_symbol_room", "dim_room_width", "xref_door_width", "adjacent_by_door", "egress_doors",
            "rule_door_width", "rule_corridor_clear", "rule_egress_rooms"]
    for t in want:
        it = next((i for i in J["synthetic"] if i["template"] == t), None)
        if it:
            q = textwrap.shorten(it["question"], 118)
            lines.append(f"[{it['level']} {t}] {q}  ->  {textwrap.shorten(it['answer'], 30)}")
    lines += ["", "counterfactual flips for (d)->(e):"]
    for r in cf["flipped"][:4]:
        lines.append(f"  {textwrap.shorten(r['question'], 100)}   {r['answer']} -> {r['answer_cf']}")
    ax.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.6)
    fig.tight_layout()
    path = path or os.path.join(out, "gallery.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/qagen_demo")
    ap.add_argument("--no-ifc", action="store_true")
    ap.add_argument("--ifc-path", default=None)
    a = ap.parse_args()
    rep, *_ = main(a.out, ifc=not a.no_ifc, ifc_path=a.ifc_path)
    print("gallery:", gallery(a.out))
    print(json.dumps(rep, indent=1)[:3000])
