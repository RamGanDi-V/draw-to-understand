"""Generate notebooks/*.ipynb from the cell lists below (single source of truth).
Run: python tools/build_notebooks.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = r'''#@title 0. Setup (run once per Colab session)
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/RamGanDi-V/draw-to-understand.git"
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = "/content/drive/MyDrive/draw-to-understand"   # data, checkpoints, logs persist on Drive
    CODE = "/content/draw-to-understand"
    if not os.path.exists(CODE):
        url = REPO_URL
        try:   # private repo: store a GitHub token as Colab secret "GH_TOKEN" (key icon on the left)
            from google.colab import userdata
            url = url.replace("https://", f"https://{userdata.get('GH_TOKEN')}@")
        except Exception:
            pass
        subprocess.run(["git", "clone", "-q", url, CODE], check=True)
    else:   # always run the latest code
        subprocess.run(["git", "-C", CODE, "pull", "-q"], check=False)
    _torch_before = sys.modules["torch"].__version__ if "torch" in sys.modules else None
    extra = ["vllm==0.35.0"] if globals().get("USE_VLLM") else []   # vLLM pins its own torch build
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{CODE}/requirements.txt", *extra], check=True)
    if _torch_before:
        import importlib.metadata as _md
        if _md.version("torch") != _torch_before:
            raise SystemExit("torch was upgraded for vLLM: Runtime -> Restart session, then Run all again.")
else:
    CODE = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
    WORK = os.environ.get("D2U_WORK", os.path.join(CODE, "work"))
sys.path.insert(0, CODE)
os.makedirs(WORK, exist_ok=True)
DATA, RUNS = f"{WORK}/data", f"{WORK}/runs"
SMOKE = os.environ.get("D2U_SMOKE") == "1"      # tiny CPU smoke-test mode (CI); leave off on Colab
print("code :", CODE, "\noutput:", WORK, "\nsmoke :", SMOKE)'''

GPU = r'''#@title GPU check and model choice
import torch
MODEL_ID = os.environ.get("D2U_MODEL", "Qwen/Qwen3-VL-2B-Instruct")   # alt: "Qwen/Qwen2.5-VL-3B-Instruct"
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0); mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU: {name}  ({mem:.0f} GB)  bf16: {torch.cuda.is_bf16_supported()}")
    assert torch.cuda.is_bf16_supported(), "Use an A100 / L4 / H100 runtime (T4 has no bf16)."
    DTYPE = torch.bfloat16
else:
    print("No GPU: only smoke-test mode makes sense here."); DTYPE = torch.float32
print("model:", MODEL_ID)'''

LOAD_DATA = r'''from d2u import synth
splits = {s: synth.load_split(f"{DATA}/{s}") for s in ["train", "val", "test_easy", "test_hard", "test_ood_style",
          "test_ood_family", "real_ada", "real_bca"] if os.path.exists(f"{DATA}/{s}/data.jsonl")}
print({k: len(v) for k, v in splits.items()})'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def colab_badge(name):
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/RamGanDi-V/draw-to-understand/blob/main/notebooks/{name})")


# ---------------------------------------------------------------------------
NB01 = [
    md("""
# 01 · Data: hard synthetic figures + real ADA / BCA figures
{badge}

**Runtime:** CPU, ~3 min. **Produces:** `WORK/data/<split>/` (PNG + `data.jsonl`) and `WORK/data/REPORT.md`.

Three kinds of data, with different amounts of ground truth:

| source | format | figures | ground truth | used for |
|---|---|---|---|---|
| synthetic **easy** (v0) | generated | unlimited | full D2U-SVG + QA | warm-up, sanity checks |
| synthetic **hard** (v1) | generated in ADA style | unlimited | full D2U-SVG + QA | SFT + RL training, ID/OOD tests |
| **ADA 2010** (DOJ PDF) | raster images | 133 figures / 158 panels | none for SVG; 40 hand-written QA on 14 figures | real-figure transfer test; the other figures are an unlabelled pool for render-reward RL |
| **BCA CoA 2025** | vector PDF | 81 figures | shapes + text positions + written numbers extracted automatically; 8 hand-written QA | real-figure transfer test; `value` reward GT |

What **cannot** get ground truth automatically: element classes and dimension bindings (what each number measures) for
real figures. ADA figures are raster, so even geometry would need manual tracing. BCA figures give exact geometry and
text, but which line is a wall and which point a dimension is attached to still needs human labels.

**Licences.** ADA 2010 Standards are a U.S. federal work (public domain): the crops are committed in `data/real/ada/`.
The BCA Code on Accessibility is © BCA Singapore: its figures are *not* committed; this notebook extracts them at
runtime from the PDF.

Hard synthetic families (all modelled on real ADA figures): `wc_multiview` (604.2 + 604.5.1 + 609.4, plan + elevation),
`door_panels` (404.2.4.1, lettered pull/push panels in random order, mixed units), `parking` (502, vehicles, stippled
aisle, counting), `reach` (308.2.2, conditional rule), `ramp_elev` (405 + 505.10.1, elevation + plan, sometimes NOT TO
SCALE), and held-out `alcove` (305.7). They use ADA conventions: inches over millimetres, vertical text, leaders for short
dimensions, solid poché walls, wheelchair/vehicle symbols and general notes.
""".replace("{badge}", colab_badge("01_synthetic_data.ipynb"))),
    code(SETUP),
    md("## 1. Synthetic splits"),
    code(r'''from d2u import synth, synth_hard
N = dict(train=3000, val=48, test_easy=80, test_hard=150, test_ood_style=60, test_ood_family=60)
if SMOKE:
    N = {k: 6 for k in N}
SPECS = {   # split: (seed offset, families, OOD style?, difficulty)
    "train":           (0,       None,                     False, "mix"),    # half easy, half hard
    "val":             (500_000, synth_hard.HARD_TRAIN,    False, "hard"),
    "test_easy":       (600_000, synth.TRAIN_FAMILIES,     False, "easy"),
    "test_hard":       (650_000, synth_hard.HARD_TRAIN,    False, "hard"),
    "test_ood_style":  (700_000, synth_hard.HARD_TRAIN,    True,  "hard"),   # scanned look: thick, blurred, noisy
    "test_ood_family": (800_000, synth_hard.HARD_OOD,      False, "hard"),   # alcoves: never seen in training
}
for split, (seed0, fams, ood, diff) in SPECS.items():
    recs = synth.build_split(f"{DATA}/{split}", N[split], seed0, families=fams, ood_style=ood,
                             nts_prob=0.05 if split == "train" else 0.0, difficulty=diff)
    print(f"{split:16s} {len(recs):5d} samples")'''),
    md("## 2. Real figures\nADA crops ship with the repo. BCA figures are extracted from the PDF (downloaded from the Journal 1 repository)."),
    code(r'''import urllib.request, json
from d2u import real
BCA_PDF = f"{WORK}/sources/bca-coa2025.pdf"
BCA_URL = "https://raw.githubusercontent.com/RamGanDi-V/figureacc-agent-demo/main/regulations/sources/bca-coa2025.pdf"
os.makedirs(f"{WORK}/sources", exist_ok=True)
if not os.path.exists(BCA_PDF):
    try:
        urllib.request.urlretrieve(BCA_URL, BCA_PDF)
    except Exception as e:
        print("BCA PDF not downloaded:", e, "-> put it at", BCA_PDF)
if os.path.exists(BCA_PDF):
    bca = real.extract_bca(BCA_PDF, f"{WORK}/real/bca")
    print("BCA figures extracted:", len(bca))
real.build_real_split(f"{CODE}/data/real/ada", f"{CODE}/data/real/ada_qa.json", f"{DATA}/real_ada", "ada")
if os.path.exists(f"{WORK}/real/bca/index.json"):
    real.build_real_split(f"{WORK}/real/bca", f"{CODE}/data/real/bca_qa.json", f"{DATA}/real_bca", "bca",
                          f"{WORK}/real/bca/index.json")
# unlabelled real ADA panels for label-free RL; figures used in the QA test are excluded (no leakage)
pool = real.build_real_pool(f"{CODE}/data/real/ada", [f"{CODE}/data/real/ada_qa.json"], f"{DATA}/real_ada_pool")
print("real ADA panels for label-free RL (QA figures held out):", len(pool))
ada_index = json.load(open(f"{CODE}/data/real/ada/index.json"))
print("ADA panels:", len(ada_index), "| figures:", len({r['figure'] for r in ada_index}))'''),
    md("## 3. Look at them\nRow 1: hard synthetic (ID). Row 2: OOD style, held-out family, and two real ADA figures. Row 3: real BCA figures."),
    code(r'''import matplotlib.pyplot as plt
from PIL import Image
names = [s for s in list(SPECS) + ["real_ada", "real_bca"] if os.path.exists(f"{DATA}/{s}/data.jsonl")]
splits = {s: synth.load_split(f"{DATA}/{s}") for s in names}
show = [splits["test_hard"][i] for i in range(min(4, len(splits["test_hard"])))]
show += [splits["test_ood_style"][0], splits["test_ood_family"][0]] + splits["real_ada"][:2]
if "real_bca" in splits:
    show += splits["real_bca"][:3]
cols = 4; rows = (len(show) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(18, 4.6 * rows))
for ax in axes.flat:
    ax.axis("off")
for ax, r in zip(axes.flat, show):
    ax.imshow(Image.open(r["image_abspath"]), cmap="gray")
    ax.set_title(r["id"] + (f"  [{r['caption'][:30]}]" if r.get("caption") else ""), fontsize=9)
plt.tight_layout(); os.makedirs(f"{DATA}/figures", exist_ok=True)
fig.savefig(f"{DATA}/figures/gallery.png", dpi=80, bbox_inches="tight"); plt.show()'''),
    md("## 4. Ground truth: what the model must write\nA hard synthetic figure next to the render of its GT SVG. Dimensions carry inches and millimetres; `data-value` is always mm."),
    code(r'''from d2u.schema import parse
from d2u.render import render
r = splits["test_hard"][0]
print(r["svg"][:1800], "..." if len(r["svg"]) > 1800 else "")
fig, ax = plt.subplots(1, 2, figsize=(14, 7))
ax[0].imshow(Image.open(r["image_abspath"]), cmap="gray"); ax[0].set_title("input image"); ax[0].axis("off")
ax[1].imshow(render(parse(r["svg"])), cmap="gray"); ax[1].set_title("render(GT SVG), default style"); ax[1].axis("off"); plt.show()
print("\nQA items:"); [print(" -", q["type"], "|", q["q"][:110], "->", q["a"]) for q in r["qa"]]'''),
    md("### BCA: semi-automatic ground truth from the vector PDF\nRed = extracted geometry, blue = extracted text. Rotated text that BCA stores as outlines shows up as geometry, not text: one reason the auto GT is only partial."),
    code(r'''if os.path.exists(f"{WORK}/real/bca/index.json"):
    from PIL import ImageDraw
    idx = {r["figure"]: r for r in json.load(open(f"{WORK}/real/bca/index.json"))}
    figs = [f for f in ["24", "43", "28"] if f in idx]
    fig, axes = plt.subplots(len(figs), 2, figsize=(12, 6 * len(figs)))
    for row, f in zip(axes, figs):
        r = idx[f]; im = Image.open(f"{WORK}/real/bca/{r['file']}")
        ov = Image.new("RGB", im.size, "white"); d = ImageDraw.Draw(ov)
        for sh in r["gt"]["shapes"]:
            p = sh["pts"]
            if sh["kind"] == "rect":
                d.rectangle([min(p[0][0], p[1][0]), min(p[0][1], p[1][1]), max(p[0][0], p[1][0]), max(p[0][1], p[1][1])], outline=(220, 0, 0))
            else:
                d.line([tuple(x) for x in p], fill=(220, 0, 0))
        for t in r["gt"]["texts"]:
            d.text(tuple(t["center"]), t["text"][:14], fill=(0, 0, 200), anchor="mm")
        row[0].imshow(im, cmap="gray"); row[0].set_title(f"BCA Figure {f}: {r['caption'][:40]}"); row[0].axis("off")
        row[1].imshow(ov); row[1].set_title(f"{r['n_shapes']} shapes, {r['n_texts']} text spans, numbers: {[v['text'] for v in r['dim_values']][:5]}", fontsize=8); row[1].axis("off")
    plt.tight_layout(); fig.savefig(f"{DATA}/figures/bca_autogt.png", dpi=70, bbox_inches="tight"); plt.show()'''),
    md("## 5. Dataset statistics\nLabel balance matters: if most compliance answers were *yes*, a prior-driven model would look good."),
    code(r'''import collections, numpy as np
from d2u.logger import md_table
rows = []
for s, recs in splits.items():
    yn = [q["a"] for r in recs for q in r["qa"] if q["kind"] == "yesno"]
    chars = [len(r["svg"]) for r in recs if r.get("svg")]
    rows.append(dict(split=s, figures=len(recs), qa=sum(len(r["qa"]) for r in recs),
                     yes_rate=float(np.mean([a == "yes" for a in yn])) if yn else float("nan"),
                     svg_chars_mean=float(np.mean(chars)) if chars else float("nan"),
                     families=dict(collections.Counter(r["family"].split(":")[0] for r in recs))))
table = md_table(rows, ["split", "figures", "qa", "yes_rate", "svg_chars_mean", "families"], fmt="{:.2f}")
print(table)
tags = collections.Counter(t for r in splits["real_ada"] for q in r["qa"] for t in q.get("tags", []))
print("\nreal ADA QA by reading skill:", dict(tags))'''),
    code(r'''# Optional: token lengths with the real tokenizer (downloads ~10 MB)
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ.get("D2U_MODEL", "Qwen/Qwen3-VL-2B-Instruct"))
    for s in ["test_easy", "test_hard"]:
        L = [len(tok(r["svg"])["input_ids"]) for r in splits[s][:200]]
        print(f"{s}: GT SVG tokens mean {np.mean(L):.0f}, p95 {np.percentile(L, 95):.0f}, max {max(L)}  (max_new_tokens=1200)")
except Exception as e:
    print("tokenizer not available:", type(e).__name__)'''),
    code(r'''from pathlib import Path
Path(f"{DATA}/REPORT.md").write_text(f"""# Dataset report

{table}

Real ADA QA by reading skill: {dict(tags)}

![gallery](figures/gallery.png)
![bca auto GT](figures/bca_autogt.png)
""")
print("wrote", f"{DATA}/REPORT.md")'''),
]

# ---------------------------------------------------------------------------
NB02 = [
    md("""
# 02 · The render reward: what it sees, what it misses, and whether it can be hacked
{badge}

**Runtime:** CPU, ~1 min. **Produces:** `WORK/runs/reward_sanity/` (heatmap, panels, `REPORT.md`).

**Main hypothesis.** Closing the gap between the drawing and the render of the model's SVG makes the model read the
drawing better. The training reward is therefore just that gap, gated by validity:

* `format` (gate): XML parses; whitelisted tags/attributes only; no `<image>`, base64, `style`, `path`, `transform`;
  size and coordinate limits. Fails → reward 0.
* `render` (**the reward**): ink-overlay F-score (3 px tolerance) between render(prediction) and the **input image**.
  Needs no ground truth, so it also works on real raster figures.

Diagnostics, computed but **not** optimised: `dimcons` (written value vs geometry; used only in the `render+dimcons`
ablation), and `value` / `bind` (need GT). They tell us whether chasing pixel agreement also fixes numbers and bindings.

**White-background collapse.** Pixel MSE/SSIM on sparse line drawings is maximised by an almost empty canvas.
SymVAE (arXiv 2512.03126) reports this collapse and normalises it away; here `render` is an F-score over *ink* pixels,
so an empty SVG scores exactly 0.
""".replace("{badge}", colab_badge("02_rewards_sanity.ipynb"))),
    code(SETUP),
    code(LOAD_DATA),
    md("## 1. Perturbation matrix\nEach row corrupts the ground truth in one controlled way; cells are mean reward over 20 easy + 30 hard test figures."),
    code(r'''import numpy as np, matplotlib.pyplot as plt
from PIL import Image
from d2u.rewards import score
from d2u.perturb import CASES
from d2u.logger import RunLogger, md_table
from d2u import viz
log = RunLogger(f"{RUNS}/reward_sanity")
recs = splits["test_easy"][:20] + splits["test_hard"][:30]
table = []
for name, fn in CASES.items():
    acc = {}
    for r in recs:
        img = Image.open(r["image_abspath"])
        res = score(fn(r["svg"]), img, r["svg"], r["mm_per_unit"], "monitor")
        for k in ["render", "dimcons", "value", "bind"]:
            acc.setdefault(k, []).append(res.parts.get(k, 0.0))
        acc.setdefault("total", []).append(res.total)
        acc.setdefault("valid", []).append(res.parts.get("format", 0.0))
    table.append(dict(case=name, **{k: float(np.mean(v)) for k, v in acc.items()}))
fig = viz.reward_heatmap(table, [t["case"] for t in table], ("valid", "render", "dimcons", "value", "bind"),
                         title="training reward = valid x render;  dimcons / value / bind = diagnostics only")
viz.save(fig, log.dir / "figures/perturbation_heatmap.png"); plt.show()
print(md_table(table, ["case", "valid", "render", "dimcons", "value", "bind"], fmt="{:.2f}"))'''),
    md("""**How to read it.** The reward is `valid × render`. It drops for missing or misplaced geometry, missing
dimensions, empty output and every hack. It barely moves for a wrong number or a wrong binding: one changed digit or
one extension line is a handful of pixels. That is the honest limit of the signal, and exactly what the experiment
tests: does chasing pixel agreement over many figures still teach the model to read numbers and datums
(measured in notebook 05 by direct QA), even though no single reward punishes those errors strongly?"""),
    code(r'''assert table[0]["total"] > 0.95, "GT must score ~1"
gt = table[0]["total"]
for t in table[1:]:
    if t["case"].startswith("HACK") or t["case"] in ("empty svg", "truncated output", "dimensions only", "shift geometry +10"):
        assert t["total"] < gt - 0.1, f"{t['case']} is not penalised"
print("render reward of each case:", {t["case"]: round(t["total"], 3) for t in table})'''),
    md("## 2. Look at a few cases\nOverlay colours: **orange** = ink in the input that the prediction missed, **blue** = extra ink, **black** = agreement."),
    code(r'''r = [x for x in splits["test_hard"] if x["family"] == "wc_multiview"][0]
img = Image.open(r["image_abspath"])
names = ["GT (upper bound)", "shift geometry +10", "wrong binding", "HACK fill canvas"]
fig, axes = plt.subplots(len(names), 4, figsize=(16, 4.4 * len(names)))
for row, n in zip(axes, names):
    svg = CASES[n](r["svg"])
    viz.case_panel(img, svg, r["svg"], score(svg, img, r["svg"], r["mm_per_unit"]), title=n, ax_row=row)
plt.tight_layout(); viz.save(fig, log.dir / "figures/cases.png"); plt.show()'''),
    md("## 3. Ceiling under style shift\nThe input style (line weight, hatch, font, blur, noise) differs from the renderer's. How much render reward does the *perfect* SVG get on each split? This is the realistic upper bound for later comparisons."),
    code(r'''ceil = []
for s in ["test_easy", "test_hard", "test_ood_style", "test_ood_family"]:
    v = [score(r["svg"], Image.open(r["image_abspath"]), r["svg"], r["mm_per_unit"]) for r in splits[s][:40]]
    ceil.append(dict(split=s, render=float(np.mean([x.parts["render"] for x in v])), total=float(np.mean([x.total for x in v]))))
print(md_table(ceil, fmt="{:.3f}"))
log.save_json("ceiling.json", ceil)'''),
    md("## 4. The render reward on real figures\nNo ground-truth SVG is needed. An empty SVG must score 0, and a crude trace should score above it: this is what lets notebook 04 run render-reward RL on real ADA figures too."),
    code(r'''from d2u.rewards import score
from d2u import real as realmod
from d2u.train import _img
rows_real = []
for s in ["real_ada", "real_bca"]:
    for r in splits.get(s, [])[:6]:
        im = _img(r)
        e = score("<svg viewBox='0 0 512 512'></svg>", im, None, None, "render")
        # a crude 'trace': one outline rectangle around the ink bounding box
        import numpy as np
        a = np.asarray(im) < 160; ys, xs = np.where(a)
        box = f"<svg viewBox='0 0 512 512'><rect class='outline' x='{xs.min()}' y='{ys.min()}' width='{xs.max()-xs.min()}' height='{ys.max()-ys.min()}'/></svg>"
        t = score(box, im, None, None, "render")
        rows_real.append(dict(figure=r["id"], empty=e.total, bbox_trace=t.total, bbox_render=t.parts["render"]))
print(md_table(rows_real, fmt="{:.3f}"))
assert all(r["empty"] == 0 for r in rows_real)'''),
    code(r'''log.write_report("Reward sanity checks", [
    ("Perturbation matrix (mean over 20 easy + 30 hard test figures). Reward = valid x render; other columns are diagnostics", md_table(table, ["case", "valid", "render", "dimcons", "value", "bind"], fmt="{:.2f}")
        + "\n\n![heatmap](figures/perturbation_heatmap.png)"),
    ("Example panels", "![cases](figures/cases.png)"),
    ("GT ceiling per split", md_table(ceil, fmt="{:.3f}")),
    ("Render reward on real figures", md_table(rows_real, fmt="{:.3f}")),
])
print(open(log.dir / "REPORT.md").read()[:1500])'''),
]

# ---------------------------------------------------------------------------
NB03 = [
    md("""
# 03 · Zero-shot baseline and SFT warm-up
{badge}

**Runtime:** A100 ≈ 40–60 min (L4 ≈ 2×). **Produces:** `WORK/runs/base/`, `WORK/runs/sft/adapter/`.

1. **Base model, zero-shot.** Direct QA on the test splits (the transfer metric we want to improve) and image→SVG on a
   few figures (it does not know our schema, so `format` is ~0: this is why a warm-up is needed).
2. **SFT warm-up** (LoRA on the language model, vision tower frozen) teaches the output format on synthetic pairs.
   The SFT checkpoint is the common starting point of every RL run in notebook 04, so all comparisons there are matched.
""".replace("{badge}", colab_badge("03_baseline_and_sft.ipynb"))),
    code(SETUP),
    code(GPU),
    code(LOAD_DATA),
    code(r'''#@title Settings
from d2u import vlm, train, viz
from d2u.logger import RunLogger, md_table
import json, numpy as np, matplotlib.pyplot as plt
from PIL import Image
N_EVAL_QA = 60 if not SMOKE else 2       # figures per test split for QA (3-4 questions each)
N_EVAL_SVG = 16 if not SMOKE else 2
SFT_CFG = train.SFTConfig(steps=400, batch_size=4, grad_accum=2, lr=2e-4)
if SMOKE:
    SFT_CFG = train.SFTConfig(steps=2, batch_size=2, grad_accum=1, max_target_tokens=64, log_every=1)
MAXTOK = 1200 if not SMOKE else 24
TEST = [s for s in ["test_easy", "test_hard", "test_ood_style", "test_ood_family", "real_ada", "real_bca"] if s in splits]'''),
    md("## 1. Zero-shot base model"),
    code(r'''model, proc = vlm.load(MODEL_ID, dtype=DTYPE)          # fresh LoRA (B=0) == base model
base = RunLogger(f"{RUNS}/base", dict(model=MODEL_ID))
qa_base = {s: train.eval_qa(model, proc, splits[s][:N_EVAL_QA]) for s in TEST}
svg_base = train.eval_svg(model, proc, splits["test_hard"][:N_EVAL_SVG], max_new_tokens=MAXTOK)
base.save_json("eval_qa.json", qa_base); base.save_json("eval_svg_test_hard.json", svg_base)
for s in TEST:
    print(s, {k: round(v, 3) for k, v in train.summarize_qa(qa_base[s]).items()})
print("SVG:", {k: round(v, 3) for k, v in train.summarize_svg(svg_base).items()})'''),
    code(r'''# What does the base model actually write? (first two figures)
for row in svg_base[:2]:
    print("=" * 80, "\n", row["id"], "| error:", row["error"], "\n", row["completion"][:800])
wrong = [r for r in qa_base[TEST[-1]] if not r["correct"]][:8]
print("\nSome wrong QA answers:"); [print(f' {r["id"]:18s} gold={r["gold"]!s:6s} said={r["answer"]!r}  | {r["q"][:70]}') for r in wrong]'''),
    md("## 2. SFT warm-up on image → D2U-SVG"),
    code(r'''sft_log = RunLogger(f"{RUNS}/sft", dict(model=MODEL_ID, sft=SFT_CFG.__dict__))
model = train.sft(model, proc, splits["train"], SFT_CFG, sft_log)
model.save_pretrained(f"{RUNS}/sft/adapter")
m = sft_log.metrics()
plt.figure(figsize=(6, 3)); plt.plot([r["step"] for r in m], [r["sft/loss"] for r in m]); plt.yscale("log")
plt.title("SFT loss"); plt.xlabel("step"); viz.save(plt.gcf(), sft_log.dir / "figures/sft_loss.png"); plt.show()'''),
    code(r'''svg_sft = train.eval_svg(model, proc, splits["val"][:N_EVAL_SVG], max_new_tokens=MAXTOK)
sft_log.save_json("eval_svg_val.json", svg_sft)
print("SVG after SFT (val):", {k: round(v, 3) for k, v in train.summarize_svg(svg_sft).items()})
recs = {r["id"]: r for r in splits["val"]}
fig, axes = plt.subplots(3, 4, figsize=(16, 13))
for row, res in zip(axes, svg_sft[:3]):
    r = recs[res["id"]]
    from d2u.rewards import score
    viz.case_panel(Image.open(r["image_abspath"]), res["completion"], r["svg"],
                   score(res["completion"], Image.open(r["image_abspath"]), r["svg"], r["mm_per_unit"]), title=r["id"], ax_row=row)
plt.tight_layout(); viz.save(fig, sft_log.dir / "figures/sft_examples.png"); plt.show()'''),
    code(r'''sft_log.write_report("SFT warm-up", [
    ("Base model zero-shot QA", md_table([dict(split=s, **train.summarize_qa(qa_base[s])) for s in TEST], fmt="{:.3f}")),
    ("Base model zero-shot SVG (test_hard)", md_table([train.summarize_svg(svg_base)])),
    ("SFT", "![loss](figures/sft_loss.png)\n\n" + md_table([train.summarize_svg(svg_sft)]) + "\n\n![examples](figures/sft_examples.png)"),
])
print("report:", sft_log.dir / "REPORT.md")'''),
]

# ---------------------------------------------------------------------------
NB04 = [
    md("""
# 04 · Closing the drawing-SVG gap with RL (GRPO, render reward)
{badge}

**Runtime:** A100 ≈ 2–3 h for 100 steps (generation dominates). **Produces:** `WORK/runs/<EXPERIMENT>/`.

All runs start from the same SFT adapter (notebook 03). Pick one `EXPERIMENT` per run; the first three are the
decisive comparison, the last two are extensions:

| EXPERIMENT | what is optimised | role |
|---|---|---|
| `grpo_render` | image→SVG, reward = render overlap with the input drawing | **main hypothesis** |
| `sft_more` | more SFT steps on the same images, same number of updates | control: is it just more training? |
| `grpo_qa` | direct QA answers on the same images, reward = correct / incorrect | control: answer-reward RL (MechVQA-style) |
| `grpo_render_real` | as `grpo_render`, plus unlabelled real ADA figures (QA figures held out) | does the gap-closing signal on real drawings help real QA? |
| `grpo_render_dimcons` | render 0.7 + dimension consistency 0.3 | ablation: light auxiliary term |

Loss: on-policy REINFORCE with group-relative advantages (GRPO; one update per batch so the PPO ratio is 1).
Every `sample_every` steps the current group is saved as overlay panels so you can *see* the gap closing.
The logged `dimcons` / `value` / `bind` curves are diagnostics only: do numbers and bindings improve as a side effect?
""".replace("{badge}", colab_badge("04_grpo.ipynb"))),
    code(SETUP),
    code(GPU),
    code(LOAD_DATA),
    code(r'''#@title Experiment
EXPERIMENT = "grpo_render"   #@param ["grpo_render", "sft_more", "grpo_qa", "grpo_render_real", "grpo_render_dimcons"]
from d2u import vlm, train, viz
from d2u.logger import RunLogger, md_table
from d2u.rewards import DEFAULT_WEIGHTS
import matplotlib.pyplot as plt, json
from PIL import Image
CFG = train.GRPOConfig(steps=100, prompts_per_step=2, group_size=8, temperature=1.0, max_new_tokens=1200,
                       lr=3e-5, beta=0.0, micro_batch=4, sample_every=10,
                       reward="render+dimcons" if EXPERIMENT == "grpo_render_dimcons" else "render")
TRAIN = splits["train"]
if EXPERIMENT == "grpo_render_real":
    pool = synth.load_split(f"{DATA}/real_ada_pool")
    TRAIN = TRAIN + pool * 4        # ~1/6 of prompts are real figures
    print("real ADA figures in the RL pool:", len(pool))
if SMOKE:
    CFG = train.GRPOConfig(steps=2, prompts_per_step=1, group_size=4, max_new_tokens=24, micro_batch=2, sample_every=1, reward=CFG.reward)
print(EXPERIMENT, CFG)
print("reward weights:", DEFAULT_WEIGHTS.get(CFG.reward, CFG.reward))'''),
    code(r'''model, proc = vlm.load(MODEL_ID, dtype=DTYPE, adapter_path=f"{RUNS}/sft/adapter")
log = RunLogger(f"{RUNS}/{EXPERIMENT}", dict(model=MODEL_ID, experiment=EXPERIMENT, grpo=CFG.__dict__))

def on_samples(step, rec, img, texts, results):
    """Save the whole group for this step: overlays sorted by reward + raw completions."""
    d = log.sample_dir(step)
    order = sorted(range(len(texts)), key=lambda i: -results[i].total)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12.5))
    for row, i in zip(axes, [order[0], order[len(order) // 2], order[-1]]):
        viz.case_panel(img, texts[i], rec.get("svg"), results[i], title=f"{rec['id']}  sample {i}", ax_row=row)
    plt.tight_layout(); fig.savefig(d / "best_median_worst.png", dpi=70); plt.close(fig)
    json.dump([dict(i=i, reward=results[i].total, parts=results[i].parts, error=results[i].error, completion=texts[i])
               for i in order], open(d / "group.json", "w"), indent=1)'''),
    code(r'''if EXPERIMENT == "sft_more":
    # compute-matched no-RL control: same number of model updates on the same images
    model = train.sft(model, proc, splits["train"], train.SFTConfig(steps=CFG.steps, batch_size=4, grad_accum=2, lr=2e-5), log)
elif EXPERIMENT == "grpo_qa":
    model = train.grpo(model, proc, splits["train"], CFG, log, task="qa")
else:
    model = train.grpo(model, proc, TRAIN, CFG, log, task="svg", on_samples=on_samples,
                       val_recs=splits["val"])
model.save_pretrained(f"{RUNS}/{EXPERIMENT}/adapter")
print("saved", f"{RUNS}/{EXPERIMENT}/adapter")'''),
    md("## Training curves\nPanel 1: training reward per step. It is noisy because each step draws only 2 images, so it mostly tracks *which* images were drawn. Panel 2: valid SVG rate, groups with no signal, truncated completions, within-group reward spread (the real learning signal). Panel 3: completion length (watch for length hacking). Panel 4: **greedy render reward on a fixed set of 8 val images**, every 20 steps. This is the curve that says whether the policy improves."),
    code(r'''fig = viz.training_curves(log.dir / "metrics.jsonl", smooth=5)
if fig is not None:
    viz.save(fig, log.dir / "figures/curves.png"); plt.show()'''),
    code(r'''# Latest saved group (best / median / worst sample)
import glob
last = sorted(glob.glob(str(log.dir / "samples/step_*")))
if last:
    plt.figure(figsize=(16, 12.5)); plt.imshow(Image.open(f"{last[-1]}/best_median_worst.png")); plt.axis("off"); plt.show()'''),
    code(r'''m = [r for r in log.metrics() if "reward/total" in r]
rows = [dict(step=r["step"], **{k.split("/")[-1]: r[k] for k in r if k.startswith("reward/")}, valid=r.get("valid_rate"),
             tokens=r.get("completion_len")) for r in m[:: max(1, len(m) // 10)]]
log.write_report(f"Run {EXPERIMENT}", [
    ("Config", "```json\n" + json.dumps(CFG.__dict__, indent=1, default=str) + "\n```"),
    ("Curves", "![curves](figures/curves.png)"),
    ("Metrics (every ~10 % of training)", md_table(rows, fmt="{:.3f}") if rows else "_(no RL metrics: sft_more run)_"),
    ("Samples", "See `samples/step_XXXXX/best_median_worst.png` and `group.json`."),
])
print("report:", log.dir / "REPORT.md")'''),
]

# ---------------------------------------------------------------------------
NB05 = [
    md("""
# 05 · Transfer: does drawing better make the model *read* drawings better?
{badge}

**Runtime:** A100 ≈ 15 min per checkpoint. **Produces:** `WORK/runs/eval/` with `RESULTS.md`, plots and per-item JSON.

The proxy task is not the goal. Here every checkpoint answers the QA items **directly from the image, without drawing
an SVG first**. The hypothesis holds if `grpo_render` beats `sft_more` (same images, same number of updates, no RL)
and holds up against `grpo_qa` (RL on the answers themselves), especially on the OOD style, the unseen alcove family
and the **real ADA and BCA figures**, which no QA-trained checkpoint has seen. `grpo_render_real` checks whether
closing the gap on real drawings helps more.

Per-item results are cached, so re-running only evaluates new checkpoints.
""".replace("{badge}", colab_badge("05_transfer_eval.ipynb"))),
    code(SETUP),
    code(GPU),
    code(LOAD_DATA),
    code(r'''from d2u import vlm, train, viz, stats
from d2u.rewards import score
from d2u.logger import RunLogger, md_table
import json, gc, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
TEST = [s for s in ["test_easy", "test_hard", "test_ood_style", "test_ood_family", "real_ada", "real_bca"] if s in splits]
N_QA = 60 if not SMOKE else 2
N_SVG = 24 if not SMOKE else 2
MAXTOK = 1200 if not SMOKE else 24
TRAIN_MODE = globals().get("TRAIN_MODE", "lora_lm")
CKPTS = {"base": None}
for name in ["sft", "sft_more", "grpo_qa", "grpo_render", "grpo_render_real", "grpo_render_dimcons"]:
    if Path(f"{RUNS}/{name}/adapter").exists():
        CKPTS[name] = f"{RUNS}/{name}/adapter"
print("checkpoints:", list(CKPTS))
ev = RunLogger(f"{RUNS}/eval_vllm" if vlm._ENGINE is not None else f"{RUNS}/eval")   # caches are per generation backend
from d2u import general
try:   # forgetting check on general VQA (downloaded once from the HF Hub)
    MME = general.build_mme_subset(f"{DATA}/general_mme", per_category=10 if not SMOKE else 1)[: (None if not SMOKE else 2)]
except Exception as e:
    print("MME forgetting check skipped:", repr(e)); MME = []'''),
    code(r'''def run_or_load(name, path):
    f = ev.dir / f"{name}.json"
    if f.exists():
        return json.load(open(f))
    if path is None:   # fresh LoRA with B = 0 == the base model
        model, proc = vlm.load(MODEL_ID, dtype=DTYPE, train_mode="lora_lm")
    else:
        model, proc = vlm.load_ckpt(MODEL_ID, path, TRAIN_MODE, dtype=DTYPE)
    out = dict(mme=general.eval_mme(model, proc, MME) if MME else None,qa={s: train.eval_qa(model, proc, splits[s][:N_QA]) for s in TEST},
               svg=train.eval_svg(model, proc, splits["test_hard"][:N_SVG], max_new_tokens=MAXTOK),
               svg_real=train.eval_svg(model, proc, splits["real_ada"][:N_SVG], max_new_tokens=MAXTOK, weights="render"))
    json.dump(out, open(f, "w"))
    del model; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return out

R = {n: run_or_load(n, p) for n, p in CKPTS.items()}'''),
    md("## 1. QA accuracy per split and question type"),
    code(r'''rows = []
for s in TEST:
    res = {n: train.summarize_qa(R[n]["qa"][s]) for n in R}
    fig = viz.qa_bars(res, title=f"direct QA accuracy, {s}")
    viz.save(fig, ev.dir / f"figures/qa_{s}.png"); plt.show()
    for n in R:
        m, lo, hi = stats.bootstrap_ci([r["correct"] for r in R[n]["qa"][s]])
        rows.append(dict(split=s, model=n, acc=m, ci95=f"[{lo:.2f}, {hi:.2f}]", **{k: v for k, v in res[n].items() if k != "ALL"}))
print(md_table(rows, fmt="{:.3f}"))'''),
    md("### Real ADA figures by reading skill\nTags come from the hand-written QA (datum, multi-panel, conditional, variable, counting, ...)."),
    code(r'''if "real_ada" in TEST:
    tag_res = {}
    for n in R:
        g = {}
        for r in R[n]["qa"]["real_ada"]:
            for t in (r.get("tags") or "untagged").split(","):
                g.setdefault(t, []).append(r["correct"])
        tag_res[n] = {t: float(np.mean(v)) for t, v in g.items()}
    fig = viz.qa_bars(tag_res, title="real ADA figures: accuracy by reading skill")
    viz.save(fig, ev.dir / "figures/qa_real_ada_tags.png"); plt.show()'''),
    md("## 2. Paired comparisons against the SFT starting point\nSame items for both models; McNemar's exact test on per-item correctness."),
    code(r'''comp = []
ref = "sft" if "sft" in R else "base"
for s in TEST:
    a = [r["correct"] for r in R[ref]["qa"][s]]
    for n in R:
        if n == ref:
            continue
        b = [r["correct"] for r in R[n]["qa"][s]]
        d, lo, hi = stats.paired_diff_ci(a, b)
        comp.append(dict(split=s, model=n, vs=ref, delta=d, ci95=f"[{lo:+.2f}, {hi:+.2f}]", p_mcnemar=stats.mcnemar_p(a, b)))
print(md_table(comp, fmt="{:.3f}"))'''),
    md("## Decisive comparison: `grpo_render` against the two controls\nPositive delta = render-reward RL answers more QA items correctly than the control on the same items."),
    code(r'''head = []
for ctrl in ["sft_more", "grpo_qa"]:
    if "grpo_render" not in R or ctrl not in R:
        continue
    for s in TEST:
        a = [r["correct"] for r in R[ctrl]["qa"][s]]; b = [r["correct"] for r in R["grpo_render"]["qa"][s]]
        d, lo, hi = stats.paired_diff_ci(a, b)
        head.append(dict(split=s, control=ctrl, acc_control=float(np.mean(a)), acc_grpo_render=float(np.mean(b)),
                         delta=d, ci95=f"[{lo:+.2f}, {hi:+.2f}]", p_mcnemar=stats.mcnemar_p(a, b), n=len(a)))
print(md_table(head, fmt="{:.3f}") if head else "run grpo_render, sft_more and grpo_qa first")'''),
    md("## 3. Did the gap actually close? (image → SVG on test_hard, and on real ADA figures)\n`render` is the trained quantity; `dimcons` / `value` / `bind` show whether numbers and bindings improved as a side effect."),
    code(r'''svg_rows = [dict(model=n, **train.summarize_svg(R[n]["svg"])) for n in R]
real_rows = [dict(model=n, **{k: v for k, v in train.summarize_svg(R[n].get("svg_real", [])).items() if k in ("total", "format", "render", "dimcons")}) for n in R]
print("real ADA figures (label-free):"); print(md_table(real_rows, fmt="{:.3f}"))
print(md_table(svg_rows, fmt="{:.3f}"))
parts = ["format", "render", "dimcons", "value", "bind", "total"]
x = np.arange(len(parts)); w = 0.8 / len(svg_rows)
fig, ax = plt.subplots(figsize=(11, 3.8))
for i, r in enumerate(svg_rows):
    ax.bar(x + i * w - 0.4 + w / 2, [r[p] for p in parts], w, label=r["model"])
ax.set_xticks(x, parts); ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.set_title("SVG reward components, test_hard")
viz.save(fig, ev.dir / "figures/svg_components.png"); plt.show()'''),
    md("## 4. Before / after on the same figures"),
    code(r'''recs = {r["id"]: r for r in splits["test_hard"]}
show = [m for m in ["base", "sft", "sft_more", "grpo_render"] if m in R]
for k in range(min(2, N_SVG)):
    rid = R[show[0]]["svg"][k]["id"]; r = recs[rid]; img = Image.open(r["image_abspath"])
    fig, axes = plt.subplots(len(show), 4, figsize=(16, 4.3 * len(show)))
    axes = np.atleast_2d(axes)
    for row, n in zip(axes, show):
        c = R[n]["svg"][k]["completion"]
        viz.case_panel(img, c, r["svg"], score(c, img, r["svg"], r["mm_per_unit"]), title=f"{n} | {rid}", ax_row=row)
    plt.tight_layout(); viz.save(fig, ev.dir / f"figures/before_after_{k}.png"); plt.show()'''),
    code(r'''ev.write_report("Draw to Understand: PoC results", [
    ("Checkpoints", f"train mode `{TRAIN_MODE}`: " + ", ".join(f"`{n}`" for n in R)),
    ("Forgetting check: general VQA (MME subset, yes/no accuracy)",
     md_table([dict(model=n, acc=R[n]["mme"]["acc"], n=R[n]["mme"]["n"]) for n in R if R[n].get("mme")], fmt="{:.3f}")
     if any(R[n].get("mme") for n in R) else "_(not run)_"),
    ("Direct QA accuracy (transfer)", md_table(rows, fmt="{:.3f}") + "\n\n" + "\n".join(f"![qa {s}](figures/qa_{s}.png)" for s in TEST)),
    ("Decisive comparison: grpo_render vs controls", md_table(head, fmt="{:.3f}") if head else "_(missing runs)_"),
    (f"Paired differences vs `{ref}`", md_table(comp, fmt="{:.3f}")),
    ("Proxy task (SVG) quality, test_hard", md_table(svg_rows, fmt="{:.3f}") + "\n\n![svg](figures/svg_components.png)"),
    ("Proxy task on real ADA figures (render reward)", md_table(real_rows, fmt="{:.3f}")),
    ("Real ADA by reading skill", "![tags](figures/qa_real_ada_tags.png)"),
    ("Before / after", "\n".join(f"![ba](figures/before_after_{k}.png)" for k in range(min(2, N_SVG)))),
])
print(open(ev.dir / "REPORT.md").read())'''),
    md("""
### Sharing results with Claude
Upload `WORK/runs/eval/REPORT.md` (+ the `figures/` folder) and, for training dynamics,
`WORK/runs/<EXPERIMENT>/REPORT.md` and `metrics.jsonl`. They are plain text/PNG on purpose.
"""),
]


# ---------------------------------------------------------------------------
# 00: everything in one notebook (same code as 01, 03, 04, 05; resumable)
# ---------------------------------------------------------------------------
NB00 = [
    md("""
# 00 · Run everything (one notebook)
{badge}

Runs the whole PoC top to bottom: data → SFT warm-up → RL experiments → transfer evaluation.
The separate notebooks 01–05 contain the same steps with more explanation and plots.

* **Runtime:** L4 (24 GB) or A100. Rollouts and evaluation use **vLLM** (`USE_VLLM`, much faster than
  `model.generate`); set it to False to fall back to plain transformers generation.
* **What is trained** (`TRAIN_MODE`): `lora_lm` LoRA on the language model (default), `lora_lm_vis` LoRA on the
  language model + vision encoder + merger, `full` all weights (8-bit AdamW, low LR). Each mode writes to its own
  folder (`runs/`, `runs_lora_lm_vis/`, `runs_full/`), everything else is identical.
* **Resumable:** every stage saves to Google Drive and is skipped when its output already exists, so after a
  disconnect just run all cells again (Runtime → Run all).
* **Outputs:** `MyDrive/draw-to-understand/runs/eval/REPORT.md` is the summary to read (and to share).
""".replace("{badge}", colab_badge("00_run_all.ipynb"))),
    code(r'''#@title Plan (run first: the setup cell reads USE_VLLM)
import os
SMOKE = os.environ.get("D2U_SMOKE") == "1"
QUICK = False   #@param {type:"boolean"}
TRAIN_MODE = "lora_lm"   #@param ["lora_lm", "lora_lm_vis", "full"]
USE_VLLM = True   #@param {type:"boolean"}
VLLM_GB = 9.0     # GPU memory for vLLM (weights + KV cache); the rest is for training. Same on L4 and A100.
EXPERIMENTS = ["grpo_render", "sft_more", "grpo_qa"]   # decisive comparison; add "grpo_render_real", "grpo_render_dimcons" if time allows
SFT_STEPS = 120 if QUICK else 400
RL_STEPS = 20 if QUICK else 100
if SMOKE:
    SFT_STEPS, RL_STEPS = 2, 2
# learning rates per mode: (SFT warm-up, RL, sft_more control)
LR = {"lora_lm": (2e-4, 3e-5, 2e-5), "lora_lm_vis": (2e-4, 3e-5, 2e-5), "full": (1e-5, 1e-6, 1e-6)}[TRAIN_MODE]
print(dict(QUICK=QUICK, TRAIN_MODE=TRAIN_MODE, USE_VLLM=USE_VLLM, EXPERIMENTS=EXPERIMENTS,
           SFT_STEPS=SFT_STEPS, RL_STEPS=RL_STEPS, LR=LR))'''),
    code(SETUP),
    code(GPU),
    code(r'''#@title Output folder per train mode + vLLM engine (start before any model is loaded)
from d2u import vlm
if TRAIN_MODE != "lora_lm":
    RUNS = f"{WORK}/runs_{TRAIN_MODE}"
os.makedirs(RUNS, exist_ok=True)
print("runs ->", RUNS)
if USE_VLLM and torch.cuda.is_available() and not SMOKE and vlm._ENGINE is None:
    vlm.start_vllm(MODEL_ID, gpu_gb=VLLM_GB)
# micro-batch for the backward pass only (same gradients, less memory)
MICRO = 2 if (TRAIN_MODE == "full" and torch.cuda.is_available()
              and torch.cuda.get_device_properties(0).total_memory < 40 * 2**30) else 4'''),
    md("## Stage 1 · Data (CPU part, ~3 min; skipped if already built)"),
    code(r'''if not os.path.exists(f"{DATA}/test_ood_family/data.jsonl"):
    print("building data ...")'''),
] 



def build_nb00():
    cells = NB00[:-1]                     # drop the placeholder data cell
    # data: reuse notebook 01's build cells, guarded so they run once
    guard = 'if not os.path.exists(f"{DATA}/real_ada_pool/data.jsonl"):\n'
    for c in (NB01[3], NB01[5]):          # synthetic splits, real figures
        body = "\n".join("    " + l for l in c.source.splitlines())
        cells.append(code(guard + body + '\nelse:\n    print("data already built")'))
    cells.append(code(LOAD_DATA))
    cells.append(md("## Stage 2 · SFT warm-up (skipped if `runs/sft/adapter` exists)"))
    cells.append(code(r"""from d2u import vlm, train, viz, stats
from d2u.logger import RunLogger, md_table
import json, gc, numpy as np, matplotlib.pyplot as plt
from PIL import Image

def free(m):
    del m; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

if not os.path.exists(f"{RUNS}/sft/adapter"):
    cfg = train.SFTConfig(steps=SFT_STEPS, batch_size=4, grad_accum=2, lr=LR[0])
    if SMOKE: cfg = train.SFTConfig(steps=2, batch_size=2, grad_accum=1, max_target_tokens=64, log_every=1)
    if TRAIN_MODE == "full": cfg.batch_size, cfg.grad_accum = 2, 4     # same 8 images per update, less memory
    model, proc = vlm.load(MODEL_ID, dtype=DTYPE, train_mode=TRAIN_MODE)
    model = train.sft(model, proc, splits["train"], cfg, RunLogger(f"{RUNS}/sft", dict(model=MODEL_ID, train_mode=TRAIN_MODE, sft=cfg.__dict__)))
    vlm.save_ckpt(model, proc, f"{RUNS}/sft/adapter"); free(model)
else:
    print("SFT adapter found, skipping")"""))
    cells.append(md("## Stage 3 · RL experiments (each skipped if its adapter exists)\nOverlay panels of the current group are saved every 10 steps to `runs/<experiment>/samples/`."))
    cells.append(code(r"""def run_experiment(EXPERIMENT):
    out = f"{RUNS}/{EXPERIMENT}"
    if os.path.exists(f"{out}/adapter"):
        print(EXPERIMENT, "done, skipping"); return
    CFG = train.GRPOConfig(steps=RL_STEPS, prompts_per_step=2, group_size=8, temperature=1.0, max_new_tokens=1200,
                           lr=LR[1], micro_batch=MICRO, sample_every=10,
                           reward="render+dimcons" if EXPERIMENT == "grpo_render_dimcons" else "render")
    if SMOKE:
        CFG = train.GRPOConfig(steps=2, prompts_per_step=1, group_size=4, max_new_tokens=24, micro_batch=2, sample_every=1, reward=CFG.reward)
    TRAIN = splits["train"]
    if EXPERIMENT == "grpo_render_real":
        TRAIN = TRAIN + synth.load_split(f"{DATA}/real_ada_pool") * 4
    model, proc = vlm.load_ckpt(MODEL_ID, f"{RUNS}/sft/adapter", TRAIN_MODE, dtype=DTYPE)
    log = RunLogger(out, dict(model=MODEL_ID, experiment=EXPERIMENT, train_mode=TRAIN_MODE, use_vllm=vlm._ENGINE is not None,
                              grpo=CFG.__dict__))

    def on_samples(step, rec, img, texts, results):
        d = log.sample_dir(step)
        order = sorted(range(len(texts)), key=lambda i: -results[i].total)
        fig, axes = plt.subplots(3, 4, figsize=(16, 12.5))
        for row, i in zip(axes, [order[0], order[len(order) // 2], order[-1]]):
            viz.case_panel(img, texts[i], rec.get("svg"), results[i], title=f"{rec['id']}  sample {i}", ax_row=row)
        plt.tight_layout(); fig.savefig(d / "best_median_worst.png", dpi=70); plt.close(fig)
        json.dump([dict(i=i, reward=results[i].total, parts=results[i].parts, error=results[i].error, completion=texts[i])
                   for i in order], open(d / "group.json", "w"), indent=1)

    print("=" * 30, EXPERIMENT, CFG)
    if EXPERIMENT == "sft_more":
        c = train.SFTConfig(steps=CFG.steps, batch_size=4, grad_accum=2, lr=LR[2])
        if TRAIN_MODE == "full": c.batch_size, c.grad_accum = 2, 4
        model = train.sft(model, proc, splits["train"], c, log)
    elif EXPERIMENT == "grpo_qa":
        model = train.grpo(model, proc, splits["train"], CFG, log, task="qa")
    else:
        model = train.grpo(model, proc, TRAIN, CFG, log, task="svg", on_samples=on_samples,
                       val_recs=splits["val"])
        fig = viz.training_curves(log.dir / "metrics.jsonl", smooth=5)
        if fig is not None:
            viz.save(fig, log.dir / "figures/curves.png"); plt.show()
    vlm.save_ckpt(model, proc, f"{out}/adapter"); free(model)

for e in EXPERIMENTS:
    run_experiment(e)"""))
    cells.append(md("## Stage 4 · Transfer evaluation (cached per checkpoint)"))
    ev = [c for c in NB05[4:]]
    cells.append(ev[0])
    cells.append(code('if QUICK and not SMOKE:\n    N_QA, N_SVG = 20, 8\nprint("N_QA", N_QA, "N_SVG", N_SVG)'))
    cells += ev[1:]
    return cells


NB06 = [
    md(colab_badge("06_diagnostic_caltrans.ipynb") + """
# 06 · Do VLMs really fail on dense regulatory drawings? (diagnostic)

Building-code figures (ADA, BCA) are small and clean. **Standard plans** are also regulatory documents, but a single
sheet carries many views, section markers, rebar callouts, legend symbols and lookup tables. This notebook asks
hand-checked questions about 6 sheets of the **Caltrans 2023 Revised Standard Plans** (vector PDF) and, for every
question, changes one thing at a time to find *why* a model fails:

| condition | what the model gets | a failure here means |
|---|---|---|
| `full` | the whole sheet, ~1 MP | baseline |
| `hires` | the whole sheet, ~3 MP | not fixed by resolution |
| `crop` | only the region that holds the answer | not a search/attention problem |
| `ocr` | whole sheet + every word with its position (from the PDF text layer = perfect OCR) | not a reading problem |
| `cf` | one number of the evidence replaced **in the PDF**, sheet re-rendered | the model answers from priors, not from the drawing |
| `text` | no image | (control) the question is not guessable |

Levels: **L0** read the boxed text · **L1** count views/elements · **L2** bind a value or symbol to the thing it
belongs to · **L3** cross-view references and table lookups (incl. a note that changes the lookup).
The real ADA figure QA from notebook 01 runs alongside as the *simple figure* reference.

Runs on CPU (slow, ~1 h per 2B model) or any GPU. Use a **separate** Colab runtime from training runs."""),
    code(SETUP),
    code(r"""#@title Models and conditions
import torch
GPU = torch.cuda.is_available()
# 2B models run on CPU too (~1 h each); the 8-9B models need a GPU (L4 24 GB is enough in bf16).
MODELS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3-VL-2B-Instruct"] + (["Qwen/Qwen3.5-9B", "Qwen/Qwen3-VL-8B-Instruct"] if GPU else [])
CONDS = ("full", "text", "crop", "cf", "hires", "ocr")
RUN_OPEN = True
RUN_FRONTIER = False       # paid: needs Colab secret OPENROUTER_API_KEY; ask before enabling
FRONTIER = "auto"          # "auto" = newest flagship vision model of OpenAI, Google, Anthropic (printed below), or a list of ids
BUDGET_USD = 60.0          # hard stop for all frontier calls together (OpenRouter-reported cost)
OUT = f"{WORK}/diag"; os.makedirs(OUT, exist_ok=True)
DEVICE_MAP = "auto" if GPU else "cpu"
print(DEVICE_MAP, MODELS)"""),
    code(r"""#@title Sheets and questions
import json, pandas as pd, pymupdf as fitz
from d2u import diag
pdf = diag.fetch_pdf(f"{WORK}/sources")          # 30 MB, downloaded once from dot.ca.gov
doc = fitz.open(pdf)
items = diag.load_items(f"{CODE}/data/diag/caltrans_items.json")
if SMOKE: items = items[:3]
pd.set_option("display.max_colwidth", 90)
pd.DataFrame([dict(id=i.id, plan=i.plan, level=i.level, q=i.q, a=i.a, cf=(i.cf or {}).get("a", "")) for i in items])"""),
    code(r"""#@title What the model sees: one question under four conditions
import matplotlib.pyplot as plt
it = next(i for i in items if i.cf) if any(i.cf for i in items) else items[0]
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for a, c in zip(ax, ["full", "crop", "cf"]):
    b = diag.build_input(doc, it, c)
    if b: a.imshow(b[0]); a.set_title(f"{c}: gold = {b[2]}")
    a.axis("off")
print(it.q); plt.show()"""),
    code(r"""#@title Run the open models (resumable: rows already in diag/*.jsonl are skipped)
if RUN_OPEN:
    for m in MODELS:
        r = diag.HFRunner(m, device_map=DEVICE_MAP)
        diag.run(r, doc, items, conds=CONDS, out_path=f"{OUT}/caltrans.jsonl")
        diag.run_ada(r, f"{CODE}/data/real/ada_qa.json", f"{CODE}/data/real/ada", out_path=f"{OUT}/ada.jsonl")
        del r; torch.cuda.empty_cache() if GPU else None"""),
    code(r"""#@title (optional, paid) frontier models via OpenRouter
# Listing models is free. Each frontier model costs roughly $5-20 for all questions (reasoning tokens dominate);
# the runner stops at BUDGET_USD. Rows are saved as they come, so a rerun only pays for missing ones.
or_models = diag.openrouter_models()
FRONT = diag.pick_flagships(or_models) if FRONTIER == "auto" else FRONTIER
display(or_models[or_models.id.isin(FRONT)])
if RUN_FRONTIER:
    from google.colab import userdata
    key = None
    for name in ("OPENROUTER_API_KEY", "OPENROUTER", "OPENROUTER_KEY"):
        try: key = key or userdata.get(name)
        except Exception: pass
    assert key, "add an OpenRouter key as a Colab secret (key icon) and give this notebook access"
    try:
        for m in FRONT:
            r = diag.OpenRouterRunner(m, key, budget_usd=BUDGET_USD)
            diag.run(r, doc, items, conds=CONDS, out_path=f"{OUT}/caltrans.jsonl")
            diag.run_ada(r, f"{CODE}/data/real/ada_qa.json", f"{CODE}/data/real/ada", out_path=f"{OUT}/ada.jsonl")
            print(f"after {m}: spent ${diag.OpenRouterRunner.spent:.2f}")
    except diag.BudgetExceeded as e:
        print("stopped:", e)"""),
    md("""## Results
Read the heatmap row by row. If `crop` and `ocr` stay red at L2/L3 while L0 is green, the model can *read* the
sheet but cannot *bind* what it reads: that is the gap the render-based RL in notebooks 03-05 targets.
`cf` lower than `full` means the model answers from memory of typical values instead of looking."""),
    code(r"""#@title Accuracy by level x condition
rows = [json.loads(l) for f in ["caltrans.jsonl", "ada.jsonl"] if os.path.exists(f"{OUT}/{f}") for l in open(f"{OUT}/{f}")]
display(diag.summary(rows))
fig = diag.plot_summary([r for r in rows if not r["level"].startswith("ADA")], "Caltrans standard plans")
fig.savefig(f"{OUT}/caltrans_heatmap.png", dpi=150); plt.show()"""),
    code(r"""#@title Failures to look at (full-sheet condition)
df = pd.DataFrame(rows)
bad = df[(df.cond == "full") & (~df.ok) & (~df.level.str.startswith("ADA"))][["model", "id", "level", "pred", "gold"]]
bad.sort_values(["id", "model"])"""),
    md("""## v2: five failure types where frontier models still fail
Batch 1 turned out easy for frontier models (GPT / Gemini / Claude about 1.0 on the full sheet). v2 (47 items, 8 sheets)
targets the failure types reported in recent benchmarks: hint-free whole-sheet **search**, **symbol_count**ing with no text
to lean on, **line_follow**ing (leaders, table arrows, pipe runs), **cross_view** (section cut / detail bubble <-> the view it
cuts), and **cross_sheet** references. Two new conditions test the "draw to understand" idea without any training:

* `struct`: the sheet image **plus** the vector primitives of the evidence region (lines, circles, words with coordinates)
  read from the PDF. Perception is handed over; if accuracy stays low, composing the primitives is the problem.
* `draw`: the model first redraws the relevant part as a small SVG, then answers. If this beats `full`, making structure
  explicit helps even before any RL."""),
    code(r"""#@title Run v2 (same runner; writes caltrans_v2.jsonl / caltrans_frontier_v2.jsonl)
V2 = True
FRONTIER = ["openai/gpt-6.2-astra", "google/gemini-4-neon", "anthropic/claude-fable-5.2"]   # same as batch 1
BUDGET_USD = 24.0
%run -i {CODE}/tools/run_diag_colab.py"""),
    code(r"""#@title v2 accuracy by failure type x condition
rows2 = [json.loads(l) for f in ["caltrans_v2.jsonl", "caltrans_frontier_v2.jsonl"] if os.path.exists(f"{OUT}/{f}") for l in open(f"{OUT}/{f}")]
d2 = pd.DataFrame(rows2)
display(d2.pivot_table(index=["model", "type"], columns="cond", values="ok", aggfunc="mean").round(2))
display(d2.pivot_table(index="model", columns="cond", values="ok", aggfunc="mean").round(2))"""),
    md("""## Size ladder: where do frontier models break?
Real drawing sets use 22x34 in (ANSI D) or larger sheets, but a model sees a fixed pixel budget. `m1`..`m4` place the
item's sheet in a 1x1 .. 4x4 set of other standard plan sheets and send the whole image at the same ~2.9 MP, telling
the model which tile to read. The median annotation height in the evidence region drops from ~11 px to ~2.7 px
(`diag.text_px`). Plot accuracy against annotation height per model."""),
    code(r"""#@title Run the size ladder (v1 + v2 items; writes caltrans_size.jsonl / caltrans_frontier_size.jsonl)
SIZE = True
BUDGET_USD = 60.0
%run -i {CODE}/tools/run_diag_colab.py"""),
]


NB07 = [
    md(colab_badge("07_frontier_ladders.ipynb") + """
# 07 · Frontier models only: size ladder and floor-plan counting ladder
API calls only (OpenRouter), so a **CPU runtime** is enough and it can run next to notebook 06 on a GPU.
Needs the Colab secret `OPENROUTER_API_KEY` (or `OPENROUTER`). Each run stops at `BUDGET_USD`.

* **Size ladder** (`SIZE=True`): v1 + v2 Caltrans items with the sheet as one tile of a 1x1 .. 4x4 sheet set at a fixed
  ~2.9 MP, i.e. annotations from ~11 px down to ~2.7 px high.
* **Floor-plan ladder** (`CC=True`): door / window counts on 56 CubiCasa5K plans, 3 to 30+ doors."""),
    code(SETUP),
    code(r"""#@title Size ladder (frontier)
BRANCH = "claude/project-thread-qtxo9q"   # the diagnostic code lives on this branch until it is merged
subprocess.run(["git", "-C", CODE, "fetch", "-q", "origin", BRANCH]); subprocess.run(["git", "-C", CODE, "checkout", "-q", "-f", "FETCH_HEAD"])
_ = [sys.modules.pop(k) for k in list(sys.modules) if k.startswith("d2u")]
RUN_OPEN, RUN_FRONTIER = False, True
FRONTIER = ["openai/gpt-6.2-astra", "google/gemini-4-neon", "anthropic/claude-fable-5.2"]
OUT = f"{WORK}/diag"
SIZE, CC, BUDGET_USD = True, False, 60.0
%run -i {CODE}/tools/run_diag_colab.py"""),
    code(r"""#@title Floor-plan counting ladder (frontier)
SIZE, CC, BUDGET_USD = False, True, 60.0
%run -i {CODE}/tools/run_diag_colab.py"""),
]


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}
    nbf.write(nb, NB / name)
    print("wrote", NB / name)


if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    write("00_run_all.ipynb", build_nb00())
    write("01_synthetic_data.ipynb", NB01)
    write("02_rewards_sanity.ipynb", NB02)
    write("03_baseline_and_sft.ipynb", NB03)
    write("04_grpo.ipynb", NB04)
    write("05_transfer_eval.ipynb", NB05)
    write("06_diagnostic_caltrans.ipynb", NB06)
    write("07_frontier_ladders.ipynb", NB07)
