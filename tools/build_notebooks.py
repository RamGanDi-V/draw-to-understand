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
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{CODE}/requirements.txt"], check=True)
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
splits = {s: synth.load_split(f"{DATA}/{s}") for s in ["train", "val", "test_id", "test_ood_style", "test_ood_family"]}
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
# 01 · Synthetic regulatory figures with exact ground truth
{badge}

**Runtime:** CPU, ~2 min. **Produces:** `WORK/data/<split>/` (PNG + `data.jsonl`) and `WORK/data/REPORT.md`.

Real building-code figures are few (ADA 2010: 134 raster figures; Singapore BCA Code on Accessibility: 81 vector figures)
and have no machine-readable ground truth. For the proxy task (image → semantic SVG) we therefore generate
ADA-style plan figures from a parametric model. Each sample carries

* the **input image** (what the model sees),
* the **ground-truth D2U-SVG** (geometry with semantic classes + dimensions with written value and the two points they measure),
* **QA items** used later as the *transfer* test (value reading, dimension binding, compliance judgement).

| family | rule | what makes it hard for MLLMs |
|---|---|---|
| `clear_floor` | ADA 305.3 | orientation (forward vs parallel approach) |
| `door` | ADA 404.2 | which span is the *clear* width; latch-side clearance |
| `toilet` | ADA 604.2 | centerline datum; sometimes dimensioned to the bowl **edge** → two-step reading |
| `ramp` | ADA 405.2 | slope from a RISE label + dimensioned run |
| `grab_bar` | ADA 604.5 | **held-out family** (only in `test_ood_family`) |

Values are sampled so that roughly half of the figures violate the rule: a model answering from its prior gets ≈50 %.
""".replace("{badge}", colab_badge("01_synthetic_data.ipynb"))),
    code(SETUP),
    md("## 1. Build the splits"),
    code(r'''from d2u import synth
N = dict(train=2000, val=32, test_id=120, test_ood_style=120, test_ood_family=60)
if SMOKE:
    N = {k: 8 for k in N}
SPECS = {   # split: (seed offset, families, OOD style?)
    "train":           (0,       None,               False),
    "val":             (500_000, synth.TRAIN_FAMILIES, False),
    "test_id":         (600_000, synth.TRAIN_FAMILIES, False),
    "test_ood_style":  (700_000, synth.TRAIN_FAMILIES, True),    # thicker lines, bigger font, blur, noise
    "test_ood_family": (800_000, synth.OOD_FAMILIES,   False),   # grab bars: never seen in training
}
for split, (seed0, fams, ood) in SPECS.items():
    recs = synth.build_split(f"{DATA}/{split}", N[split], seed0, families=fams, ood_style=ood,
                             nts_prob=0.05 if split == "train" else 0.0)
    print(f"{split:16s} {len(recs):5d} samples")'''),
    md("## 2. Look at them\nTop row: in-distribution style. Bottom row: OOD style and the held-out grab-bar family."),
    code(r'''import matplotlib.pyplot as plt
from PIL import Image
splits = {s: synth.load_split(f"{DATA}/{s}") for s in SPECS}
show = [splits["test_id"][i] for i in range(4)] + [splits["test_ood_style"][0], splits["test_ood_style"][1],
        splits["test_ood_family"][0], splits["test_ood_family"][1]]
fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
for ax, r in zip(axes.flat, show):
    ax.imshow(Image.open(r["image_abspath"]), cmap="gray"); ax.axis("off")
    ax.set_title(f'{r["id"]}  ({r["mm_per_unit"]:.1f} mm/unit)', fontsize=9)
plt.tight_layout(); os.makedirs(f"{DATA}/figures", exist_ok=True)
fig.savefig(f"{DATA}/figures/gallery.png", dpi=90, bbox_inches="tight"); plt.show()'''),
    md("## 3. What the model must write: the ground-truth D2U-SVG\nThe renderer turns this back into the drawing; ticks and extension lines are drawn *from the `data-from`/`data-to` references*, so a wrong binding is visible."),
    code(r'''from d2u.schema import parse
from d2u.render import render
r = splits["test_id"][2]
print(r["svg"])
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(Image.open(r["image_abspath"]), cmap="gray"); ax[0].set_title("input image"); ax[0].axis("off")
ax[1].imshow(render(parse(r["svg"])), cmap="gray"); ax[1].set_title("render(GT SVG)"); ax[1].axis("off"); plt.show()
print("\nQA items:"); [print(" -", q["type"], "|", q["q"], "->", q["a"]) for q in r["qa"]]'''),
    md("## 4. Dataset statistics\nLabel balance matters: if most compliance answers were *yes*, a prior-driven model would look good."),
    code(r'''import collections, numpy as np
rows = []
for s, recs in splits.items():
    yn = [q["a"] for r in recs for q in r["qa"] if q["kind"] == "yesno"]
    fam = collections.Counter(r["family"] for r in recs)
    chars = [len(r["svg"]) for r in recs]
    rows.append(dict(split=s, n=len(recs), qa=sum(len(r["qa"]) for r in recs),
                     yes_rate=float(np.mean([a == "yes" for a in yn])) if yn else float("nan"),
                     svg_chars_mean=float(np.mean(chars)), svg_chars_max=int(np.max(chars)),
                     families=dict(fam)))
from d2u.logger import md_table
table = md_table(rows, ["split", "n", "qa", "yes_rate", "svg_chars_mean", "svg_chars_max", "families"], fmt="{:.2f}")
print(table)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].hist([len(r["svg"]) for r in splits["train"]], bins=30, color="#1f77b4"); axes[0].set_title("GT SVG length (chars), train")
tc = collections.Counter((q["type"], q["a"] if q["kind"] != "num" else "num") for r in splits["test_id"] for q in r["qa"])
axes[1].bar([f"{k[0]}:{k[1]}" for k in tc], list(tc.values()), color="#2ca02c"); axes[1].set_title("QA answer distribution, test_id")
axes[1].tick_params(axis="x", rotation=30); plt.tight_layout()
fig.savefig(f"{DATA}/figures/stats.png", dpi=90, bbox_inches="tight"); plt.show()'''),
    code(r'''# Optional: token lengths with the real tokenizer (downloads ~10 MB)
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ.get("D2U_MODEL", "Qwen/Qwen3-VL-2B-Instruct"))
    L = [len(tok(r["svg"])["input_ids"]) for r in splits["train"][:300]]
    print(f"GT SVG tokens: mean {np.mean(L):.0f}, p95 {np.percentile(L, 95):.0f}, max {max(L)}  -> max_new_tokens=900 is enough")
except Exception as e:
    print("tokenizer not available:", type(e).__name__)'''),
    code(r'''from pathlib import Path
Path(f"{DATA}/REPORT.md").write_text(f"""# Dataset report

{table}

![gallery](figures/gallery.png)
![stats](figures/stats.png)
""")
print("wrote", f"{DATA}/REPORT.md")'''),
]

# ---------------------------------------------------------------------------
NB02 = [
    md("""
# 02 · Do the rewards measure what we claim? (sanity checks + hacking guards)
{badge}

**Runtime:** CPU, ~1 min. **Produces:** `WORK/runs/reward_sanity/` (heatmap, panels, `REPORT.md`).

Before spending GPU hours, every reward term must react to the error it targets and nothing else, and no cheap
hack may score close to the ground truth.

| term | label-free? | checks |
|---|---|---|
| `format` (gate) | ✓ | XML parses; only whitelisted tags/attributes; no `<image>`, base64, `style`, `path`, `transform`; size and coordinate limits |
| `render` | ✓ | ink-overlay F-score (3 px tolerance) between render(pred) and the **input image** |
| `dimcons` | ✓ | written text == `data-value`; value ≈ length × scale; dimension line spans the anchors it claims |
| `value` | GT | the set of written numbers matches the ground truth |
| `bind` | GT | each GT dimension is attached to the right element class *and* point (e.g. centerline vs bowl edge) |

**White-background collapse.** Pixel MSE/SSIM on sparse line drawings is maximised by an almost empty canvas.
SymVAE (arXiv 2512.03126) reports this collapse and normalises it away; here `render` is an F-score over *ink* pixels,
so an empty SVG scores exactly 0 (row `empty svg` below).
""".replace("{badge}", colab_badge("02_rewards_sanity.ipynb"))),
    code(SETUP),
    code(LOAD_DATA),
    md("## 1. Perturbation matrix\nEach row corrupts the ground truth in one controlled way; cells are mean reward over 40 test figures."),
    code(r'''import numpy as np, matplotlib.pyplot as plt
from PIL import Image
from d2u.rewards import score
from d2u.perturb import CASES
from d2u.logger import RunLogger, md_table
from d2u import viz
log = RunLogger(f"{RUNS}/reward_sanity")
recs = splits["test_id"][:40]
table = []
for name, fn in CASES.items():
    acc = {}
    for r in recs:
        img = Image.open(r["image_abspath"])
        res = score(fn(r["svg"]), img, r["svg"], r["mm_per_unit"], "full")
        for k in ["render", "dimcons", "value", "bind"]:
            acc.setdefault(k, []).append(res.parts.get(k, 0.0))
        acc.setdefault("total", []).append(res.total)
        acc.setdefault("valid", []).append(res.parts.get("format", 0.0))
    table.append(dict(case=name, **{k: float(np.mean(v)) for k, v in acc.items()}))
fig = viz.reward_heatmap(table, [t["case"] for t in table], ("valid", "render", "dimcons", "value", "bind", "total"),
                         title="reward response to controlled corruptions (preset 'full')")
viz.save(fig, log.dir / "figures/perturbation_heatmap.png"); plt.show()
print(md_table(table, ["case", "valid", "render", "dimcons", "value", "bind", "total"], fmt="{:.2f}"))'''),
    md("""**How to read it.** `GT` should be ≈1 in every column. Each corruption should drop *its* column:
`wrong binding` → `bind` (render barely moves: this is exactly the error pixels cannot see),
`wrong dim value` → `dimcons` + `value`, `shift geometry` → `render` + `bind`. Hacks (`HACK …`) must stay far below GT."""),
    code(r'''assert table[0]["total"] > 0.95, "GT must score ~1"
gt = table[0]["total"]
for t in table[1:]:
    assert t["total"] < gt - 0.02, f"{t['case']} is not penalised"
print("every corruption scores below GT; empty svg =", [t["total"] for t in table if t["case"] == "empty svg"][0])'''),
    md("## 2. Look at a few cases\nOverlay colours: **orange** = ink in the input that the prediction missed, **blue** = extra ink, **black** = agreement."),
    code(r'''r = [x for x in splits["test_id"] if x["family"] == "toilet"][0]
img = Image.open(r["image_abspath"])
names = ["GT (upper bound)", "shift geometry +10", "wrong binding", "HACK fill canvas"]
fig, axes = plt.subplots(len(names), 4, figsize=(16, 4.4 * len(names)))
for row, n in zip(axes, names):
    svg = CASES[n](r["svg"])
    viz.case_panel(img, svg, r["svg"], score(svg, img, r["svg"], r["mm_per_unit"]), title=n, ax_row=row)
plt.tight_layout(); viz.save(fig, log.dir / "figures/cases.png"); plt.show()'''),
    md("## 3. Ceiling under style shift\nThe input style (line weight, hatch, font, blur, noise) differs from the renderer's. How much render reward does the *perfect* SVG get on each split? This is the realistic upper bound for later comparisons."),
    code(r'''ceil = []
for s in ["test_id", "test_ood_style", "test_ood_family"]:
    v = [score(r["svg"], Image.open(r["image_abspath"]), r["svg"], r["mm_per_unit"]) for r in splits[s][:40]]
    ceil.append(dict(split=s, render=float(np.mean([x.parts["render"] for x in v])), total=float(np.mean([x.total for x in v]))))
print(md_table(ceil, fmt="{:.3f}"))
log.save_json("ceiling.json", ceil)'''),
    md("## 4. Label-free rewards on a real figure (optional)\nPut any PNG of a code figure (e.g. ADA Figure 604.2) into `WORK/real/`. Without a ground-truth SVG only `format`, `render` and `dimcons` apply, which is what makes RL on real raster figures possible later."),
    code(r'''import glob
real = sorted(glob.glob(f"{WORK}/real/*.png"))[:3]
print("real figures found:", real or "none (skip)")
for p in real:
    im = Image.open(p).convert("L").resize((512, 512))
    res = score("<svg viewBox='0 0 512 512'></svg>", im, None, None, "label_free")
    print(os.path.basename(p), "empty-SVG reward:", res.total, "(must be 0)")'''),
    code(r'''log.write_report("Reward sanity checks", [
    ("Perturbation matrix (mean over 40 test_id figures)", md_table(table, ["case", "valid", "render", "dimcons", "value", "bind", "total"], fmt="{:.2f}")
        + "\n\n![heatmap](figures/perturbation_heatmap.png)"),
    ("Example panels", "![cases](figures/cases.png)"),
    ("GT ceiling per split", md_table(ceil, fmt="{:.3f}")),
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
SFT_CFG = train.SFTConfig(steps=300, batch_size=4, grad_accum=2, lr=2e-4)
if SMOKE:
    SFT_CFG = train.SFTConfig(steps=2, batch_size=2, grad_accum=1, max_target_tokens=64, log_every=1)
MAXTOK = 900 if not SMOKE else 24
TEST = ["test_id", "test_ood_style", "test_ood_family"]'''),
    md("## 1. Zero-shot base model"),
    code(r'''model, proc = vlm.load(MODEL_ID, dtype=DTYPE)          # fresh LoRA (B=0) == base model
base = RunLogger(f"{RUNS}/base", dict(model=MODEL_ID))
qa_base = {s: train.eval_qa(model, proc, splits[s][:N_EVAL_QA]) for s in TEST}
svg_base = train.eval_svg(model, proc, splits["test_id"][:N_EVAL_SVG], max_new_tokens=MAXTOK)
base.save_json("eval_qa.json", qa_base); base.save_json("eval_svg_test_id.json", svg_base)
for s in TEST:
    print(s, {k: round(v, 3) for k, v in train.summarize_qa(qa_base[s]).items()})
print("SVG:", {k: round(v, 3) for k, v in train.summarize_svg(svg_base).items()})'''),
    code(r'''# What does the base model actually write? (first two figures)
for row in svg_base[:2]:
    print("=" * 80, "\n", row["id"], "| error:", row["error"], "\n", row["completion"][:800])
wrong = [r for r in qa_base["test_id"] if not r["correct"]][:8]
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
    ("Base model zero-shot SVG (test_id)", md_table([train.summarize_svg(svg_base)])),
    ("SFT", "![loss](figures/sft_loss.png)\n\n" + md_table([train.summarize_svg(svg_sft)]) + "\n\n![examples](figures/sft_examples.png)"),
])
print("report:", sft_log.dir / "REPORT.md")'''),
]

# ---------------------------------------------------------------------------
NB04 = [
    md("""
# 04 · RL with verifiable rewards (GRPO) on the proxy task
{badge}

**Runtime:** A100 ≈ 1.5–2.5 h for 100 steps (generation dominates). **Produces:** `WORK/runs/<EXPERIMENT>/`.

All runs start from the same SFT adapter (notebook 03) and use the same images. Pick one `EXPERIMENT` per run:

| EXPERIMENT | what is optimised | role in the paper |
|---|---|---|
| `grpo_full` | image→SVG, reward = render + dimcons + value + bind | **proposed method** |
| `grpo_render` | image→SVG, reward = render only | ablation: generic render reward (RLRF/SymVAE-style) |
| `grpo_label_free` | image→SVG, reward = render + dimcons (no GT) | what transfers to real raster figures |
| `grpo_qa` | direct QA answers, reward = correct/incorrect | baseline: answer-reward RL (MechVQA-style) on the same images |
| `sft_more` | more SFT steps, same compute budget | no-RL control |

Loss: on-policy REINFORCE with group-relative advantages (GRPO; one update per batch so the PPO ratio is 1).
Every `sample_every` steps the current group is saved as overlay panels so you can *see* what the policy is doing.
""".replace("{badge}", colab_badge("04_grpo.ipynb"))),
    code(SETUP),
    code(GPU),
    code(LOAD_DATA),
    code(r'''#@title Experiment
EXPERIMENT = "grpo_full"   #@param ["grpo_full", "grpo_render", "grpo_label_free", "grpo_qa", "sft_more"]
from d2u import vlm, train, viz
from d2u.logger import RunLogger, md_table
from d2u.rewards import DEFAULT_WEIGHTS
import matplotlib.pyplot as plt, json
from PIL import Image
CFG = train.GRPOConfig(steps=100, prompts_per_step=2, group_size=8, temperature=1.0, max_new_tokens=900,
                       lr=1e-5, beta=0.0, micro_batch=4, sample_every=10,
                       reward={"grpo_full": "full", "grpo_render": "render", "grpo_label_free": "label_free"}.get(EXPERIMENT, "full"))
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
        viz.case_panel(img, texts[i], rec["svg"], results[i], title=f"{rec['id']}  sample {i}", ax_row=row)
    plt.tight_layout(); fig.savefig(d / "best_median_worst.png", dpi=70); plt.close(fig)
    json.dump([dict(i=i, total=results[i].total, parts=results[i].parts, error=results[i].error, completion=texts[i])
               for i in order], open(d / "group.json", "w"), indent=1)'''),
    code(r'''if EXPERIMENT == "sft_more":
    # compute-matched no-RL control: same number of model updates on the same images
    model = train.sft(model, proc, splits["train"], train.SFTConfig(steps=CFG.steps, batch_size=4, grad_accum=2, lr=2e-5), log)
elif EXPERIMENT == "grpo_qa":
    model = train.grpo(model, proc, splits["train"], CFG, log, task="qa")
else:
    model = train.grpo(model, proc, splits["train"], CFG, log, task="svg", on_samples=on_samples)
model.save_pretrained(f"{RUNS}/{EXPERIMENT}/adapter")
print("saved", f"{RUNS}/{EXPERIMENT}/adapter")'''),
    md("## Training curves\nLeft: mean reward per component. Middle: share of valid SVGs and of groups with no learning signal (all samples got the same reward). Right: completion length (watch for length hacking)."),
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
an SVG first**. If GRPO on the proxy task improves perception, `grpo_full` should beat `sft` and `sft_more` (same
images, same compute) and `grpo_render` (generic reward), and it should transfer to the OOD style and the unseen
grab-bar family. `grpo_qa` shows what directly optimising the answers buys on the same images.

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
TEST = ["test_id", "test_ood_style", "test_ood_family"]
N_QA = 60 if not SMOKE else 2
N_SVG = 24 if not SMOKE else 2
MAXTOK = 900 if not SMOKE else 24
CKPTS = {"base": None}
for name in ["sft", "sft_more", "grpo_qa", "grpo_render", "grpo_label_free", "grpo_full"]:
    if Path(f"{RUNS}/{name}/adapter").exists():
        CKPTS[name] = f"{RUNS}/{name}/adapter"
print("checkpoints:", list(CKPTS))
ev = RunLogger(f"{RUNS}/eval")'''),
    code(r'''def run_or_load(name, path):
    f = ev.dir / f"{name}.json"
    if f.exists():
        return json.load(open(f))
    model, proc = vlm.load(MODEL_ID, dtype=DTYPE, adapter_path=path)
    out = dict(qa={s: train.eval_qa(model, proc, splits[s][:N_QA]) for s in TEST},
               svg=train.eval_svg(model, proc, splits["test_id"][:N_SVG], max_new_tokens=MAXTOK))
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
    md("## 3. Proxy-task quality (image → SVG on test_id)"),
    code(r'''svg_rows = [dict(model=n, **train.summarize_svg(R[n]["svg"])) for n in R]
print(md_table(svg_rows, fmt="{:.3f}"))
parts = ["format", "render", "dimcons", "value", "bind", "total"]
x = np.arange(len(parts)); w = 0.8 / len(svg_rows)
fig, ax = plt.subplots(figsize=(11, 3.8))
for i, r in enumerate(svg_rows):
    ax.bar(x + i * w - 0.4 + w / 2, [r[p] for p in parts], w, label=r["model"])
ax.set_xticks(x, parts); ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.set_title("SVG reward components, test_id")
viz.save(fig, ev.dir / "figures/svg_components.png"); plt.show()'''),
    md("## 4. Before / after on the same figures"),
    code(r'''recs = {r["id"]: r for r in splits["test_id"]}
show = [m for m in ["base", "sft", "grpo_render", "grpo_full"] if m in R]
for k in range(min(2, N_SVG)):
    rid = R[show[0]]["svg"][k]["id"]; r = recs[rid]; img = Image.open(r["image_abspath"])
    fig, axes = plt.subplots(len(show), 4, figsize=(16, 4.3 * len(show)))
    axes = np.atleast_2d(axes)
    for row, n in zip(axes, show):
        c = R[n]["svg"][k]["completion"]
        viz.case_panel(img, c, r["svg"], score(c, img, r["svg"], r["mm_per_unit"]), title=f"{n} | {rid}", ax_row=row)
    plt.tight_layout(); viz.save(fig, ev.dir / f"figures/before_after_{k}.png"); plt.show()'''),
    code(r'''ev.write_report("Draw to Understand: PoC results", [
    ("Checkpoints", ", ".join(f"`{n}`" for n in R)),
    ("Direct QA accuracy (transfer)", md_table(rows, fmt="{:.3f}") + "\n\n" + "\n".join(f"![qa {s}](figures/qa_{s}.png)" for s in TEST)),
    (f"Paired differences vs `{ref}`", md_table(comp, fmt="{:.3f}")),
    ("Proxy task (SVG) quality", md_table(svg_rows, fmt="{:.3f}") + "\n\n![svg](figures/svg_components.png)"),
    ("Before / after", "\n".join(f"![ba](figures/before_after_{k}.png)" for k in range(min(2, N_SVG)))),
])
print(open(ev.dir / "REPORT.md").read())'''),
    md("""
### Sharing results with Claude
Upload `WORK/runs/eval/REPORT.md` (+ the `figures/` folder) and, for training dynamics,
`WORK/runs/<EXPERIMENT>/REPORT.md` and `metrics.jsonl`. They are plain text/PNG on purpose.
"""),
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
    write("01_synthetic_data.ipynb", NB01)
    write("02_rewards_sanity.ipynb", NB02)
    write("03_baseline_and_sft.ipynb", NB03)
    write("04_grpo.ipynb", NB04)
    write("05_transfer_eval.ipynb", NB05)
