"""Generate notebooks/08_plan_dataset.ipynb (training-scale plan-drawing dataset: build, inspect, check).
Run: python tools/build_plan_dataset_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NAME = "08_plan_dataset.ipynb"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


CELLS = [
    md(f"""
# 08 · Plan-drawing dataset for render-reward vs answer-reward training
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RamGanDi-V/draw-to-understand/blob/main/notebooks/{NAME})

Every sample = **image** rendered from a **plan-SVG ground truth** (so `render(GT) == image`) + **QA with
rule-computed answers** + (25 %) a **counterfactual twin** where one fact was edited. Same images serve both arms:
`task="svg"` (render reward, `plansvg.render_reward`) and `task="qa"` (answer reward). The trainer (`d2u/train.py`)
dispatches on `svg_schema="plansvg"`.

Build is CPU only and deterministic (seeded): ~3 min for 6k train images with 4 processes.
"""),
    code(r'''#@title 0. Setup
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    CODE = "/content/draw-to-understand"
    if not os.path.exists(CODE):
        url = "https://github.com/RamGanDi-V/draw-to-understand.git"
        try:
            from google.colab import userdata
            url = url.replace("https://", f"https://{userdata.get('GH_TOKEN')}@")
        except Exception:
            pass
        subprocess.run(["git", "clone", "-q", url, CODE], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shapely", "ifcopenshell", "matplotlib", "scipy"], check=True)
    WORK = "/content/drive/MyDrive/draw-to-understand"
else:
    CODE = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
    WORK = os.environ.get("D2U_WORK", os.path.join(CODE, "work"))
sys.path.insert(0, CODE)
DS = f"{WORK}/plan_ds"
print("dataset ->", DS)'''),
    code(r'''#@title 1. Build (skip if it exists)
N_TRAIN, N_VAL, N_TEST, N_OOD = 6000, 300, 600, 300   #@param
from d2u.qagen import dataset
if not os.path.exists(f"{DS}/stats.json"):
    report = dataset.main(DS, N_TRAIN, N_VAL, N_TEST, N_OOD, workers=os.cpu_count() or 2, ifc_src=f"{WORK}/sources/ifc")
import json
stats = json.load(open(f"{DS}/stats.json"))
import pandas as pd
pd.DataFrame({k: {m: v[m] for m in ("images", "twins", "qa", "twin_flipped", "const_guess_overall")}
              for k, v in stats.items() if k != "text_only_prior"}).T'''),
    md("""
## 2. Difficulty knobs and SVG length
`canvas` (512-1024 px; OOD 1024-1280), `text_px` (5-12 px, tied to the drawing scale), `density` (0 rooms/doors,
1 + symbols/dims/grid, 2 + furniture), legend+schedule panel on/off, wall style (solid; outline = OOD).
Train/val/test_iid SVGs are kept under ~4.1k chars (~2k Qwen tokens) by shrinking the floor.
"""),
    code(r'''pd.DataFrame({k: dict(svg_p50=v["svg_chars"]["p50"], svg_p90=v["svg_chars"]["p90"], px_per_m_p50=v["px_per_m"]["p50"],
                       text_px_p10=v["text_px"]["p10"], text_px_p90=v["text_px"]["p90"], density=v["density"],
                       occlusion_dropped=v["occlusion_dropped"])
              for k, v in stats.items() if k != "text_only_prior"}).T'''),
    md("""
## 3. No-image checks
* `majority_share`: accuracy of always answering the most common answer of the template
* `text_only_prior`: most common TRAIN answer for the same question text with ids masked (room names and
  rule thresholds stay) evaluated on each test split. Answers were balanced per masked question, so this is close
  to the constant guess. A real text-only model (the VLM without the image) is in section 5.
"""),
    code(r'''tp = stats["text_only_prior"]["test_iid"]["per_template"]
t = stats["test_iid"]
pd.DataFrame({k: dict(n=t["qa_per_template"][k], chance=t["chance"][k], const_guess=t["majority_share"][k],
                      text_only_prior=tp[k]) for k in sorted(tp)}).T'''),
    md("## 4. Gallery and render-reward sanity (GT = 1, corrupted SVGs lower)"),
    code(r'''from d2u.qagen import ds_report
from IPython.display import display
from PIL import Image
os.makedirs(f"{DS}/report", exist_ok=True)
display(Image.open(ds_report.gallery(DS, f"{DS}/report/dataset_gallery.png")))
print(ds_report.reward_sanity(ds_report.load(DS, "val")))'''),
    md("""
Note how little the render reward moves for **semantic** errors (a wrong door tag or dimension value changes a
few text pixels): this is the gap the answer reward is meant to close, and the reason the comparison is interesting.

## 5. Optional: VLM with / without the image on test_iid (GPU)
"""),
    code(r'''RUN_VLM = False   #@param {type:"boolean"}
N_PER_TEMPLATE = 20  #@param {type:"integer"}
if RUN_VLM:
    import random
    from d2u.qagen import probe, qa as qa_mod
    model, proc = probe.load_vlm("Qwen/Qwen3-VL-2B-Instruct")
    recs = [r for r in ds_report.load(DS, "test_iid") if "pair_id" not in r]
    by = {}
    for r in recs:
        for q in r["qa"]:
            by.setdefault(q["template"], []).append((r, q))
    rows = []
    for tname, pairs in sorted(by.items()):
        random.Random(0).shuffle(pairs)
        for r, q in pairs[:N_PER_TEMPLATE]:
            for cond in ("full", "text"):
                img = Image.open(r["image_abspath"]).convert("RGB") if cond == "full" else None
                pred = probe.ask(model, proc, q["q"], img, max_pixels=1024 * 1024)
                rows.append(dict(template=tname, level=q["level"], cond=cond,
                                 correct=qa_mod.score(dict(answer_type=q["answer_type"], answer=q["a"]), pred)))
    df = pd.DataFrame(rows)
    display(df.pivot_table(index="template", columns="cond", values="correct", aggfunc="mean").round(2))'''),
    md("""
## 6. Train on it
Point the training notebook at this dataset: `splits = {s: synth.load_split(f"{DS}/{s}") ...}`; records carry
`svg_schema="plansvg"`, so `train.grpo(task="svg")` uses the plan-SVG render reward and `task="qa"` uses the QA.
Real drawings (ADA, BCA, Caltrans, CubiCasa) stay test-only.
"""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}}
    nbf.write(nb, ROOT / "notebooks" / NAME)
    print("wrote", ROOT / "notebooks" / NAME)


if __name__ == "__main__":
    main()
