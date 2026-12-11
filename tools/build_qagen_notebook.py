"""Generate notebooks/07_qagen_demo.ipynb (deterministic drawing-QA generator demo).
Run: python tools/build_qagen_notebook.py   (add --execute to run it on CPU and keep outputs)"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NAME = "07_qagen_demo.ipynb"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


CELLS = [
    md(f"""
# 07 · Deterministic drawing QA from a building model (draft demo)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RamGanDi-V/draw-to-understand/blob/main/notebooks/{NAME})

**Idea.** Take a source where the *semantics* are machine-readable (a parametric generator, an IFC/BIM model,
a DXF/SVG with layers), render it as a drawing that is hard to read (small scale, tiny text, dense sheet),
and ask templated questions whose answers are computed **from the model by rules**, never from pixels.
The same draw calls also write a **semantic SVG** = ground truth for the render reward.

Pipeline: `source -> Plan (d2u/qagen/model.py) -> sheet PNG + SVG GT (sheet.py) -> QA (qa.py) -> anti-shortcut checks (shortcuts.py) -> counterfactual twins (edits.py)`

Runs on CPU (no GPU needed) except the optional VLM probe at the end.
"""),
    code(r'''#@title 0. Setup
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    CODE = "/content/draw-to-understand"
    if not os.path.exists(CODE):
        url = "https://github.com/RamGanDi-V/draw-to-understand.git"
        try:
            from google.colab import userdata
            url = url.replace("https://", f"https://{userdata.get('GH_TOKEN')}@")
        except Exception:
            pass
        subprocess.run(["git", "clone", "-q", url, CODE], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shapely", "ifcopenshell", "matplotlib"], check=True)
    OUT = "/content/qagen_demo"
else:
    CODE = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
    OUT = os.path.join(CODE, "work", "qagen_demo")
sys.path.insert(0, CODE)
os.makedirs(OUT, exist_ok=True)
print(CODE, "->", OUT)'''),
    md("""
## 1. One synthetic floor, three difficulty styles
`synth_plan.generate()` is a parametric generator (double-loaded corridor, offices/WC/storage, suites reached
through a neighbour, exits, windows, symbols, furniture). Difficulty is a **rendering** choice, so the same
facts can be shown easy or hard: `px_per_m` (scale), `text_px`, `density` (0 = rooms/doors, 1 = +symbols/dims/grid,
2 = +furniture clutter, areas, notes).
"""),
    code(r'''from IPython.display import display
from d2u.qagen import synth_plan, sheet, qa, shortcuts, edits, demo
plan = synth_plan.generate(seed=0, n_rooms=12)
print(plan.name, "| rooms", len(plan.rooms), "| doors", len(plan.doors), "| windows", len(plan.windows),
      "| symbols", sum(s.kind in sheet.LEGEND for s in plan.symbols), "| corridor clear", plan.meta["corridor_clear"], "mm")
for name, st in demo.STYLES.items():
    r = sheet.render(plan, st)
    im = r["sheets"][0]["image"]
    print(f"{name:6s} {im.size}  px/m={st.px_per_m} text={st.text_px}px density={st.density}")
    display(im if name != "easy" else im.resize((im.width // 2, im.height // 2)))'''),
    md("""
## 2. The SVG ground truth comes from the same draw calls
Every element is a `<g class=... id=... data-*>` group (room number, door tag/width/rooms, dimension value and what
it binds to). That is the target for the render reward, and it cannot disagree with the image.
"""),
    code(r'''svg = r["sheets"][0]["svg"]
print(len(svg), "chars")
import re
for cls in ["room", "door", "window", "symbol", "dim", "schedule-row"]:
    print(f"{cls:13s}", len(re.findall(f'<g class="{cls}"', svg)))
print(next(m.group(0) for m in re.finditer(r'<g class="door".*?</g>', svg, re.S))[:400])'''),
    md("""
## 3. Templated questions with rule-computed answers
| level | template | rule (how the answer is computed) |
|---|---|---|
| L1 count | `count_doors_room`, `count_windows_room`, `count_symbol_room`, `count_symbol_total` | len(model query); symbols need the legend |
| L2 bind | `dim_room_width`, `dim_which_room`, `door_tag_between` | dimension `binds` / door `rooms` field |
| L3 cross-ref / topology | `xref_door_width` (plan tag -> schedule row), `adjacent_by_door` (hard negatives = rooms sharing a wall but no door), `egress_doors` (0-1 BFS over the door graph) | graph queries |
| L4 rule | `rule_door_width`, `rule_corridor_clear`, `rule_window_rooms`, `rule_egress_rooms` | threshold stated in the question, evaluated on the model |

Each template is `instances(plan) / answer(plan, params) / question(plan, params) / evidence(plan, params)`, so any
question can be re-answered on an edited plan (section 5).
"""),
    code(r'''items = qa.generate(plan, density=2.0, per_template=2, seed=0)
import pandas as pd
pd.set_option("display.max_colwidth", 140)
pd.DataFrame([dict(level=i["level"], template=i["template"], question=i["question"], answer=i["answer"]) for i in items])'''),
    md("""
## 4. Anti-shortcut checks over many plans
* **answer balancing**: cap any single answer per template (yes/no exactly 50/50)
* **blind baseline**: leave-one-plan-out majority answer per template = what a text-only model learns from priors
* **leakage**: answer string literally in the question
* **visibility**: every evidence element must have been drawn (e.g. no symbol counts at density 0)
* **text-only filter**: ask a model *without the image* k times, drop items it always gets right (section 7)
"""),
    code(r'''pool = []
for seed in range(30):
    p = synth_plan.generate(seed=seed, n_rooms=12)
    rr = sheet.render(p, demo.STYLES["medium"])
    pool += shortcuts.visible(qa.generate(p, per_template=0, seed=seed), rr)
bal = shortcuts.balance(pool)
raw_b, bal_b = shortcuts.blind_baseline(pool), shortcuts.blind_baseline(bal)
stats = shortcuts.answer_stats(bal)
pd.DataFrame([dict(template=t, n_raw=sum(i["template"] == t for i in pool), n_bal=stats[t]["n"], distinct=stats[t]["distinct"],
                   blind_raw=raw_b[t], blind_bal=bal_b[t], majority_bal=stats[t]["majority"]) for t in stats])'''),
    code(r'''print("leakage:", shortcuts.leakage(bal)[:5] or "none")'''),
    md("""
## 5. Counterfactual twins
Edit one fact in the model, re-render, re-answer all questions. A model that reads the drawing must flip exactly the
questions whose rule answer flipped (pair accuracy) and keep the rest.
"""),
    code(r'''its = qa.generate(plan, per_template=0)
for pc, desc in [edits.remove_door(plan, demo._first_inner_door(plan)),
                 edits.set_door_width(plan, "d3", 760 if plan.doors["d3"].width >= 815 else 1000),
                 edits.set_corridor_clear(plan, 1050 if plan.meta["corridor_clear"] >= 1120 else 1500)]:
    f = edits.flipped(edits.reanswer(its, pc))
    print(f"\n== {desc}: {len(f)} of {len(its)} answers flip")
    for row in f[:6]:
        print(f"   {row['template']:20s} {row['answer']:>12} -> {row['answer_cf']:<12} | {row['question'][:90]}")'''),
    md("""
## 6. A public BIM model through the same pipeline (buildingSMART Duplex IFC)
`ifc_plan.load()` reads spaces, doors (OverallWidth), windows, furniture and a wall cut at 1 m with ifcopenshell.
Door -> room relations are derived by probing both sides of each door; open-plan passages (living/kitchen/foyer)
become 0-cost links so egress counts stay correct. Door tags, the schedule and room width dimensions are added
annotation, generated from the model.
"""),
    code(r'''from d2u.qagen import ifc_plan
ifc_path = demo.fetch_duplex(os.path.join(OUT, "_src", "Duplex_A.ifc"))
duplex = ifc_plan.load(ifc_path, storey="Level 1")
print("rooms", {k: v.name for k, v in duplex.rooms.items()})
print("doors", [(d.tag, d.width, d.rooms) for d in duplex.doors.values()])
print("open links", duplex.links, "| dropped doors", duplex.meta.get("dropped_doors"))
rd = sheet.render(duplex, sheet.SheetStyle(px_per_m=60, text_px=11, density=2))
display(rd["sheets"][0]["image"])
pd.DataFrame([dict(level=i["level"], template=i["template"], question=i["question"], answer=i["answer"])
              for i in demo._per_template(qa.generate(duplex, density=2, per_template=0), 1)])'''),
    md("""
## 7. Full demo export + optional VLM probe
`demo.main()` writes sheets (PNG+SVG), `qa_synthetic_all.json`, `qa_sample.json` (with counterfactual pairs),
`report.json` and `gallery.png`. The probe asks a VLM each question with the full sheet, with **no image**
(text-only control) and with an **oracle crop** around the evidence (locate vs. read). Set `RUN_VLM=True`
(GPU recommended; CPU works for a handful of items).
"""),
    code(r'''report, renders, sample, ifc_items, pairs = demo.main(OUT)
print(demo.gallery(OUT))
display(__import__("PIL.Image", fromlist=["Image"]).open(os.path.join(OUT, "gallery.png")))'''),
    code(r'''RUN_VLM = False   #@param {type:"boolean"}
N_ITEMS = 24      #@param {type:"integer"}
if RUN_VLM:
    import json, random
    from d2u.qagen import probe
    model, proc = probe.load_vlm("Qwen/Qwen3-VL-2B-Instruct")
    allq = json.load(open(os.path.join(OUT, "qa_synthetic_all.json")))
    random.Random(0).shuffle(allq)
    pick = demo._per_template(allq, max(1, N_ITEMS // 14))
    crops = {}
    for it in pick:
        p = synth_plan.generate(seed=int(it["plan"].split("-")[1]), n_rooms=12, density=2.0)
        crops[it["id"]] = demo.crop_evidence(sheet.render(p, demo.STYLES["hard"]), it)
    rows = probe.run(pick, OUT, model, proc, crops=crops, out_jsonl=os.path.join(OUT, "probe.jsonl"))
    print(probe.table(rows))'''),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}}
    path = ROOT / "notebooks" / NAME
    nbf.write(nb, path)
    print("wrote", path)
    if "--execute" in sys.argv:
        import subprocess
        subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=600", str(path)], check=True, cwd=ROOT / "notebooks")


if __name__ == "__main__":
    main()
