"""Build data/real/ada_qa_v2.json: a de-biased version of the hand-written ADA figure QA.

What changed against ada_qa.json (v1, kept unchanged for reproducibility):
  * Multiple choice: every item now has three options stored in `options`; the option order
    is re-assigned so the gold letters are balanced over A/B/C (v1: all 8 golds were "A").
  * Yes/no: paired counterfactual items were added so that yes and no are balanced
    (v1: 4 of 5 golds were "no"). Most figures now have one "yes" and one "no" case.
  * New choice and count items (answers read off the figure, checked by hand on 2026-12-11).
  * Every item has a stable `id`, its v1 position (`v1_index`, null for new items) and
    `origin` (v1 | v1-reworded | v2-new).
The text-only (blind) filter is a separate step: tools/ada_blind_probe.py writes `blind`
statistics and the `image_required` flag into this file.

Usage: python tools/build_ada_qa_v2.py   (deterministic, no arguments)
"""
import json, itertools, random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data/real/ada_qa.json"
OUT = ROOT / "data/real/ada_qa_v2.json"

# --- choice items: (v1_index or None, file, figure, type, tags, stem, [correct, distractor, distractor])
CHOICE = [
    (0, "ada_604_2_0.png", "604.2", "bind", ["datum"],
     "In panel (a), the 16-18 dimension is measured from the side wall to which point of the water closet?",
     ["the centerline", "the outer edge of the bowl", "the front of the seat"]),
    (5, "ada_604_5_1_0.png", "604.5.1", "bind", ["datum"],
     "The 12 max dimension is measured from the rear wall to what?",
     ["the end of the grab bar nearest the rear wall", "the water closet centerline", "the front of the water closet"]),
    (11, "ada_604_3_1_0.png", "604.3.1", "bind", ["datum"],
     "The 60 min dimension is measured from which reference?",
     ["the side wall", "the water closet centerline", "the front of the water closet"]),
    (13, "ada_307_4_0.png", "307.4", "bind", ["variable"],
     "What does X measure in this figure?",
     ["the vertical clearance from the floor to the underside of the stair", "the height of one stair riser",
      "the height of the barrier"]),
    (17, "ada_308_2_2_0.png", "308.2.2", "bind", ["datum"],
     "In panel (a), what does the 20 max dimension measure?",
     ["the depth of the obstruction", "the height of the counter", "the knee clearance"]),
    (18, "ada_404_2_3_0.png", "404.2.3", "bind", ["datum"],
     "For the hinged door in panel (a), the 32 min clear width is measured from the face of the door, opened 90 degrees, to what?",
     ["the stop on the opposite jamb", "the hinge", "the outer face of the wall"]),
    (25, "ada_502_2_0.png", "502.2", "symbol", ["symbol"],
     "What is the stippled strip next to the car space?",
     ["an access aisle", "a planting strip", "a curb ramp"]),
    (27, "ada_505_10_1_0.png", "505.10.1", "bind", ["datum"],
     "How is the 12 min handrail extension measured?",
     ["horizontally", "along the slope of the ramp", "vertically"]),
    # ---- new in v2
    (None, "ada_604_2_0.png", "604.2", "bind", ["multi-panel"],
     "Which panel allows the larger distance from the side wall to the water closet centerline?",
     ["panel (b), ambulatory accessible", "panel (a), wheelchair accessible", "both allow the same distance"]),
    (None, "ada_604_5_1_0.png", "604.5.1", "bind", ["datum"],
     "Which dimension gives the minimum distance from the rear wall to the far end of the side grab bar?",
     ["54 min", "42 min", "12 max"]),
    (None, "ada_604_3_1_0.png", "604.3.1", "bind", ["datum"],
     "The 56 min dimension is measured perpendicular from which wall?",
     ["the rear wall", "the side wall", "the wall opposite the water closet"]),
    (None, "ada_308_2_2_0.png", "308.2.2", "bind", ["conditional", "multi-panel"],
     "In panel (b), which obstruction depth goes with the 44 max high reach?",
     ["more than 20 up to 25 inches", "20 inches maximum", "more than 25 up to 30 inches"]),
    (None, "ada_502_2_0.png", "502.2", "bind", ["multi-panel"],
     "Which parking space in the figure is wider?",
     ["the van space (b)", "the car space (a)", "they are the same width"]),
    (None, "ada_304_3_2_0.png", "304.3.2", "bind", ["region"],
     "What does the 24 min dimension measure?",
     ["the length of the base (stem) of the T", "the width of each arm", "the overall width of the T"]),
    (None, "ada_304_3_2_0.png", "304.3.2", "bind", ["region"],
     "What does each 12 min dimension measure?",
     ["how far each arm extends beyond the side of the base", "the depth of each arm", "the width of the base"]),
    (None, "ada_306_3_0.png", "306.3", "bind", ["multi-view", "datum"],
     "In the elevation (a), what does the 8 min dimension at the top measure?",
     ["the knee clearance depth at the 27 inch height", "the counter thickness", "the toe clearance height"]),
    (None, "ada_306_2_0.png", "306.2", "bind", ["multi-view", "region"],
     "In the plan (b), what does the 17-25 dimension measure?",
     ["how far the clear floor space extends under the element", "the width of the clear floor space",
      "the height of the toe clearance"]),
    (None, "ada_405_7_0.png", "405.7", "bind", ["value"],
     "In the straight ramp (a), how wide must a landing be?",
     ["at least as wide as the ramp run", "60 inches minimum", "36 inches minimum"]),
]

# --- yes/no items added in v2 (gold from the dimensions on the figure)
YESNO_NEW = [
    ("ada_604_2_0.png", "604.2", ["multi-panel"],
     "A wheelchair accessible water closet has its centerline 17 inches from the side wall. Does it meet panel (a)?", "yes"),
    ("ada_307_4_0.png", "307.4", ["variable"],
     "Under a stair with 70 inches of headroom, a barrier has its leading edge 26 inches above the floor. Does this meet the figure?", "yes"),
    ("ada_305_7_1_0.png", "305.7.1", ["variable", "conditional"],
     "A forward approach alcove is 30 inches deep and 38 inches wide. Does it meet the figure?", "yes"),
    ("ada_502_2_0.png", "502.2", ["multi-panel"],
     "A car parking space is 100 inches wide. Does it meet the minimum width in the figure?", "yes"),
    ("ada_502_2_0.png", "502.2", ["multi-panel"],
     "A van parking space is 120 inches wide. Does it meet the minimum width in the figure?", "no"),
    ("ada_404_2_3_0.png", "404.2.3", ["value"],
     "A sliding door has a clear opening width of 34 inches. Does it meet the figure?", "yes"),
    ("ada_404_2_3_0.png", "404.2.3", ["value"],
     "A folding door has a clear opening width of 31 inches. Does it meet the figure?", "no"),
    ("ada_304_3_2_0.png", "304.3.2", ["region"],
     "A T-shaped turning space is 60 inches wide overall with a 36 inch wide base. Does it meet the figure?", "yes"),
    ("ada_304_3_2_0.png", "304.3.2", ["region"],
     "A T-shaped turning space is 56 inches wide overall with a 36 inch wide base. Does it meet the figure?", "no"),
    ("ada_306_3_0.png", "306.3", ["multi-view"],
     "A knee clearance space is 26 inches high and 32 inches wide. Does it meet the figure?", "no"),
    ("ada_306_3_0.png", "306.3", ["multi-view"],
     "A knee clearance space is 28 inches high and 32 inches wide. Does it meet the minimum height and width in the figure?", "yes"),
    ("ada_405_7_0.png", "405.7", ["value"],
     "A landing between two straight ramp runs is 54 inches long in the direction of travel. Does it meet the figure?", "no"),
    ("ada_405_7_0.png", "405.7", ["value"],
     "A landing between two straight ramp runs is 60 inches long and as wide as the ramp run. Does it meet the figure?", "yes"),
    ("ada_308_2_2_0.png", "308.2.2", ["conditional", "multi-panel"],
     "A control is reached forward over an obstruction 22 inches deep and is mounted 46 inches high. Does it meet the figure?", "no"),
    ("ada_308_2_2_0.png", "308.2.2", ["conditional", "multi-panel"],
     "A control is reached forward over an obstruction 18 inches deep and is mounted 47 inches high. Does it meet the figure?", "yes"),
    ("ada_604_3_1_0.png", "604.3.1", ["value"],
     "A water closet clearance is 60 inches wide and 56 inches deep. Does it meet the figure?", "yes"),
    ("ada_604_3_1_0.png", "604.3.1", ["value"],
     "A water closet clearance is 60 inches wide and 52 inches deep. Does it meet the figure?", "no"),
    ("ada_505_10_1_0.png", "505.10.1", ["value"],
     "A ramp handrail extends 10 inches horizontally beyond the top of the ramp run. Does it meet the figure?", "no"),
    ("ada_505_10_1_0.png", "505.10.1", ["value"],
     "A ramp handrail extends 14 inches horizontally beyond the top and bottom of the ramp run. Does it meet the figure?", "yes"),
]

COUNT_NEW = [
    ("ada_405_7_0.png", "405.7", ["counting"], "How many landings are drawn in the straight ramp (panel a)?", 2),
    ("ada_405_7_0.png", "405.7", ["counting"], "How many dimensions labelled 60 min appear in the whole figure?", 3),
    ("ada_304_3_2_0.png", "304.3.2", ["counting"], "How many dimensions labelled 12 min appear in the figure?", 2),
    ("ada_306_3_0.png", "306.3", ["counting", "multi-view"], "How many dimensions in the elevation (a) are labelled min?", 4),
]

LET = "ABC"


def choice_text(stem, opts):
    parts = [f"{LET[i]} ({o})" for i, o in enumerate(opts)]
    return f"{stem} Answer {', '.join(parts[:-1])} or {parts[-1]}."


def main():
    v1 = json.loads(V1.read_text())["items"]
    rng = random.Random(20261211)
    # balanced gold letters: a shuffled sequence with counts as equal as possible
    n = len(CHOICE)
    golds = [LET[i % 3] for i in range(n)]
    rng.shuffle(golds)
    items = []
    choice_by_v1 = {}
    for (vi, f, fig, typ, tags, stem, opts), g in zip(CHOICE, golds):
        correct, d = opts[0], opts[1:]
        rng.shuffle(d)
        k = LET.index(g)
        order = d[:k] + [correct] + d[k:]
        it = dict(file=f, figure=fig, type=typ, kind="choice", tags=tags, q=choice_text(stem, order), a=g,
                  options=order, v1_index=vi, origin="v1-reworded" if vi is not None else "v2-new")
        if vi is not None:
            assert v1[vi]["kind"] == "choice" and v1[vi]["file"] == f, vi
            choice_by_v1[vi] = it
        else:
            items.append(it)
    out = []
    for i, it in enumerate(v1):  # keep v1 order first, then the new items
        if it["kind"] == "choice":
            out.append(choice_by_v1[i])
        else:
            out.append(dict(it, v1_index=i, origin="v1"))
    assert len(choice_by_v1) == sum(it["kind"] == "choice" for it in v1)
    out += items
    for f, fig, tags, q, a in YESNO_NEW:
        out.append(dict(file=f, figure=fig, type="comply", kind="yesno", tags=tags, q=q, a=a, v1_index=None, origin="v2-new"))
    for f, fig, tags, q, a in COUNT_NEW:
        out.append(dict(file=f, figure=fig, type="count", kind="num", unit="count", tags=tags, q=q, a=a,
                        v1_index=None, origin="v2-new"))
    for it in out:  # count answers must be exact, whatever their size
        if it["type"] == "count":
            it["unit"] = "count"
    seen = Counter()
    for it in out:
        seen[it["figure"]] += 1
        it["id"] = f"ada-{it['figure']}-{seen[it['figure']]}"
        assert (ROOT / "data/real/ada" / it["file"]).exists(), it["file"]
    keys = ["id", "file", "figure", "type", "kind", "unit", "tags", "q", "options", "a", "v1_index", "origin"]
    out = [{k: it[k] for k in keys if k in it} for it in out]
    about = ("v2 of the hand-written QA on real ADA 2010 (DOJ edition) figures, de-biased: choice golds balanced "
             "over A/B/C, yes/no balanced with paired counterfactuals, stable ids. Same item fields as ada_qa.json "
             "(file, figure, type, kind, unit, tags, q, a), so d2u.train.eval_qa reads it unchanged. "
             "`image_required` / `blind` come from tools/ada_blind_probe.py (sampled text-only runs). "
             "Built by tools/build_ada_qa_v2.py; see docs/ada_qa_v2.md.")
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    # keep blind-probe results already written into the file (matched by id + question text)
    prev = {(it["id"], it["q"]): it for it in old.get("items", [])}
    for it in out:
        p = prev.get((it["id"], it["q"]))
        if p:
            for k in ("blind", "image_required"):
                if k in p:
                    it[k] = p[k]
    OUT.write_text(json.dumps({"_about": about, "items": out}, indent=1, ensure_ascii=False) + "\n")
    c = Counter((it["kind"], str(it["a"]) if it["kind"] != "num" else "num") for it in out)
    print(len(out), "items ->", OUT.relative_to(ROOT))
    print(sorted(c.items()))


if __name__ == "__main__":
    main()
