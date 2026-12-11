# Deterministic drawing QA: sources and rule design (draft)

Goal: drawings that are hard for VLMs when rendered (small scale, tiny text, dense sheets, cross-references),
but where every answer is **computed from machine-readable semantics**, not labelled by hand and not read
from pixels. The same semantics also give an SVG ground truth for the render reward.

Code: `d2u/qagen/` · notebook: `notebooks/07_qagen_demo.ipynb` · tests: `tests/test_qagen.py`

## Candidate sources

| source | what is machine-readable | deterministic questions it supports | caveats |
|---|---|---|---|
| **Parametric generator** (`synth_plan.py`, in the spirit of ezdxf generators, TriView2CAD, CLEVR) | everything | all templates, unlimited counterfactuals, difficulty ladder | domain gap to real sheets; needs real-sheet transfer test |
| **Public IFC models** (`ifc_plan.py`; tested: buildingSMART *Duplex*; others: Schependomlaan (real Dutch project, IFC), IfcOpenHouse, TU Delft GeoBIM IFCs, TU Wien "Custom Escape Route Models in IFC") | spaces (number, name, footprint), doors/windows (OverallWidth/Height, placement), walls, stairs, furniture, often IfcRelSpaceBoundary | counts, door->room, egress graph, door width / corridor width rules, schedule cross-ref | sheets must be rendered by us (IFC has no drawing sheet); exporter quirks (missing spaces, closets) -> drop unresolved elements and log them |
| **CubiCasa5K** (5k real floor-plan rasters + SVG annotations of walls, rooms, doors, windows, icons) | room polygons + types, openings, icons | counts per room, door->room adjacency, room type | raster scans (fixed scale); check licence before redistribution |
| **FloorPlanCAD / ArchCAD-400K** (CAD drawings with per-primitive symbol labels, panoptic symbol spotting) | symbol instances (doors, windows, furniture, ...) on real dense CAD sheets | symbol counting on real sheets, symbol->room via wall/room reconstruction | room semantics and dimensions are not labelled; FloorPlanCAD is CC BY-NC |
| **PID2Graph** (P&ID diagrams + graph) | symbols + connections | connectivity / path questions | different domain (process plants) |
| **Vector PDFs** (Caltrans Standard Plans, MUTCD) | text + vector primitives | text-anchored binding questions (with manual seeds) | no semantics; copyright on Caltrans sheets |

Recommendation for the paper: **generator (train) + public IFC (realistic geometry, same rules) + CubiCasa/FloorPlanCAD
(real drawing style, counting only) + the existing Caltrans/ADA real sets (transfer test).**

## How to write rules so answers are exact

1. **One semantic model per source** (`model.Plan`). Adapters fill it; questions only query it.
2. **Template = instances / answer / question / evidence.** The answer is a pure function of (plan, params),
   so it can be recomputed on an edited plan (counterfactuals) and audited.
3. **Only ask what is visible.** Each item lists evidence element ids; the renderer records a pixel box per
   element; items whose evidence is not drawn at the chosen style are dropped (`shortcuts.visible`).
4. **Unambiguous by construction.** Symbols are placed with minimum spacing and away from labels/doors;
   `dim_which_room` only uses dimension values that occur once; `door_tag_between` only pairs with one door;
   open-plan neighbours are excluded from "through a door" questions.
5. **State the rule in the question** for compliance items (threshold, which number to use: schedule vs. dimension,
   centre-line vs. clear). Vary thresholds so yes/no is balanced.
6. **Hard negatives.** Adjacency negatives are rooms that share a wall but have no door.
7. **Strict answer formats** per type (`qa.ANSWER_FORMAT`) and strict parsing (`qa.parse`).

## Anti-shortcut checks (`shortcuts.py`)

* `balance`: cap repeated answers per template; yes/no exactly 50/50.
* `blind_baseline`: leave-one-plan-out majority per template. After balancing it is about chance for every template
  (e.g. egress_doors 0.76 -> 0.27, count_doors_room 0.76 -> 0.27 over 30 plans).
* `text_only_filter`: ask a model without the image k times (sampling); drop items it always gets right.
* `leakage`: answer string inside the question.
* Counterfactual twins (`edits.py`): remove a door / change a width / narrow the corridor; pair accuracy =
  the model flips exactly the questions whose rule answer flipped.

## Known limitations (draft)

* Synthetic layouts are one family (double-loaded corridor). Add L-shapes, stairs, multi-storey + section sheets for
  real cross-view questions.
* IFC adapter: two Duplex closet doors are dropped (no IfcSpace on one side); wall cut is a projection of
  near-floor triangles, not a true section.
* Corridor-width counterfactual also moves corridor symbols (the corridor got smaller), so a few count answers change too.
* The SVG GT uses pixel coordinates and its own class names; mapping to the D2U-SVG v0 schema is still to do.

## First probe (CPU, Qwen3-VL-2B-Instruct, raw rows in the project files, 'hard' style 1148x596 px, 2 items x 14 templates)

| level | full sheet | text only | oracle crop |
|---|---|---|---|
| L1 count | 0.25 | 0.00 | 0.25 |
| L2 bind | 0.00 | 0.00 | 0.00 |
| L3 xref/topology | 0.33 | 0.33 | 0.50 |
| L4 rule | 0.50 | 0.62 | 0.50 |
| all | 0.29 | 0.25 | 0.32 |

Full sheet is barely above text-only, so at this style the 2B model is essentially not reading the drawing
(L4 yes/no sits at chance). Too few items for anything beyond a sanity check; the crop for `xref_*` does not
include the schedule yet. Next: GPU run with more items, the easy/medium/hard ladder, and 8B / frontier models.
