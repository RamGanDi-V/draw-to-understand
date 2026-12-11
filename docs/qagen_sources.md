# Deterministic drawing QA: sources and rule design (draft)

Goal: drawings that are hard for VLMs when rendered (small scale, tiny text, dense sheets, cross-references),
but where every answer is **computed from machine-readable semantics**, not labelled by hand and not read
from pixels. The same semantics also give an SVG ground truth for the render reward.

Code: `d2u/qagen/` · notebook: `notebooks/07_qagen_demo.ipynb` · tests: `tests/test_qagen.py`

## Candidate sources and licences (checked 2026-12-11)

"Train" = may we train on it; "redistribute" = may we publish our renders + QA derived from it.
Licences were read from the source's own README/LICENSE; rows marked *unverified* still need a check.

| source | content | licence | train | redistribute derived renders/QA | role here |
|---|---|---|---|---|---|
| **Our parametric generator** (`synth_plan.py`: corridor + cluster families) | everything | ours | yes | yes | **train / val / test_iid / OOD** |
| buildingSMART **Sample-Test-Files** (official certification set) | IFC test models | CC BY 4.0 (repo LICENSE) | yes | yes, with attribution | candidate |
| buildingSMART **Community-Sample-Test-Files**: **Duplex Apartment**, **Medical-Dental Clinic** | real-project IFC (Revit), spaces/doors/windows | CC BY 4.0 (folder READMEs; originally NIBS common BIM files) | yes | yes, with attribution | **test_ifc** (real geometry) |
| Community-Sample-Test-Files: **Schependomlaan** | real Dutch housing project, IFC + schedules | "permission ... for scientific and academic purposes" (README), no open licence | research only | no (do not publish renders) | test only, not built yet |
| IfcOpenShell/files, Open IFC Model Repository (Auckland) | assorted IFC | not stated | unclear | no | skip |
| OpeningDesign projects | architectural projects (IFC/BIM) on GitHub | CC BY-SA 4.0 | yes | yes, share-alike | candidate |
| **Swiss Dwellings** (Archilyse, Zenodo 7070952) | 42k apartments, walls/doors/windows/rooms/fixtures as WKT | CC BY 4.0 | yes | yes, with attribution | **best real-geometry training source**; zenodo.org is not on this environment's allowlist |
| **ResPlan** (17k residential plans, vector + graph) | walls/doors/windows/rooms, 17 room types | data CC BY 4.0, code MIT | yes | yes, with attribution | candidate; ships as a Python pickle (loading needs an OK, see below) |
| CubiCasa5K | 5k raster plans + SVG annotations | CC BY-NC 4.0 | research only | non-commercial only | real-drawing test only |
| FloorPlanCAD | CAD drawings + symbol labels | CC BY-NC 4.0 | research only | non-commercial only | real-drawing test only |
| ArchCAD-400K | 400k CAD sheet crops, panoptic symbols | *unverified* | ? | ? | check before use |
| PID2Graph | P&IDs + graphs | *unverified* | ? | ? | other domain |
| ezdxf | DXF library (no data) | MIT | n/a | n/a | could write DXF exports |
| Caltrans Standard Plans | vector PDF sheets | (c) Caltrans, all rights reserved | no | no | real-drawing test only |

Decision used for the dataset: **train only on our generator** (fully redistributable); real building geometry
(IFC Duplex + Clinic) and real drawings stay test-only. Swiss Dwellings / ResPlan are the natural next step to add
real layouts to *training* (CC BY 4.0), rendered by our renderer.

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
