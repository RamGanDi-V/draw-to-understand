# Plan-drawing dataset (draft v0, 2026-12-11)

Build: `python -m d2u.qagen.dataset --out work/plan_ds --train 6000 --val 300 --test 600 --ood 300 --workers 4 --ifc-src work/sources/ifc`
(CPU, about 3 min, deterministic) · report: `python -m d2u.qagen.ds_report --root work/plan_ds` · notebook: `notebooks/08_plan_dataset.ipynb`

## What one sample is

* `image_path`: grayscale PNG **rendered from** `svg` (plan-SVG v0, `d2u/qagen/plansvg.py`), so render(GT) == image
* `svg`: compact semantic SVG (wall centre lines, doors with tag/width/fire rating/swing, windows, symbols, room
  labels, dimensions, grid). Style (tags, ticks, legend, door schedule) is derived by the renderer.
* `qa`: up to 10 questions, answers computed from the building model by rules (14 templates, levels L1 count,
  L2 bind, L3 cross-reference / topology, L4 rule compliance with the threshold stated in the question).
  Each item has `q` (with its answer-format instruction), `a`, `kind`, `template`, `level`, `evidence`.
* 25 % of drawings have a **counterfactual twin** (`pair_id`, `edit`): remove a door, change a door width, remove a
  window, add a symbol, or change the corridor width. The twin re-asks the same questions; `flipped` marks the
  answers that changed (each pair carries up to 3 guaranteed flips).

## Splits and sizes (v0 build)

| split | drawings | twins | QA | twin QA (flipped) | SVG chars p50 / p90 | px per m p10-p90 | constant-guess acc. | text-only prior acc. |
|---|---|---|---|---|---|---|---|---|
| train | 6,000 | 1,496 | 62,736 | 13,837 (3,090) | 3,704 / 4,307 | 22-51 | 0.22 | - |
| val | 300 | 78 | 3,043 | 698 (162) | 3,753 / 4,305 | 21-51 | 0.22 | 0.22 |
| test_iid | 600 | 147 | 6,130 | 1,365 (318) | 3,724 / 4,299 | 21-50 | 0.22 | 0.22 |
| test_ood_style (outline walls, 5-8 px text, 1024-1280 px) | 300 | 86 | 3,388 | 846 (204) | 5,019 / 10,214 | 36-68 | 0.20 | 0.20 |
| test_ood_size (12-18 rooms) | 300 | 78 | 3,138 | 699 (138) | 5,999 / 16,016 | 11-47 | 0.21 | 0.20 |
| test_ifc (Duplex + Clinic, 2 storeys each, 3 styles) | 12 | 0 | 144 | - | 66,060 / 96,310 | 30-40 | 0.39 | 0.27 |

QA per level (train): L1 13.8k, L2 14.2k, L3 9.7k, L4 11.2k. Families: corridor 2,963 / cluster 3,037.
Canvas 512/640/768/896/1024 px about 1.2k each; density 0/1/2 = 1.2k/2.4k/2.4k. About 2.0 characters per Qwen
token, so train SVGs are about 1.9k tokens at p50 (budget 4.1k chars; the floor is shrunk until it fits).

## Anti-shortcut measures

1. Answers balanced per (template, question text with ids masked): room names and rule thresholds stay in the key,
   so "a corridor has no windows" or "815 mm doors pass" cannot be learned from text. Yes/no is exactly 50/50 per key.
2. Room numbers and door tags start at random offsets (101/141/201/341..., D01/D11/D101...), so ids carry no prior.
3. Questions whose evidence is not drawn (density 0, no schedule panel) or whose readable mark overlaps another mark
   are dropped (occlusion check on rendered boxes).
4. No-image checks: constant guess and a text-only prior learned on train (table above) are both about 0.22 on
   test_iid. Qwen3-VL-2B-Instruct **without the image** (CPU, 240 test_iid questions, 15-30 per template): 0.19
   overall, below the constant guess. Two yes/no rule templates sit above chance (rule_door_width 11/15,
   rule_corridor_clear 10/15); with n=15 this is weak evidence, but re-check with a larger sample on GPU
   (notebook 08 section 5) before trusting them.

## Render reward sanity (val, mean of 60 drawings)

| SVG | reward |
|---|---|
| GT | 1.000 |
| one door tag wrong | 0.999 |
| one dimension value wrong | 1.000 |
| one door missing | 0.991 |
| walls shifted 4 px | 0.928 |
| 10 % of elements dropped | 0.961 |
| empty SVG (panel only) | 0.050 |

The render reward is nearly blind to semantic errors in text (tags, values): those cost a handful of pixels.
This is the expected gap between render-reward and answer-reward training.

## Licences

Training data is 100 % our generator (redistributable). test_ifc uses buildingSMART community sample files
(Duplex Apartment, Medical-Dental Clinic), CC BY 4.0 with attribution. See `docs/qagen_sources.md`.
