# ADA figure QA v2 (de-biased evaluation set)

`data/real/ada_qa_v2.json` replaces `data/real/ada_qa.json` (v1) as the reference ADA set for
all comparisons. v1 is kept unchanged so earlier numbers stay reproducible.

## Why v1 had to be replaced

* **Answer-position bias.** All 8 multiple-choice golds in v1 were `A`, and 4 of 5 yes/no golds
  were `no`. A model that always answers `A` / `no` scores 1.00 on bind and 0.80 on comply
  without looking at the figure.
* **Parser bias toward `A`.** `vlm.parse_answer(kind="choice")` took the first standalone
  `a`/`b`/`c` in the lower-cased answer, so the English article "a" ("it is **a** horizontal
  extension") was read as option A. Combined with all-`A` golds this inflated choice accuracy.
  Fixed in `d2u/vlm.py` (`_parse_choice`: bare/leading letter, then `answer: X`, then the first
  standalone capital A-D).
* **Text-only answerability.** Open models answer some ADA items without the figure (the
  regulation text is in their training data), so those items measure memory, not reading.

## What v2 is

73 items on 20 figures (v1: 40). Same item fields as v1 (`file, figure, type, kind, unit, tags,
q, a`), so `d2u.train.eval_qa`, `real.build_real_split` and the workbench read it unchanged.
Added fields: `id` (stable, e.g. `ada-604.2-1`), `options` (choice), `v1_index`, `origin`
(`v1` | `v1-reworded` | `v2-new`), `blind` (per-model text-only stats), `image_required`.

| change | detail |
|---|---|
| choice items | 8 v1 items re-ordered + 10 new; every item has 3 options; golds A/B/C = 6/6/6 |
| yes/no items | 5 v1 + 19 new paired counterfactuals (one passing and one failing case per figure where possible); yes/no = 12/12 |
| count items | 4 new (`unit: "count"`, exact match) |
| number items | 26 v1 value items unchanged (question and gold identical) |

New items were written from the dimensions printed on the figure and checked against the
image by hand (2026-12-11). Gold letters are assigned by a seeded shuffle in
`tools/build_ada_qa_v2.py` (deterministic).

## Text-only filter (`image_required`)

`tools/ada_blind_probe.py` asks each item **without the figure** and samples 16 answers per
item (temperature 0.7, top-p 0.8; Qwen3-VL-2B-Instruct and Qwen3-VL-4B-Instruct, CPU, bf16).
Choice items are asked under all 6 option orders (cycled over the samples), so letter-position
bias cancels. An item is **answerable without the figure** if, for any probe model, its blind
accuracy is above that model's own answer bias with one-sided binomial p < 0.01:

* choice: chance 1/3 over the samples that gave a letter;
* yes/no: the model's rate of saying the gold label on the *other* yes/no items
  (Qwen 2B says "yes" 97 % of the time, 4B 79 %);
* number: the model's rate of giving the gold number on the *other* number items, floor 0.05
  (both models over-produce 12 and 36).

`image_required = false` marks those items. `data/real/ada_qa_v2_core.json` is the
image-required subset (55 items) as a drop-in file. Raw samples are in
`data/real/ada_qa_v2_blind/<model>.jsonl`.

**How to report:** give ALL (73) and CORE (55). A gain that shows on ALL but not on CORE is
regulation recall, not drawing reading. The flag is a lower bound on memorisation: larger and
frontier models know more of the ADA, so run their own text-only condition (workbench
`text` condition) before quoting CORE for them.

## Numbers

### Majority-answer baseline (always give the most common gold)

| group | v1 n | v1 majority | v2 n | v2 majority | v2 image_required n | majority |
|---|---|---|---|---|---|---|
| kind=choice | 8 | 1.00 (`A`) | 18 | 0.33 (`C`) | 11 | 0.36 (`C`) |
| kind=num | 27 | 0.15 (`60`) | 31 | 0.13 (`60`) | 22 | 0.14 (`60`) |
| kind=yesno | 5 | 0.80 (`no`) | 24 | 0.50 (`no`) | 22 | 0.55 (`yes`) |
| type=bind | 7 | 1.00 (`A`) | 17 | 0.35 (`C`) | 10 | 0.40 (`C`) |
| type=comply | 5 | 0.80 (`no`) | 24 | 0.50 (`no`) | 22 | 0.55 (`yes`) |
| type=count | 1 | 1.00 (`3`) | 5 | 0.40 (`3`) | 3 | 0.33 (`3`) |
| type=symbol | 1 | 1.00 (`A`) | 1 | 1.00 (`B`) | 1 | 1.00 (`B`) |
| type=value | 26 | 0.15 (`60`) | 26 | 0.15 (`60`) | 19 | 0.16 (`60`) |

### Sampled text-only (blind) accuracy, mean over items

| group | n | Qwen3-VL-2B-Instruct blind acc | Qwen3-VL-2B-Instruct answerable | Qwen3-VL-4B-Instruct blind acc | Qwen3-VL-4B-Instruct answerable | image_required |
|---|---|---|---|---|---|---|
| kind=choice | 18 | 0.29 | 1 | 0.50 | 6 | 11/18 |
| kind=num | 31 | 0.05 | 0 | 0.21 | 9 | 22/31 |
| kind=yesno | 24 | 0.48 | 0 | 0.49 | 2 | 22/24 |
| type=bind | 17 | 0.28 | 1 | 0.50 | 6 | 10/17 |
| type=comply | 24 | 0.48 | 0 | 0.49 | 2 | 22/24 |
| type=count | 5 | 0.01 | 0 | 0.40 | 2 | 3/5 |
| type=symbol | 1 | 0.46 | 0 | 0.50 | 0 | 1/1 |
| type=value | 26 | 0.06 | 0 | 0.18 | 7 | 19/26 |
| ALL | 73 | 0.25 | 1 | 0.37 | 17 | 55/73 |

### Items answerable without the figure

- `ada-604.2-2` (num, gold `18`; blind Qwen3-VL-2B-Instruct 0.00 vs chance 0.05, Qwen3-VL-4B-Instruct 0.69 vs chance 0.07): For wheelchair accessible water closets (panel a), what is the maximum distance from the s
- `ada-307.4-2` (choice, gold `A`; blind Qwen3-VL-2B-Instruct 0.62 vs chance 0.33, Qwen3-VL-4B-Instruct 0.81 vs chance 0.33): What does X measure in this figure? Answer A (the vertical clearance from the floor to the
- `ada-307.4-3` (yesno, gold `no`; blind Qwen3-VL-2B-Instruct 0.19 vs chance 0.05, Qwen3-VL-4B-Instruct 0.56 vs chance 0.20): Under a stair with 70 inches of headroom, a barrier has its leading edge 30 inches above t
- `ada-308.2.2-2` (num, gold `48`; blind Qwen3-VL-2B-Instruct 0.00 vs chance 0.05, Qwen3-VL-4B-Instruct 0.62 vs chance 0.05): For a forward reach over an obstruction 18 inches deep, what is the maximum high reach, in
- `ada-404.2.3-1` (choice, gold `B`; blind Qwen3-VL-2B-Instruct nan vs chance 0.33, Qwen3-VL-4B-Instruct 1.00 vs chance 0.33): For the hinged door in panel (a), the 32 min clear width is measured from the face of the 
- `ada-404.2.3-2` (num, gold `3`; blind Qwen3-VL-2B-Instruct 0.06 vs chance 0.05, Qwen3-VL-4B-Instruct 1.00 vs chance 0.05): How many door types are shown in this figure?
- `ada-305.7.1-1` (num, gold `36`; blind Qwen3-VL-2B-Instruct 0.38 vs chance 0.24, Qwen3-VL-4B-Instruct 1.00 vs chance 0.34): When the alcove depth X is more than 24 inches, what minimum alcove width does the figure 
- `ada-502.2-2` (num, gold `96`; blind Qwen3-VL-2B-Instruct 0.00 vs chance 0.05, Qwen3-VL-4B-Instruct 0.38 vs chance 0.05): What is the minimum width of a car parking space (panel a), in inches?
- `ada-505.10.1-2` (choice, gold `C`; blind Qwen3-VL-2B-Instruct 0.69 vs chance 0.33, Qwen3-VL-4B-Instruct 0.06 vs chance 0.33): How is the 12 min handrail extension measured? Answer A (along the slope of the ramp), B (
- `ada-404.2.4.1(b)-1` (num, gold `48`; blind Qwen3-VL-2B-Instruct 0.06 vs chance 0.05, Qwen3-VL-4B-Instruct 0.38 vs chance 0.05): Front approach, push side: what is the minimum depth of the maneuvering clearance, in inch
- `ada-404.2.4.1(c)-1` (num, gold `12`; blind Qwen3-VL-2B-Instruct 0.44 vs chance 0.34, Qwen3-VL-4B-Instruct 0.81 vs chance 0.10): Front approach, push side, door with closer and latch: what is the minimum clearance beyon
- `ada-405.7-1` (num, gold `60`; blind Qwen3-VL-2B-Instruct 0.00 vs chance 0.05, Qwen3-VL-4B-Instruct 0.56 vs chance 0.05): What is the minimum landing length in the direction of travel for a straight ramp, in inch
- `ada-502.2-4` (choice, gold `C`; blind Qwen3-VL-2B-Instruct 0.50 vs chance 0.33, Qwen3-VL-4B-Instruct 0.81 vs chance 0.33): Which parking space in the figure is wider? Answer A (the car space (a)), B (they are the 
- `ada-304.3.2-4` (choice, gold `B`; blind Qwen3-VL-2B-Instruct 0.31 vs chance 0.33, Qwen3-VL-4B-Instruct 1.00 vs chance 0.33): What does each 12 min dimension measure? Answer A (the width of the base), B (how far each
- `ada-306.2-2` (choice, gold `B`; blind Qwen3-VL-2B-Instruct 0.33 vs chance 0.33, Qwen3-VL-4B-Instruct 0.88 vs chance 0.33): In the plan (b), what does the 17-25 dimension measure? Answer A (the height of the toe cl
- `ada-405.7-2` (choice, gold `A`; blind Qwen3-VL-2B-Instruct 0.50 vs chance 0.33, Qwen3-VL-4B-Instruct 1.00 vs chance 0.33): In the straight ramp (a), how wide must a landing be? Answer A (at least as wide as the ra
- `ada-308.2.2-5` (yesno, gold `no`; blind Qwen3-VL-2B-Instruct 0.00 vs chance 0.05, Qwen3-VL-4B-Instruct 1.00 vs chance 0.18): A control is reached forward over an obstruction 22 inches deep and is mounted 46 inches h
- `ada-405.7-5` (num, gold `2`; blind Qwen3-VL-2B-Instruct 0.00 vs chance 0.05, Qwen3-VL-4B-Instruct 1.00 vs chance 0.05): How many landings are drawn in the straight ramp (panel a)?

## Reproduce

```bash
python tools/build_ada_qa_v2.py                                   # items (keeps existing blind stats)
python tools/ada_blind_probe.py --model Qwen/Qwen3-VL-2B-Instruct --n 16   # ~20 min on 4 CPU cores
python tools/ada_blind_probe.py --model Qwen/Qwen3-VL-4B-Instruct --n 16   # ~10 min
python tools/ada_blind_probe.py --write                           # flags + core file
python tools/ada_qa_report.py                                     # tables above
python -m pytest tests/test_ada_qa_v2.py -q
```

To evaluate a model on v2 in the notebooks, point `real.build_real_split` at
`data/real/ada_qa_v2.json` (or `_core.json`) instead of `ada_qa.json`.
