# Research workbench (GUI)

One Gradio app for the whole J2 loop: make drawings and QA, measure models, read training logs, label errors,
and (later) demo compliance checking.

```bash
pip install gradio pandas matplotlib shapely ifcopenshell pymupdf
python -m d2u.workbench            # http://127.0.0.1:7860
python -m d2u.workbench --share    # Colab / remote server: prints a public *.gradio.live link
```

Windows: double-click `tools/workbench_windows.bat` (creates `.venv` on the first run).
Colab: `notebooks/08_workbench.ipynb`.

Everything the app writes goes to `work/workbench/` (override with `D2U_WORK`).

## Tabs

| Tab | Status | What it does | Code |
|---|---|---|---|
| 1 Studio | working | Synthetic plan / Duplex IFC / uploaded IFC → sheet PNG + semantic SVG GT. Knobs: scale (px/m), text px, density, line width, schedule, legend, presets. Rule QA (14 templates), click an item to see evidence highlighted + oracle crop. Scale ladder. Counterfactual edit (remove door, door width, remove window, corridor width) with before/after/diff and the answers that flip. Batch of seeds for the leave-one-plan-out shortcut check. Export an item set (zip: PNG + SVG per plan and per ladder scale, qa.json with images/text_px/crop_box per item, manifest). | `d2u/workbench/studio.py` on `d2u/qagen` |
| 2 Diagnostics | working | **Run models on an item set**: Studio exports (conditions `full@1.00 / full@0.50 / ... / crop / text / cf`) or the built-in ADA / Caltrans (v1, v2) diagnostics; runners `baseline:majority`, `hf:<model>` local, `openrouter:<model>` with a USD cap; resumable; results auto-loaded) and a viewer that loads result JSONL (`data/diag/results`, `work/workbench/results`, Drive `diag/`, or upload): model × dataset:level × condition table, `cf_pair` (and `cf_pair_flipped`: only pairs whose answer the edit changed), answer-bias warning (levels the majority guess already solves), heatmap, **accuracy vs annotation text px** (from the scale ladder; dotted = oracle crop). | `d2u/workbench/results.py` on `d2u/diag.py` formats |
| 3 Runs | viewer | Any `RunLogger` folder: metric curves (overlay runs), REPORT.md, config, rollout sample images per step. | `d2u/workbench/runs.py` |
| 4 Error gallery | working | Wrong answers from tab 2, shows what the model saw (ADA crops, Caltrans sheets incl. crop/cf conditions, qagen sheets), error-type labels → `work/workbench/error_labels.jsonl`. | `results.item_image` |
| 5 Compliance | working | Rule thresholds (door width, corridor clear width, doors to outside, windows) on the Studio plan → oracle verdicts with violations marked on the sheet; "Ask model" poses the same rules on the sheet image and reports agreement with the oracle. | `d2u/workbench/compliance.py` |

## Design rules

- Logic lives in plain functions (`studio.py`, `results.py`, `runs.py`) so notebooks and tests reuse it; `app.py` is only wiring.
- All result files keep the row shape `model, id, cond, level, pred, gold, ok`; new runners should write that.
- The GUI never runs paid APIs or training without an explicit button press and a visible budget/target.

## Roadmap (next slices)

1. Runs: launch on Colab / GPU server and follow progress.
2. Error gallery: Claude pre-labels, human confirms; export figure panels for the paper.
3. Compliance: uploaded drawings (no oracle) and the trained local adapter as a model choice.
