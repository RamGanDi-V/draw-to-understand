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
| 1 Studio | working | Synthetic plan / Duplex IFC / uploaded IFC → sheet PNG + semantic SVG GT. Knobs: scale (px/m), text px, density, line width, schedule, legend, presets. Rule QA (14 templates), click an item to see evidence highlighted + oracle crop. Scale ladder. Counterfactual edit (remove door, door width, remove window, corridor width) with before/after/diff and the answers that flip. Batch of seeds for the leave-one-plan-out shortcut check. Export zip (PNG, SVG, qa.json, manifest). | `d2u/workbench/studio.py` on `d2u/qagen` |
| 2 Diagnostics | viewer | Loads result JSONL (`data/diag/results`, `work/workbench/results`, Drive `diag/`, or upload): model × dataset:level × condition table, `cf_pair`, heatmap, all rows. | `d2u/workbench/results.py` on `d2u/diag.py` formats |
| 3 Runs | viewer | Any `RunLogger` folder: metric curves (overlay runs), REPORT.md, config, rollout sample images per step. | `d2u/workbench/runs.py` |
| 4 Error gallery | working | Wrong answers from tab 2, shows what the model saw (ADA crops, Caltrans sheets incl. crop/cf conditions, qagen sheets), error-type labels → `work/workbench/error_labels.jsonl`. | `results.item_image` |
| 5 Compliance | stub | Upload drawing + rules → local model pass/fail with evidence, compared with the rule oracle. | — |

## Design rules

- Logic lives in plain functions (`studio.py`, `results.py`, `runs.py`) so notebooks and tests reuse it; `app.py` is only wiring.
- All result files keep the row shape `model, id, cond, level, pred, gold, ok`; new runners should write that.
- The GUI never runs paid APIs or training without an explicit button press and a visible budget/target.

## Roadmap (next slices)

1. Diagnostics: "run model on item set" (local HF on GPU, OpenRouter with a $ cap) streaming into `work/workbench/results/`; Studio exports become item sets.
2. Studio: annotation-size breakdown curve (accuracy vs text px) from the ladder + a model run.
3. Runs: launch on Colab / GPU server and follow progress.
4. Error gallery: Claude pre-labels, human confirms; export figure panels for the paper.
5. Compliance demo with the trained local model.
