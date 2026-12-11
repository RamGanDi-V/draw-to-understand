# Draw to Understand (PoC)

**Dimension-aware verifiable rewards for teaching vision-language models to interpret building-code figures.**

Building-code figures (ADA, Singapore BCA, …) carry requirements that the text does not restate: which point a
dimension is measured from, whether a clearance is on the pull side, what the centerline datum is. Current VLMs read
the *numbers* well but often bind them to the wrong thing. This repository tests one idea:

> **Main idea.** While an RL loop pushes a VLM to close the gap between a drawing and the render of the SVG it
> writes for that drawing, the model has to look at every line, symbol and number. The hypothesis is that this makes
> it **read** drawings better: answer drawing questions and compliance judgements *without* drawing.

The SVG is the training signal, not the product. The training reward is just the drawing-render gap
(ink-overlay F-score, gated by schema validity). It needs no labels, so it also runs on real raster figures.

```mermaid
flowchart LR
  A[hard ADA-style figures<br/>+ real ADA figures] --> B[SFT warm-up<br/>image → D2U-SVG]
  B --> C{GRPO}
  C -->|reward = render gap| D[grpo_render]
  C -->|answer correctness| F[grpo_qa]
  B -->|more SFT, same updates| G[sft_more]
  D & F & G --> H[zero-shot QA transfer<br/>synthetic ID/OOD · real ADA · real BCA]
```

The decisive comparison is `grpo_render` vs `sft_more` (is it just more training?) vs `grpo_qa` (is direct answer
RL simply better?), evaluated zero-shot on drawing QA, including real ADA and BCA figures no checkpoint was trained on.
Extensions: `grpo_render_real` (adds unlabelled real ADA figures to the RL pool, QA figures held out) and
`grpo_render_dimcons` (ablation with a light dimension-consistency term).

## Workbench GUI

`python -m d2u.workbench` opens a local web app with five tabs: drawing difficulty studio (render + rule QA +
counterfactual edits), model diagnostics, training run viewer, error gallery with labels, compliance demo (planned).
Windows: `tools/workbench_windows.bat`; Colab: `notebooks/08_workbench.ipynb`. Details: [docs/workbench.md](docs/workbench.md).

## Notebooks

Either run `00_run_all` top to bottom, or run 01–05 in order (same code, more explanation and plots).

`00_run_all` has two switches in its first cell:
* `TRAIN_MODE`: which parameters are trained. `lora_lm` (LoRA on the language model, default), `lora_lm_vis`
  (LoRA on the language model + vision encoder + vision-language merger) or `full` (all weights; bf16 with 8-bit
  AdamW and stochastic rounding so it fits a 24 GB L4 next to vLLM). Each mode writes to its own folder
  (`runs/`, `runs_lora_lm_vis/`, `runs_full/`); data, steps, rewards and evaluation are identical. Evaluation adds a
  small MME subset (general yes/no VQA) as a forgetting check.
* `USE_VLLM`: rollouts and evaluation are generated with vLLM (weights of the current policy, LoRA merged, are
  copied into vLLM before every generation; vLLM sleeps during backward passes). `False` falls back to
  `model.generate`.

| # | notebook | runtime | GPU | output |
|---|---|---|---|---|
| 00 | [**run everything in one notebook**](notebooks/00_run_all.ipynb) | L4 or A100; vLLM rollouts; time per step is logged (`time/*` in metrics.jsonl) | yes | all of the below; resumable after disconnects |
| 01 | [data: hard synthetic + real ADA/BCA](notebooks/01_synthetic_data.ipynb) | ~3 min | no | `data/<split>/` images + GT SVG + QA |
| 02 | [the render reward: what it sees and misses](notebooks/02_rewards_sanity.ipynb) | ~1 min | no | perturbation heatmap, hacking-guard checks |
| 03 | [zero-shot baseline + SFT warm-up](notebooks/03_baseline_and_sft.ipynb) | ~1 h (A100) | yes | `runs/base`, `runs/sft/adapter` |
| 04 | [GRPO: closing the drawing-SVG gap](notebooks/04_grpo.ipynb) | ~2–3 h per run (A100) | yes | `runs/<experiment>/` curves, samples, adapter |
| 05 | [transfer evaluation](notebooks/05_transfer_eval.ipynb) | ~15 min per checkpoint | yes | `runs/eval/REPORT.md` |
| 06 | [diagnostic: do VLMs fail on dense regulatory drawings? (Caltrans standard plans)](notebooks/06_diagnostic_caltrans.ipynb) | ~1 h per 2B model on CPU, minutes on GPU | optional | `diag/*.jsonl`, level × condition heatmap |

Notebooks 01–02 are committed with their outputs. 03–05 need a GPU and are committed clean.

### Google Colab
1. Open a notebook from GitHub in Colab (File → Open notebook → GitHub; tick *include private repos* while the repo is private).
2. Runtime → Change runtime type → **A100** (or L4). T4 has no bf16 and is not supported.
3. While the repo is private, add a GitHub token as Colab secret `GH_TOKEN` (🔑 icon) so the setup cell can clone it.
4. Run the setup cell: it mounts Drive and writes everything to `MyDrive/draw-to-understand/`, so runs survive disconnects.

Default model: `Qwen/Qwen3-VL-2B-Instruct` (set `D2U_MODEL` or edit the GPU cell; `Qwen/Qwen2.5-VL-3B-Instruct` also works).

### Locally / CI
```bash
pip install torch torchvision -r requirements.txt
python -m pytest tests/ -q                                   # reward + schema unit tests (CPU)
python tools/make_tiny_qwen.py qwen3 /tmp/tiny/qwen3          # random tiny Qwen3-VL, no download
python tests/smoke_tiny_model.py /tmp/tiny/qwen3              # SFT -> GRPO -> eval end to end on CPU
D2U_SMOKE=1 D2U_MODEL=/tmp/tiny/qwen3 jupyter nbconvert --execute notebooks/0*.ipynb  # every notebook, tiny sizes
```

## The proxy task: D2U-SVG

A deliberately small SVG dialect (`d2u/schema.py`): `rect/line/circle/polyline` with a semantic `class`
(`wall`, `clear-floor-space`, `door`, `toilet`, `centerline`, `handrail`, `wheelchair`, `vehicle`, `leader`, …) and dimensions as

```xml
<g class="dim" data-value="455" data-from="sw#tr" data-to="cl#p1">
  <line x1="62" y1="40" x2="128" y2="40"/><text x="95" y="36">455</text>
</g>
```

Hard figures add `data-qual` (min / max / range / var), `data-upper` for ranges, and a second text line for ADA's
millimetres under inches; `data-value` is always mm. Symbols (wheelchair, vehicle, person, lavatory) are stored as a
semantic box and drawn by the renderer, so the SVG stays short.
`data-from/data-to` name *what* is measured (`element#anchor`). The renderer (`d2u/render.py`) derives all styling from
semantics and draws extension lines from those references, so a wrong binding is visible in the overlay.

## Reward (`d2u/rewards.py`)

**Training reward = `format` gate × `render`.**

| term | needs GT? | role | checks |
|---|---|---|---|
| `format` | no | gate | XML parses; whitelisted tags/attributes only; no `<image>`, base64, `style`, `path`, `transform`; size/coordinate limits |
| `render` | no | **reward** | ink-pixel F-score (3 px tolerance) between render(prediction) and the **input image** |
| `dimcons` | no | ablation only | text == `data-value`; value ≈ length × scale; the dimension line spans the anchors it references |
| `value` | yes | diagnostic | written numbers match the ground truth (F1) |
| `bind` | yes | diagnostic | each GT dimension is attached to the right element class and point |

`render` is an F-score over ink, not pixel MSE, which avoids the *white-background collapse* reported by SymVAE
(arXiv 2512.03126): an empty SVG scores exactly 0.

![perturbation heatmap](docs/figures/perturbation_heatmap.png)

Notebook 02 states the limit of the signal openly: the render reward drops for missing or misplaced geometry and for
every hack, but barely moves for a wrong number or a wrong binding (a few pixels). Whether chasing pixel agreement
over many figures still teaches the model to read numbers and datums is exactly what notebook 05 measures, and the
logged `value` / `bind` diagnostics show whether they improve as a side effect.

## Data

![gallery](docs/figures/gallery.png)

| source | format | size | ground truth | role |
|---|---|---|---|---|
| synthetic easy (`d2u/synth.py`) | generated | unlimited | full D2U-SVG + QA | warm-up, sanity checks |
| synthetic hard (`d2u/synth_hard.py`) | generated, ADA drawing conventions | unlimited | full D2U-SVG + QA | SFT + RL, ID / OOD-style / held-out-family tests |
| ADA 2010 Standards (DOJ PDF) | raster | 133 figures, 158 panels (`data/real/ada/`) | no SVG; 40 hand-written QA (`data/real/ada_qa.json`) | real transfer test, label-free rewards |
| Singapore BCA Code on Accessibility 2025 | vector PDF | 81 figures (extracted at runtime) | shapes, text positions and written numbers extracted automatically; 8 hand-written QA | real transfer test, `value` reward GT |

**What cannot get ground truth automatically:** element classes and dimension bindings on real figures. ADA figures
are raster, so even their geometry would need manual tracing; BCA figures give exact geometry and text, but which
line is a wall and which point a dimension attaches to needs human labels. Some BCA text is stored as outlines, so
the text extraction is incomplete.

**Hard synthetic families**, each modelled on real ADA figures: `wc_multiview` (604.2 + 604.5.1 + 609.4, plan and
elevation on one sheet, centerline vs bowl-edge datum), `door_panels` (404.2.4.1, lettered pull/push panels in random
order, different units per panel), `parking` (502, vehicles, stippled aisle, counting), `reach` (308.2.2, conditional
rule), `ramp_elev` (405 + 505.10.1, elevation + plan, sometimes NOT TO SCALE with an exaggerated slope), and held-out
`alcove` (305.7). They follow ADA conventions: inches over millimetres, vertical text, leaders for short dimensions,
solid poché walls, wheelchair and vehicle symbols, general notes. Compliance labels are balanced (about 50 % yes).

**Splits:** `train` (3000, half easy half hard), `val`, `test_easy`, `test_hard`, `test_ood_style` (scanned look),
`test_ood_family` (alcoves), `real_ada`, `real_bca`.

**Licences:** ADA 2010 Standards are a U.S. federal work (public domain), so the crops are committed. BCA figures are
© BCA Singapore and are not committed; notebook 01 extracts them from the PDF at runtime.

![BCA auto GT](docs/figures/bca_autogt.png)

## Reading results (for humans and for Claude)

Every run writes plain files: `config.json`, `metrics.jsonl` (one line per step), `samples/step_XXXXX/`
(best/median/worst overlays + raw completions), and a `REPORT.md` with tables and figure links.
To discuss a run, share its `REPORT.md` (+ `figures/`).

## Status and next steps

This is a proof of concept. Known gaps before a paper-grade experiment:
- real figures: manual class/binding labels for a subset of BCA figures (geometry and text are already extracted); RL on raster ADA figures with label-free rewards;
- more hand-written QA on real figures (now 40 ADA + 8 BCA items);
- external transfer sets (e.g. DrawingVQA, ArchPlanVQA, DesignQA rule compliance);
- faster rollouts (vLLM) to afford more GRPO steps and seeds; multiple seeds per condition;
- reward ablations beyond `render` vs `full` (drop `bind`, drop `dimcons`).

## Layout
```
d2u/        schema.py render.py synth.py synth_hard.py real.py rewards.py perturb.py vlm.py train.py viz.py logger.py stats.py
data/real/  ADA crops (public domain) + hand-written QA for ADA and BCA figures
notebooks/  01–05 (generated from tools/build_notebooks.py)
tests/      unit tests + tiny-model smoke test
tools/      notebook builder, tiny Qwen-VL builder
```
