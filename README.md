# Draw to Understand (PoC)

**Dimension-aware verifiable rewards for teaching vision-language models to interpret building-code figures.**

Building-code figures (ADA, Singapore BCA, …) carry requirements that the text does not restate: which point a
dimension is measured from, whether a clearance is on the pull side, what the centerline datum is. Current VLMs read
the *numbers* well but often bind them to the wrong thing. This repository tests one idea:

> Train a small open VLM with RL on a **proxy task** (convert the figure into a *semantic* SVG) using rewards that a
> program can verify (render overlay, dimension consistency, dimension→element binding), and check whether that makes
> the model better at **reading** drawings: answering drawing questions and compliance judgements *without* drawing.

The SVG is the training signal, not the product.

```mermaid
flowchart LR
  A[parametric ADA-style figures<br/>+ exact GT SVG + QA] --> B[SFT warm-up<br/>image → D2U-SVG]
  B --> C{GRPO}
  C -->|render + dimcons + value + bind| D[grpo_full]
  C -->|render only| E[grpo_render]
  C -->|QA answer reward| F[grpo_qa]
  B -->|more SFT, same compute| G[sft_more]
  D & E & F & G --> H[direct QA transfer test<br/>ID · OOD style · unseen family]
```

## Notebooks (run in order, cell by cell)

| # | notebook | runtime | GPU | output |
|---|---|---|---|---|
| 01 | [synthetic data](notebooks/01_synthetic_data.ipynb) | ~1 min | no | `data/<split>/` images + GT SVG + QA |
| 02 | [reward sanity checks](notebooks/02_rewards_sanity.ipynb) | ~1 min | no | perturbation heatmap, hacking-guard checks |
| 03 | [zero-shot baseline + SFT warm-up](notebooks/03_baseline_and_sft.ipynb) | ~1 h (A100) | yes | `runs/base`, `runs/sft/adapter` |
| 04 | [GRPO with verifiable rewards](notebooks/04_grpo.ipynb) | ~2 h per run (A100) | yes | `runs/<experiment>/` curves, samples, adapter |
| 05 | [transfer evaluation](notebooks/05_transfer_eval.ipynb) | ~15 min per checkpoint | yes | `runs/eval/REPORT.md` |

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
(`wall`, `clear-floor-space`, `door`, `toilet`, `centerline`, `grab-bar`, …) and dimensions as

```xml
<g class="dim" data-value="455" data-from="sw#tr" data-to="cl#p1">
  <line x1="62" y1="40" x2="128" y2="40"/><text x="95" y="36">455</text>
</g>
```

`data-from/data-to` name *what* is measured (`element#anchor`). The renderer (`d2u/render.py`) derives all styling from
semantics and draws extension lines from those references, so a wrong binding is visible in the overlay.

## Rewards (`d2u/rewards.py`)

| term | needs GT? | checks |
|---|---|---|
| `format` (gate) | no | XML parses; whitelisted tags/attributes only; no `<image>`, base64, `style`, `path`, `transform`; size/coordinate limits |
| `render` | no | ink-pixel F-score (3 px tolerance) between render(prediction) and the **input image** |
| `dimcons` | no | text == `data-value`; value ≈ length × scale; the dimension line spans the anchors it references |
| `value` | yes | written numbers match the ground truth (F1) |
| `bind` | yes | each GT dimension is attached to the right element class and point |

`render` is an F-score over ink, not pixel MSE, which avoids the *white-background collapse* reported by SymVAE
(arXiv 2512.03126): an empty SVG scores exactly 0. `render` and `dimcons` need only the raster image, so they can be
computed on real ADA figures that have no ground-truth SVG.

![perturbation heatmap](docs/figures/perturbation_heatmap.png)

Notebook 02 shows the key motivation: a **wrong binding** barely changes the render reward (0.98 vs 0.99),
so pixel rewards alone cannot teach *what* a dimension measures. The `bind` and `dimcons` terms do.

## Data (`d2u/synth.py`)

![gallery](docs/figures/gallery.png)

Five ADA-style families (clear floor space 305.3, door maneuvering clearance 404.2, water-closet centerline 604.2,
ramp 405.2, grab bar 604.5). Values are sampled so about half the figures violate the rule, so prior-driven answers
score about 50 %. Splits: `train` (2000), `val`, `test_id`, `test_ood_style` (heavier lines, larger font, blur, noise),
`test_ood_family` (grab bars, never trained on).

## Reading results (for humans and for Claude)

Every run writes plain files: `config.json`, `metrics.jsonl` (one line per step), `samples/step_XXXXX/`
(best/median/worst overlays + raw completions), and a `REPORT.md` with tables and figure links.
To discuss a run, share its `REPORT.md` (+ `figures/`).

## Status and next steps

This is a proof of concept. Known gaps before a paper-grade experiment:
- real figures: semi-automatic GT SVG from the vector BCA figures; label-free rewards on raster ADA figures;
- external transfer sets (e.g. DrawingVQA, ArchPlanVQA, DesignQA rule compliance);
- faster rollouts (vLLM) to afford more GRPO steps and seeds; multiple seeds per condition;
- reward ablations beyond `render` vs `full` (drop `bind`, drop `dimcons`).

## Layout
```
d2u/        schema.py render.py synth.py rewards.py perturb.py vlm.py train.py viz.py logger.py stats.py
notebooks/  01–05 (generated from tools/build_notebooks.py)
tests/      unit tests + tiny-model smoke test
tools/      notebook builder, tiny Qwen-VL builder
```
