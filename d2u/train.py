"""SFT warm-up, GRPO with verifiable rewards, and evaluation loops.

Deliberately small and explicit (no Trainer classes) so the notebooks show
exactly what is optimised. One GRPO update per sampled batch (on-policy), so
the PPO ratio is 1 and clipping is unnecessary; the loss is the REINFORCE form
with group-relative advantages (Shao et al. 2024; Dr. GRPO length-normalisation
by a constant, Liu et al. 2025)."""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from PIL import Image

from . import vlm
from .logger import RunLogger, md_table
from .rewards import DEFAULT_WEIGHTS, score


def make_optimizer(model, lr):
    """AdamW for LoRA (adapters are fp32). For full fine-tuning the weights are bf16: plain
    AdamW would round updates of ~lr*1 = 1e-6 away (bf16 keeps ~3 significant digits), and
    fp32 master weights do not fit next to vLLM on a 24 GB L4. So use torchao's 8-bit AdamW
    with bf16 stochastic rounding (unbiased in expectation, ~4 GB of state for 2B params)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if params and all(p.dtype == torch.bfloat16 for p in params) and torch.cuda.is_available():
        from torchao.optim import AdamW8bit
        return AdamW8bit(params, lr=lr, weight_decay=0.0, bf16_stochastic_round=True)
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)


def _img(rec):
    """Grayscale, letterboxed to the 512 reward frame (real figures are not square)."""
    im = Image.open(rec["image_abspath"]).convert("L")
    if im.size[0] != im.size[1]:
        from .real import letterbox
        im = letterbox(im, 512)[0]
    return im


def slice_enc(enc, i, j, B):
    """Slice a processor BatchEncoding along the batch (handles flattened pixel_values)."""
    out = {}
    for k, v in enc.items():
        if not torch.is_tensor(v):
            out[k] = v
        elif k in ("pixel_values", "pixel_values_videos") and v.shape[0] != B:
            n = v.shape[0] // B
            out[k] = v[i * n:j * n]
        elif v.shape[0] == B:
            out[k] = v[i:j]
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# SFT
# ---------------------------------------------------------------------------
@dataclass
class SFTConfig:
    steps: int = 300
    batch_size: int = 4
    grad_accum: int = 2
    lr: float = 2e-4
    max_target_tokens: int = 1400
    log_every: int = 10
    seed: int = 0


def sft(model, proc, train_recs, cfg: SFTConfig, logger: RunLogger, target_fn=lambda r: r["svg"],
        prompt_fn=lambda r: vlm.SVG_PROMPT):
    """Teacher-forced next-token loss on the target only (prompt/image tokens masked)."""
    rng = random.Random(cfg.seed)
    dev = next(model.parameters()).device
    opt = make_optimizer(model, cfg.lr)
    vlm.engine_sleep()      # SFT does not generate: give vLLM's memory to training
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / cfg.steps)))
    tok = proc.tokenizer
    eos = tok.eos_token or "<|im_end|>"
    model.train()
    for step in range(cfg.steps):
        tot = 0.0
        for _ in range(cfg.grad_accum):
            batch = [rng.choice(train_recs) for _ in range(cfg.batch_size)]
            enc = vlm.encode(proc, [r["image_abspath"] for r in batch], [prompt_fn(r) for r in batch], dev)
            tgt = tok([target_fn(r) + eos for r in batch], add_special_tokens=False, padding=True,
                      padding_side="right", truncation=True, max_length=cfg.max_target_tokens, return_tensors="pt").to(dev)
            lp = vlm.token_logps(model, enc, tgt["input_ids"], tgt["attention_mask"])
            m = tgt["attention_mask"].float()
            loss = -(lp * m).sum() / m.sum() / cfg.grad_accum
            loss.backward()
            tot += loss.item()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        vlm.mark_updated()
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            rec = logger.log(step, **{"sft/loss": tot, "lr": sched.get_last_lr()[0]})
            print(f"[sft] step {step:4d}  loss {tot:.4f}  ({rec['elapsed_min']} min)")
    return model


# ---------------------------------------------------------------------------
# GRPO
# ---------------------------------------------------------------------------
@dataclass
class GRPOConfig:
    steps: int = 150
    prompts_per_step: int = 2
    group_size: int = 8                 # G completions per prompt
    temperature: float = 1.0
    top_p: float = 1.0
    max_new_tokens: int = 1200
    lr: float = 3e-5                    # 1e-5 barely moved the LoRA in 100 steps (run 2026-12-09)
    loss_norm: str = "token"            # "token": divide by #completion tokens actually generated
                                        # "constant": divide by G*max_new_tokens (Dr. GRPO; weaker per-step update)
    beta: float = 0.0                   # KL to the frozen start policy (0 = off)
    adv_norm: str = "std"               # "std" (GRPO) or "none" (Dr. GRPO)
    reward: str | dict = "render"       # preset name in rewards.DEFAULT_WEIGHTS, or weight dict
    micro_batch: int = 4
    sample_every: int = 10              # save overlays of the current group
    eval_every: int = 20                # greedy render eval on a FIXED val subset (0 = off)
    eval_n: int = 8
    seed: int = 0
    # task="critic" (find-the-error, d2u/critic.py): {kind: weight} or {kind: (weight, [levels])}
    critic_mix: dict | None = None
    critic_options: int | None = None   # name n candidate ids in the prompt (None = any element)
    critic_strict: bool = False         # reward only a bare id (no prose)
    critic_reason: bool = False         # short comparison first, then "Answer: <id>" (needs max_new_tokens ~160)


def _qa_reward(rec_qa, completion):
    pred = vlm.parse_answer(completion, rec_qa["kind"])
    return float(vlm.qa_correct(pred, rec_qa["a"], rec_qa["kind"], rec_qa.get("unit", "mm")))


def _val_render(model, proc, recs, max_new_tokens, weights):
    """Greedy SVG on a fixed set of images -> mean render reward etc. This is the curve to
    watch: the per-step training reward mixes policy change with which 2 images were drawn."""
    out = {}
    bs = 64 if vlm._ENGINE is not None else 4
    for i in range(0, len(recs), bs):
        b = recs[i:i + bs]
        imgs = [_img(r) for r in b]
        texts, _, _ = vlm.generate(model, proc, imgs, [vlm.SVG_PROMPT] * len(b), max_new_tokens=max_new_tokens)
        for r, im, t in zip(b, imgs, texts):
            res = score(t, im, r.get("svg"), r.get("mm_per_unit"), weights)
            for k, v in res.parts.items():
                out.setdefault(k, []).append(v)
            out.setdefault("total", []).append(res.total)
    return {f"val/{k}": float(np.mean(v)) for k, v in out.items()}


def _critic_pick(rec, mix, rng, n_options=None, reason=False):
    """Draw one find-the-error item for a training record (kinds that do not apply are redrawn)."""
    from . import critic
    kinds = list(mix)
    w = [mix[k][0] if isinstance(mix[k], (tuple, list)) else mix[k] for k in kinds]
    for _ in range(20):
        k = rng.choices(kinds, w)[0]
        lv = None
        if isinstance(mix[k], (tuple, list)) and mix[k][1]:
            lv = rng.choice(list(mix[k][1]))
        it = critic.make_item({"svg": rec["svg"], "id": rec.get("id", "?"), "image": None}, k, lv, seed=rng.randrange(1 << 30),
                              allow_none="none" in mix, n_options=n_options, reason=reason)
        if it is not None:
            return it
    raise RuntimeError("no critic item could be made")


def _val_critic(model, proc, items, max_new_tokens=16):
    from . import critic
    texts, _, _ = vlm.generate(model, proc, [it["_img"] for it in items], [it["prompt"] for it in items], max_new_tokens=max_new_tokens)
    ok = [critic.answer_of(t) == it["answer"] for t, it in zip(texts, items)]
    out = {"val/critic_acc": float(np.mean(ok)),
           "val/critic_none_rate": float(np.mean([critic.answer_of(t) == "none" for t in texts]))}
    for k in sorted({it["kind"] for it in items}):
        out[f"val/critic_{k}"] = float(np.mean([o for o, it in zip(ok, items) if it["kind"] == k]))
    return out


def grpo(model, proc, train_recs, cfg: GRPOConfig, logger: RunLogger, task="svg", on_samples=None, val_recs=None):
    """task="svg": proxy task (image -> D2U-SVG) with verifiable layered rewards.
    task="qa"  : control baseline, RL directly on QA answers of the SAME images.
    task="critic": find-the-error (image + possibly corrupted SVG -> wrong element id | none),
                   exact-match reward (d2u/critic.py); val = greedy accuracy on fixed items.
    val_recs   : if given (svg task), a fixed subset is greedily evaluated every cfg.eval_every steps."""
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = next(model.parameters()).device
    opt = make_optimizer(model, cfg.lr)
    if cfg.beta > 0:
        assert hasattr(model, "disable_adapter"), "KL (beta>0) needs a LoRA model (reference = adapter off)"
    E = vlm.eos_ids(proc, model)
    pad = proc.tokenizer.pad_token_id
    G = cfg.group_size
    weights = DEFAULT_WEIGHTS[cfg.reward] if isinstance(cfg.reward, str) else cfg.reward
    # diagnostics are computed (weight 0) and logged, but only `weights` shape the reward
    weights = {**{k: 0.0 for k in ("dimcons", "value", "bind")}, **weights}
    val_fixed = None
    max_len = cfg.max_new_tokens if task == "svg" else ((cfg.max_new_tokens if cfg.critic_reason else 16) if task == "critic" else 24)
    if task == "svg" and val_recs and cfg.eval_every > 0:
        val_fixed = random.Random(1234).sample(list(val_recs), min(cfg.eval_n, len(val_recs)))

    def run_val(step):
        row = _val_render(model, proc, val_fixed, cfg.max_new_tokens, weights)
        logger.log(step, **row)
        print(f"[grpo] step {step:4d}  VAL(greedy, fixed {len(val_fixed)} imgs)  render {row.get('val/render', 0):.3f}  "
              f"total {row['val/total']:.3f}  valid {row.get('val/format', 0):.2f}")

    if task == "critic":
        from . import critic
        mix = cfg.critic_mix or {k: 1.0 for k in critic.KINDS + ("none",)}
        train_recs = [r for r in train_recs if r.get("svg")]
        if val_recs and cfg.eval_every > 0:
            vr = random.Random(4321)
            val_fixed = []
            pool = [r for r in val_recs if r.get("svg")]
            for i in range(max(cfg.eval_n, 48)):
                it = _critic_pick(pool[i % len(pool)], mix, vr, cfg.critic_options, cfg.critic_reason)
                it["_img"] = _img(pool[i % len(pool)])
                val_fixed.append(it)

            def run_val(step):
                row = _val_critic(model, proc, val_fixed, max_len)
                logger.log(step, **row)
                print(f"[grpo] step {step:4d}  VAL(greedy, {len(val_fixed)} critic items)  acc {row['val/critic_acc']:.3f}  "
                      f"none-rate {row['val/critic_none_rate']:.2f}  "
                      + "  ".join(f"{k[11:]} {v:.2f}" for k, v in row.items() if k.startswith("val/critic_") and k not in ("val/critic_acc", "val/critic_none_rate")))
    if val_fixed:
        run_val(0)
    for step in range(cfg.steps):
        stats = dict(total=[], valid=[], zero_var=0, length=[], kl=[], gstd=[], trunc=[])
        parts_acc = {}
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        # ---- rollouts: all prompts of this step in ONE generate call (G samples each)
        picks = []
        for pi in range(cfg.prompts_per_step):
            rec = rng.choice(train_recs)
            img = _img(rec)
            if task == "svg":
                prompt, qa = vlm.SVG_PROMPT, None
            elif task == "critic":
                qa = _critic_pick(rec, mix, rng, cfg.critic_options, cfg.critic_reason)
                prompt = qa["prompt"]
            else:
                qa = rng.choice(rec["qa"])
                prompt = qa["q"] + vlm.QA_SUFFIX
            picks.append((rec, img, prompt, qa))
        all_texts, all_enc, all_comp = vlm.generate(
            model, proc, [p[1] for p in picks for _ in range(G)], [p[2] for p in picks for _ in range(G)],
            max_new_tokens=max_len, temperature=cfg.temperature, top_p=cfg.top_p)
        t_gen = time.time() - t0
        vlm.engine_sleep()
        t_train = 0.0
        for pi, (rec, img, prompt, qa) in enumerate(picks):
            texts = all_texts[pi * G:(pi + 1) * G]
            enc = slice_enc(all_enc, pi * G, (pi + 1) * G, len(all_texts))
            comp = all_comp[pi * G:(pi + 1) * G]
            mask = vlm.completion_mask(comp, E, pad)
            # ---- rewards
            if task == "svg":
                res = [score(t, img, rec["svg"], rec["mm_per_unit"], weights) for t in texts]
                R = torch.tensor([r.total for r in res], dtype=torch.float32)
                for r in res:
                    stats["valid"].append(r.parts.get("format", 0.0))
                    for k, v in r.parts.items():
                        parts_acc.setdefault(k, []).append(v)
            elif task == "critic":
                res = None
                ids = critic.ids_in(qa["svg"])
                R = torch.tensor([critic.critic_reward(t, qa, ids, strict=cfg.critic_strict) for t in texts], dtype=torch.float32)
                stats["valid"] += [float(critic.answer_of(t) is not None) for t in texts]
                parts_acc.setdefault("exact", []).extend((R == 1.0).float().tolist())
                parts_acc.setdefault(f"exact_{qa['kind']}", []).extend((R == 1.0).float().tolist())
            else:
                res = None
                R = torch.tensor([_qa_reward(qa, t) for t in texts], dtype=torch.float32)
                stats["valid"].append(1.0)
            stats["total"] += R.tolist()
            stats["length"] += mask.sum(1).tolist()
            stats["trunc"] += (mask.sum(1) >= max_len).float().tolist()   # no EOS -> cut off -> usually invalid
            stats["gstd"].append(float(R.std()))
            # ---- group-relative advantages
            A = R - R.mean()
            if cfg.adv_norm == "std":
                A = A / (R.std() + 1e-4)
            if R.std() < 1e-6:
                stats["zero_var"] += 1
            if on_samples is not None and task == "svg" and pi == 0 and step % cfg.sample_every == 0:
                on_samples(step, rec, img, texts, res)
            if A.abs().sum() == 0:
                continue
            # ---- policy gradient (micro-batched)
            t1 = time.time()
            model.train()
            A = A.to(dev)
            for i in range(0, G, cfg.micro_batch):
                j = min(G, i + cfg.micro_batch)
                e = slice_enc(enc, i, j, G)
                lp = vlm.token_logps(model, e, comp[i:j], mask[i:j])
                m = mask[i:j].float()
                denom = (mask.sum().clamp(min=1).item() if cfg.loss_norm == "token"
                         else G * cfg.max_new_tokens) * cfg.prompts_per_step
                loss = -(A[i:j, None] * lp * m).sum() / denom
                if cfg.beta > 0:
                    with torch.no_grad(), model.disable_adapter():
                        ref = vlm.token_logps(model, e, comp[i:j], mask[i:j])
                    d = ref - lp
                    kl = (torch.exp(d) - d - 1)
                    loss = loss + cfg.beta * (kl * m).sum() / (m.sum() * math.ceil(G / cfg.micro_batch) * cfg.prompts_per_step)
                    stats["kl"].append(((kl * m).sum() / m.sum()).item())
                loss.backward()
            t_train += time.time() - t1
        t1 = time.time()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)   # free grads now: the val eval / next rollout needs that memory
        vlm.mark_updated()
        t_train += time.time() - t1
        row = {"reward/total": float(np.mean(stats["total"])), "reward/std": float(np.std(stats["total"])),
               "valid_rate": float(np.mean(stats["valid"])), "zero_var_frac": stats["zero_var"] / cfg.prompts_per_step,
               "completion_len": float(np.mean(stats["length"])),
               "trunc_rate": float(np.mean(stats["trunc"])),
               "group_std": float(np.mean(stats["gstd"])),     # within-group spread = the actual learning signal
               "grad_norm": float(gnorm),
               "time/gen_s": t_gen, "time/train_s": t_train, "time/step_s": time.time() - t0}
        for k, v in parts_acc.items():
            if k != "format":
                row[f"reward/{k}"] = float(np.mean(v))
        if stats["kl"]:
            row["kl"] = float(np.mean(stats["kl"]))
        logger.log(step, **row)
        print(f"[grpo] step {step:4d}  R {row['reward/total']:.3f}  valid {row['valid_rate']:.2f}  "
              + "  ".join(f"{k.split('/')[1]} {v:.2f}" for k, v in row.items() if k.startswith("reward/") and k not in ("reward/total", "reward/std"))
              + f"  | grp_std {row['group_std']:.3f}  trunc {row['trunc_rate']:.2f}  len {row['completion_len']:.0f}"
              + f"  | gen {t_gen:.0f}s train {t_train:.0f}s")
        if val_fixed and ((step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps):
            run_val(step + 1)
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def eval_svg(model, proc, recs, batch_size=8, max_new_tokens=1200, weights="monitor"):
    """Greedy image->SVG on recs. Returns list of per-sample dicts (with completion)."""
    if vlm._ENGINE is not None:
        batch_size = max(batch_size, 64)     # vLLM schedules large batches itself
    out = []
    for i in range(0, len(recs), batch_size):
        b = recs[i:i + batch_size]
        imgs = [_img(r) for r in b]
        texts, _, _ = vlm.generate(model, proc, imgs, [vlm.SVG_PROMPT] * len(b), max_new_tokens=max_new_tokens)
        for r, im, t in zip(b, imgs, texts):
            s = score(t, im, r.get("svg"), r.get("mm_per_unit"), weights)
            out.append(dict(id=r["id"], family=r["family"], completion=t, total=s.total, error=s.error, **s.parts))
        print(f"[eval_svg] {min(i + batch_size, len(recs))}/{len(recs)}")
    return out


def eval_qa(model, proc, recs, batch_size=16, max_new_tokens=24, suffix=None):
    """Direct QA (no SVG): the transfer test of whether drawing reading improved.
    suffix: answer-format instruction (default vlm.QA_SUFFIX); vlm.QA_SUFFIX_STRICT gives the
    untrained model a fair chance at the format (format-vs-reading check)."""
    suffix = vlm.QA_SUFFIX if suffix is None else suffix
    if vlm._ENGINE is not None:
        batch_size = max(batch_size, 128)
    items = [(r, q) for r in recs for q in r["qa"]]
    out = []
    for i in range(0, len(items), batch_size):
        b = items[i:i + batch_size]
        texts, _, _ = vlm.generate(model, proc, [_img(r) for r, _ in b], [q["q"] + suffix for _, q in b],
                                   max_new_tokens=max_new_tokens)
        for (r, q), t in zip(b, texts):
            p = vlm.parse_answer(t, q["kind"])
            out.append(dict(id=r["id"], family=r["family"], type=q["type"], kind=q["kind"], q=q["q"],
                            tags=",".join(q.get("tags", [])), gold=q["a"], answer=t.strip()[:80],
                            correct=vlm.qa_correct(p, q["a"], q["kind"], q.get("unit", "mm"))))
        print(f"[eval_qa] {min(i + batch_size, len(items))}/{len(items)}")
    return out


def summarize_qa(rows, by="type"):
    g = {}
    for r in rows:
        g.setdefault(r[by], []).append(r["correct"])
    res = {k: float(np.mean(v)) for k, v in sorted(g.items())}
    res["ALL"] = float(np.mean([r["correct"] for r in rows])) if rows else float("nan")
    return res


def summarize_svg(rows):
    keys = ["total", "format", "render", "dimcons", "value", "bind"]
    return {k: float(np.mean([r.get(k, 0.0) for r in rows])) for k in keys}
