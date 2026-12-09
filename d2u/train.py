"""SFT warm-up, GRPO with verifiable rewards, and evaluation loops.

Deliberately small and explicit (no Trainer classes) so the notebooks show
exactly what is optimised. One GRPO update per sampled batch (on-policy), so
the PPO ratio is 1 and clipping is unnecessary; the loss is the REINFORCE form
with group-relative advantages (Shao et al. 2024; Dr. GRPO length-normalisation
by a constant, Liu et al. 2025)."""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from PIL import Image

from . import vlm
from .logger import RunLogger, md_table
from .rewards import DEFAULT_WEIGHTS, score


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
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=0.0)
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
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
    lr: float = 1e-5
    beta: float = 0.0                   # KL to the frozen start policy (0 = off)
    adv_norm: str = "std"               # "std" (GRPO) or "none" (Dr. GRPO)
    reward: str | dict = "render"       # preset name in rewards.DEFAULT_WEIGHTS, or weight dict
    micro_batch: int = 4
    sample_every: int = 10              # save overlays of the current group
    seed: int = 0


def _qa_reward(rec_qa, completion):
    pred = vlm.parse_answer(completion, rec_qa["kind"])
    return float(vlm.qa_correct(pred, rec_qa["a"], rec_qa["kind"], rec_qa.get("unit", "mm")))


def grpo(model, proc, train_recs, cfg: GRPOConfig, logger: RunLogger, task="svg", on_samples=None):
    """task="svg": proxy task (image -> D2U-SVG) with verifiable layered rewards.
    task="qa"  : control baseline, RL directly on QA answers of the SAME images."""
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=0.0)
    E = vlm.eos_ids(proc, model)
    pad = proc.tokenizer.pad_token_id
    G = cfg.group_size
    weights = DEFAULT_WEIGHTS[cfg.reward] if isinstance(cfg.reward, str) else cfg.reward
    # diagnostics are computed (weight 0) and logged, but only `weights` shape the reward
    weights = {**{k: 0.0 for k in ("dimcons", "value", "bind")}, **weights}

    for step in range(cfg.steps):
        stats = dict(total=[], valid=[], zero_var=0, length=[], kl=[])
        parts_acc = {}
        opt.zero_grad(set_to_none=True)
        for pi in range(cfg.prompts_per_step):
            rec = rng.choice(train_recs)
            img = _img(rec)
            if task == "svg":
                prompt = vlm.SVG_PROMPT
            else:
                qa = rng.choice(rec["qa"])
                prompt = qa["q"] + vlm.QA_SUFFIX
            texts, enc, comp = vlm.generate(model, proc, [img] * G, [prompt] * G,
                                            max_new_tokens=cfg.max_new_tokens if task == "svg" else 24,
                                            temperature=cfg.temperature, top_p=cfg.top_p)
            mask = vlm.completion_mask(comp, E, pad)
            # ---- rewards
            if task == "svg":
                res = [score(t, img, rec["svg"], rec["mm_per_unit"], weights) for t in texts]
                R = torch.tensor([r.total for r in res], dtype=torch.float32)
                for r in res:
                    stats["valid"].append(r.parts.get("format", 0.0))
                    for k, v in r.parts.items():
                        parts_acc.setdefault(k, []).append(v)
            else:
                res = None
                R = torch.tensor([_qa_reward(qa, t) for t in texts], dtype=torch.float32)
                stats["valid"].append(1.0)
            stats["total"] += R.tolist()
            stats["length"] += mask.sum(1).tolist()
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
            model.train()
            A = A.to(dev)
            for i in range(0, G, cfg.micro_batch):
                j = min(G, i + cfg.micro_batch)
                e = slice_enc(enc, i, j, G)
                lp = vlm.token_logps(model, e, comp[i:j], mask[i:j])
                m = mask[i:j].float()
                loss = -(A[i:j, None] * lp * m).sum() / (G * cfg.max_new_tokens * cfg.prompts_per_step)
                if cfg.beta > 0:
                    with torch.no_grad(), model.disable_adapter():
                        ref = vlm.token_logps(model, e, comp[i:j], mask[i:j])
                    d = ref - lp
                    kl = (torch.exp(d) - d - 1)
                    loss = loss + cfg.beta * (kl * m).sum() / (m.sum() * math.ceil(G / cfg.micro_batch) * cfg.prompts_per_step)
                    stats["kl"].append(((kl * m).sum() / m.sum()).item())
                loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        row = {"reward/total": float(np.mean(stats["total"])), "reward/std": float(np.std(stats["total"])),
               "valid_rate": float(np.mean(stats["valid"])), "zero_var_frac": stats["zero_var"] / cfg.prompts_per_step,
               "completion_len": float(np.mean(stats["length"]))}
        for k, v in parts_acc.items():
            if k != "format":
                row[f"reward/{k}"] = float(np.mean(v))
        if stats["kl"]:
            row["kl"] = float(np.mean(stats["kl"]))
        logger.log(step, **row)
        print(f"[grpo] step {step:4d}  R {row['reward/total']:.3f}  valid {row['valid_rate']:.2f}  "
              + "  ".join(f"{k.split('/')[1]} {v:.2f}" for k, v in row.items() if k.startswith("reward/") and k not in ("reward/total", "reward/std")))
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def eval_svg(model, proc, recs, batch_size=8, max_new_tokens=1200, weights="monitor"):
    """Greedy image->SVG on recs. Returns list of per-sample dicts (with completion)."""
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


def eval_qa(model, proc, recs, batch_size=16, max_new_tokens=24):
    """Direct QA (no SVG): the transfer test of whether drawing reading improved."""
    items = [(r, q) for r in recs for q in r["qa"]]
    out = []
    for i in range(0, len(items), batch_size):
        b = items[i:i + batch_size]
        texts, _, _ = vlm.generate(model, proc, [_img(r) for r, _ in b], [q["q"] + vlm.QA_SUFFIX for _, q in b],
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
