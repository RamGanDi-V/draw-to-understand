"""Model helpers: loading a Qwen-VL model with LoRA, prompts, batched generation
and per-token log-probabilities. Plain transformers + peft, no trainer magic,
so every step of SFT/GRPO is visible in the notebooks."""
from __future__ import annotations

import re

import torch
from PIL import Image

IMG_SIDE = 640  # images are letterboxed to IMG_SIDE x IMG_SIDE (never stretched) before the processor

SVG_PROMPT = """Convert this building-code figure into semantic SVG (D2U-SVG).
Rules:
- <svg viewBox="0 0 512 512">, coordinates in the 512x512 frame of the figure, integers.
- Geometry: <rect>, <line>, <circle>, <polyline> with id and class from:
  wall, clear-floor-space, door, door-swing, opening, ramp, landing, toilet, fixture, grab-bar, centerline, outline.
- Free text: <text class="label" x y>TEXT</text>.
- Each dimension: <g id class="dim" data-value="N" data-from="ID#ANCHOR" data-to="ID#ANCHOR"><line x1 y1 x2 y2/><text x y>N</text></g>
  N is the written number. Anchors: rect tl tr bl br c t b l r; line p1 p2 mid; circle c n s e w; polyline p1 p2.
- If the figure says NOT TO SCALE add data-not-to-scale="true" to <svg>.
- No style, path, image or transform. Output only the SVG."""

QA_SUFFIX = "\nAnswer with only the final answer: a number in mm, yes/no, or a letter."
QA_SUFFIX_STRICT = ("\nReply with the final answer ONLY, no words and no units. Lengths as one number in the unit "
                    "the question asks for (millimetres if it names none), e.g. `915`. Counts as a whole number, e.g. `3`. "
                    "Yes/no questions: `yes` or `no`. Multiple choice: the letter, e.g. `B`.")


def prep_image(img) -> Image.Image:
    if isinstance(img, str):
        img = Image.open(img)
    if img.size == (IMG_SIDE, IMG_SIDE):
        return img.convert("RGB")
    from .real import letterbox
    return letterbox(img, IMG_SIDE)[0].convert("RGB")


TRAIN_MODES = ("lora_lm", "lora_lm_vis", "full")


def load(model_id="Qwen/Qwen3-VL-2B-Instruct", lora_r=16, lora_vision=False, dtype=torch.bfloat16,
         adapter_path=None, grad_ckpt=True, train_mode=None):
    """Load model + processor. Returns (model, processor).

    train_mode (which parameters are trained):
      "lora_lm"     LoRA on the language model only (default)
      "lora_lm_vis" LoRA on the language model AND the vision encoder + vision-language merger
      "full"        every parameter (bf16 weights; use train.make_optimizer -> 8-bit AdamW
                    with stochastic rounding so that tiny updates are not rounded away)
    For "full", `model_id` may be a checkpoint dir written by save_ckpt.
    """
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    train_mode = train_mode or ("lora_lm_vis" if lora_vision else "lora_lm")
    assert train_mode in TRAIN_MODES, train_mode
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, device_map="auto" if torch.cuda.is_available() else None,
        attn_implementation="sdpa")
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if train_mode == "full":
        model.requires_grad_(True)
    elif adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        lm = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
        # vision blocks (qkv/proj/fc*) + the vision-language merger(s) (linear_fc1/2)
        vis = r"|.*visual.*\.(qkv|proj|fc1|fc2|linear_fc1|linear_fc2)" if train_mode == "lora_lm_vis" else ""
        cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, target_modules=lm + vis,
                         task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    model._d2u_mode = train_mode
    mark_updated()
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[load] {train_mode}: trainable {n_tr / 1e6:.1f}M / {n_all / 1e6:.0f}M params")
    return model, proc


def load_ckpt(model_id, ckpt_dir, train_mode="lora_lm", dtype=torch.bfloat16, grad_ckpt=True):
    """Load a checkpoint written by save_ckpt (a LoRA adapter, or a full model for "full")."""
    if train_mode == "full":
        return load(ckpt_dir, dtype=dtype, grad_ckpt=grad_ckpt, train_mode="full")
    return load(model_id, dtype=dtype, adapter_path=ckpt_dir, grad_ckpt=grad_ckpt, train_mode=train_mode)


def save_ckpt(model, proc, ckpt_dir):
    model.save_pretrained(ckpt_dir)
    if getattr(model, "_d2u_mode", "") == "full":
        proc.save_pretrained(ckpt_dir)


def chat_text(proc, prompt: str) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def encode(proc, images, prompts, device=None):
    texts = [chat_text(proc, p) for p in prompts]
    enc = proc(text=texts, images=[prep_image(i) for i in images], return_tensors="pt", padding=True)
    return enc.to(device) if device is not None else enc


@torch.no_grad()
def generate(model, proc, images, prompts, max_new_tokens=900, temperature=0.0, top_p=1.0):
    """Returns (texts, enc, completion_ids). Left-padded prompts, right-padded completions.
    Uses the vLLM engine if one was started with start_vllm (weights are synced from `model`
    first), else plain HF generate. Both return the same structures."""
    dev = next(model.parameters()).device
    enc = encode(proc, images, prompts, dev)
    if _ENGINE is not None:
        texts, comp = _vllm_generate(model, proc, images, prompts, max_new_tokens, temperature, top_p, dev)
        return texts, enc, comp
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=proc.tokenizer.pad_token_id)
    if temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kw.update(do_sample=False)
    model.eval()
    out = model.generate(**enc, **kw)
    comp = out[:, enc["input_ids"].shape[1]:]
    texts = proc.batch_decode(comp, skip_special_tokens=True)
    return texts, enc, comp


# ---------------------------------------------------------------------------
# vLLM rollout engine (optional, GPU only). One engine per Colab session, shared by every
# stage. The HF model stays the trained model; before each generation its current weights
# (LoRA merged in) are copied into vLLM, so vLLM always samples from the current policy.
# Between generations the engine sleeps (weights + KV cache freed) so training has the GPU.
# ---------------------------------------------------------------------------
_ENGINE = None
_STATE = dict(version=0, synced=None, asleep=False)


def mark_updated():
    """Call after every optimizer step (and on load) so the engine re-syncs weights."""
    _STATE["version"] += 1


def start_vllm(model_id, gpu_gb=9.0, max_model_len=4096, enforce_eager=False):
    """Start the vLLM engine. Call BEFORE loading the HF model (vLLM reserves memory at start).
    gpu_gb: absolute GPU memory for vLLM (weights + KV cache), the same on L4 and A100."""
    global _ENGINE
    import os
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # in-process: we push weights directly
    from vllm import LLM
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    _ENGINE = LLM(model=model_id, dtype="bfloat16", gpu_memory_utilization=min(0.9, gpu_gb / total),
                  max_model_len=max_model_len, limit_mm_per_prompt={"image": 1}, enable_sleep_mode=True,
                  enforce_eager=enforce_eager, seed=0)
    _STATE.update(synced=None, asleep=False)
    print(f"[vllm] engine up: {gpu_gb:.1f} GB of {total:.0f} GB")
    return _ENGINE


def stop_vllm():
    global _ENGINE
    _ENGINE = None
    import gc
    gc.collect(); torch.cuda.empty_cache()


def engine_sleep():
    """Free vLLM's GPU memory (weights + KV) before a backward pass. No-op without engine."""
    if _ENGINE is not None and not _STATE["asleep"]:
        _ENGINE.sleep(level=2)
        _STATE.update(asleep=True, synced=None)


def _clean_name(n: str) -> str:
    if n.startswith("base_model.model."):
        n = n[len("base_model.model."):]
    return n.replace(".base_layer.", ".")


@torch.no_grad()
def hf_weights(model):
    """Yield (checkpoint_name, tensor) of the CURRENT policy, LoRA deltas merged in.
    Names match the HF checkpoint (model.language_model.*, model.visual.*, lm_head.*)."""
    deltas = {}
    if hasattr(model, "peft_config"):
        from peft.tuners.lora import LoraLayer
        for n, mod in model.named_modules():
            if isinstance(mod, LoraLayer) and "default" in getattr(mod, "lora_A", {}):
                deltas[_clean_name(n) + ".weight"] = mod.get_delta_weight("default")
    for n, p in model.named_parameters():
        if "lora_" in n:
            continue
        k = _clean_name(n)
        t = p.data
        d = deltas.pop(k, None)
        if d is not None:
            t = (t.float() + d.float()).to(t.dtype)
        yield k, t
    assert not deltas, f"LoRA deltas not matched to weights: {list(deltas)[:3]}"


def _sync(model):
    if _STATE["asleep"]:
        torch.cuda.empty_cache()
        _ENGINE.wake_up()
        _STATE["asleep"] = False
    key = (id(model), _STATE["version"])
    if _STATE["synced"] != key:
        _ENGINE.apply_model(lambda m: m.load_weights(hf_weights(model)))
        _ENGINE.reset_prefix_cache()
        _STATE["synced"] = key


def _vllm_generate(model, proc, images, prompts, max_new_tokens, temperature, top_p, dev):
    from vllm import SamplingParams
    _sync(model)
    sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p if temperature > 0 else 1.0,
                        skip_special_tokens=True)
    inputs = [{"prompt": chat_text(proc, p), "multi_modal_data": {"image": prep_image(i)}}
              for i, p in zip(images, prompts)]
    outs = _ENGINE.generate(inputs, sp, use_tqdm=False)
    ids = [list(o.outputs[0].token_ids) for o in outs]
    pad = proc.tokenizer.pad_token_id
    T = max(1, max(len(x) for x in ids))
    comp = torch.full((len(ids), T), pad, dtype=torch.long)
    for r, x in enumerate(ids):
        comp[r, :len(x)] = torch.tensor(x, dtype=torch.long)
    texts = proc.batch_decode(comp, skip_special_tokens=True)
    return texts, comp.to(dev)


def completion_mask(comp, eos_ids, pad_id):
    """1 for completion tokens up to and including the first EOS."""
    is_eos = torch.zeros_like(comp, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= comp == e
    after = torch.cumsum(is_eos.int(), dim=1) - is_eos.int()  # tokens strictly after first eos are >0
    m = (after == 0)
    if pad_id is not None and pad_id not in eos_ids:
        m &= comp != pad_id
    return m.long()


def token_logps(model, enc, comp, comp_mask):
    """Per-token log p(completion | prompt, image). Shape [B, T]."""
    ids = torch.cat([enc["input_ids"], comp], dim=1)
    att = torch.cat([enc["attention_mask"], comp_mask], dim=1)
    P = enc["input_ids"].shape
    extra = {}
    for k, v in enc.items():
        if k in ("input_ids", "attention_mask"):
            continue
        # per-token side inputs (e.g. Qwen3-VL mm_token_type_ids): completion tokens are text (=0)
        if torch.is_tensor(v) and v.dim() == 2 and tuple(v.shape) == tuple(P):
            v = torch.cat([v, torch.zeros_like(comp, dtype=v.dtype)], dim=1)
        extra[k] = v
    T = comp.shape[1]
    try:   # only materialise logits for the completion (saves GBs on a 150k vocab)
        out = model(input_ids=ids, attention_mask=att, **extra, use_cache=False, logits_to_keep=T + 1)
    except TypeError:
        out = model(input_ids=ids, attention_mask=att, **extra, use_cache=False)
    logits = out.logits[:, -T - 1:-1, :]
    # log p = logit[tok] - logsumexp(logits), in fp32, one row-chunk at a time
    lp = torch.empty(comp.shape, device=logits.device, dtype=torch.float32)
    for b in range(logits.shape[0]):
        lg = logits[b].float()
        lp[b] = lg.gather(-1, comp[b].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, dim=-1)
    return lp


def eos_ids(proc, model):
    ids = set()
    g = getattr(model, "generation_config", None)
    e = getattr(g, "eos_token_id", None)
    if isinstance(e, int):
        ids.add(e)
    elif e:
        ids.update(e)
    if proc.tokenizer.eos_token_id is not None:
        ids.add(proc.tokenizer.eos_token_id)
    return sorted(ids)


# ---------------------------------------------------------------------------
# QA answer parsing
# ---------------------------------------------------------------------------
def parse_answer(text: str, kind: str):
    t = text.strip().lower()
    if kind == "yesno":
        m = re.search(r"\b(yes|no)\b", t)
        return m.group(1) if m else None
    if kind == "choice":
        return _parse_choice(text)
    m = re.search(r"-?\d[\d,]*\.?\d*", t)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _parse_choice(text: str):
    """Option letter A-D. The old rule (first standalone a/b/c in the lower-cased text) also
    matched the article "a" ("it is a horizontal ..."), which favoured gold "A". Order:
    a bare/leading letter, then "answer (is|:) X", then the first standalone CAPITAL letter."""
    s = text.strip().strip("`*_ ")
    m = (re.match(r"^\(?([A-Da-d])\)?(?=$|[\s.,:;)])", s)
         or re.search(r"\banswer\s*(?:is|:)?\s*\(?([A-Da-d])\b", s, re.I)
         or re.search(r"(?<![\w'])([A-D])(?![\w'])", s))
    return m.group(1).upper() if m else None


def qa_correct(pred, gold, kind, unit="mm") -> bool:
    """Numbers: mm answers within max(1 %, 5 mm). Inch questions (unit="in") accept the
    inch value within 0.5 in, or its mm equivalent. Counts must be exact."""
    if pred is None:
        return False
    if kind == "num":
        g = float(gold)
        if unit == "in":
            return abs(pred - g) <= 0.5 or abs(pred - g * 25.4) <= max(0.01 * g * 25.4, 5)
        if unit == "count" or g < 10:
            return pred == g
        return abs(pred - g) <= max(0.01 * g, 5)
    return str(pred).lower() == str(gold).lower()
