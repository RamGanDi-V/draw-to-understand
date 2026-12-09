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


def prep_image(img) -> Image.Image:
    if isinstance(img, str):
        img = Image.open(img)
    if img.size == (IMG_SIDE, IMG_SIDE):
        return img.convert("RGB")
    from .real import letterbox
    return letterbox(img, IMG_SIDE)[0].convert("RGB")


def load(model_id="Qwen/Qwen3-VL-2B-Instruct", lora_r=16, lora_vision=False, dtype=torch.bfloat16,
         adapter_path=None, grad_ckpt=True):
    """Load model + processor. Returns (model, processor). The model is a PEFT
    model with a LoRA adapter (new, or loaded from adapter_path)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, device_map="auto" if torch.cuda.is_available() else None,
        attn_implementation="sdpa")
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        lm = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
        vis = r"|.*visual.*\.(qkv|proj|fc1|fc2|linear_fc1|linear_fc2)" if lora_vision else ""
        cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, target_modules=lm + vis,
                         task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    return model, proc


def chat_text(proc, prompt: str) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def encode(proc, images, prompts, device=None):
    texts = [chat_text(proc, p) for p in prompts]
    enc = proc(text=texts, images=[prep_image(i) for i in images], return_tensors="pt", padding=True)
    return enc.to(device) if device is not None else enc


@torch.no_grad()
def generate(model, proc, images, prompts, max_new_tokens=900, temperature=0.0, top_p=1.0):
    """Returns (texts, enc, completion_ids). Left-padded prompts, right-padded completions."""
    dev = next(model.parameters()).device
    enc = encode(proc, images, prompts, dev)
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
    out = model(input_ids=ids, attention_mask=att, **extra, use_cache=False)
    T = comp.shape[1]
    logits = out.logits[:, -T - 1:-1, :].float()
    lp = torch.log_softmax(logits, dim=-1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)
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
        m = re.search(r"\b([abc])\b", t)
        return m.group(1).upper() if m else None
    m = re.search(r"-?\d[\d,]*\.?\d*", t)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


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
