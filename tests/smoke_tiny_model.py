"""End-to-end smoke test of SFT -> GRPO -> eval on a tiny random Qwen-VL (CPU).
Usage: python tests/smoke_tiny_model.py /path/to/tiny-model  (see tools/make_tiny_qwen.py)"""
import sys, tempfile, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from d2u import synth, vlm, train
from d2u.logger import RunLogger

mp = sys.argv[1]
tmp = tempfile.mkdtemp()
synth.build_split(f"{tmp}/train", 6, 0)
recs = synth.load_split(f"{tmp}/train")
model, proc = vlm.load(mp, lora_r=4, dtype=torch.float32, grad_ckpt=True)
lg = RunLogger(f"{tmp}/run_sft")
train.sft(model, proc, recs, train.SFTConfig(steps=2, batch_size=2, grad_accum=1, max_target_tokens=64, log_every=1), lg)
model.save_pretrained(f"{tmp}/adapter")
del model
model, proc = vlm.load(mp, dtype=torch.float32, adapter_path=f"{tmp}/adapter")
seen = []
# force non-zero reward variance so the policy-gradient + KL path is exercised
import random as _r
from d2u.rewards import RewardResult
_orig = train.score
train.score = lambda *a, **k: RewardResult(_r.random(), dict(format=1.0, render=_r.random()))
before = [p.detach().clone() for n, p in model.named_parameters() if p.requires_grad]
lg = RunLogger(f"{tmp}/run_grpo")
train.grpo(model, proc, recs, train.GRPOConfig(steps=2, prompts_per_step=1, group_size=4, max_new_tokens=40, micro_batch=2, beta=0.04, sample_every=1, eval_every=1, eval_n=2), lg,
           on_samples=lambda *a: seen.append(a[0]), val_recs=recs[:2])
after = [p.detach() for n, p in model.named_parameters() if p.requires_grad]
delta = sum((a - b).abs().sum().item() for a, b in zip(after, before))
print("param change after GRPO:", delta); assert delta > 0
train.score = _orig
train.grpo(model, proc, recs, train.GRPOConfig(steps=1, prompts_per_step=1, group_size=4, micro_batch=2), RunLogger(f"{tmp}/run_qa"), task="qa")
from d2u import critic as _c
_cr = _c.critic_reward
_c.critic_reward = lambda *a, **k: _r.random()
train.grpo(model, proc, recs, train.GRPOConfig(steps=2, prompts_per_step=1, group_size=4, micro_batch=2, eval_every=1, eval_n=2),
           RunLogger(f"{tmp}/run_critic"), task="critic", val_recs=recs[:2])
_c.critic_reward = _cr
print(open(f"{tmp}/run_critic/metrics.jsonl").read())
rows = train.eval_svg(model, proc, recs[:3], batch_size=2, max_new_tokens=30)
qa = train.eval_qa(model, proc, recs[:2], batch_size=4)
print("svg", train.summarize_svg(rows)); print("qa", train.summarize_qa(qa)); print("samples at", seen)
print(open(f"{tmp}/run_grpo/metrics.jsonl").read())
print("SMOKE OK")
