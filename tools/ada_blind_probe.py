"""Text-only ("blind") probe of the ADA QA set: can a model answer an item WITHOUT the figure?

Samples N answers per item from a chat model with no image (temperature sampling, not a
single greedy answer), so `blind.acc` is an estimate of P(correct | question text only).
Choice items are asked under every permutation of their options (cycled over the samples),
so letter-position bias averages out and what remains is knowledge of the content.

Writes one row per sample to data/real/ada_qa_v2_blind/<model>.jsonl (resumable) and, with
--write, stores per-item stats in data/real/ada_qa_v2.json under `blind[<model>]` and sets
`image_required` (see `decide` below and docs/ada_qa_v2.md), and writes the
image_required subset to data/real/ada_qa_v2_core.json.

Usage (CPU is fine for 2B/4B):
  python tools/ada_blind_probe.py --model Qwen/Qwen3-VL-2B-Instruct --n 16
  python tools/ada_blind_probe.py --write   # recompute flags from every jsonl present
"""
import argparse, itertools, json, math, os, re, sys, time, zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
QA = ROOT / "data/real/ada_qa_v2.json"
OUTD = ROOT / "data/real/ada_qa_v2_blind"
CORE = ROOT / "data/real/ada_qa_v2_core.json"
LET = "ABC"
HEAD = ("This question is about a figure from the 2010 ADA Standards for Accessible Design. "
        "The figure is not shown. Answer as best you can.\n")
SUFFIX = {"num": "\nReply with the final answer only: one number{unit}, no words.",
          "yesno": "\nReply with the final answer only: yes or no.",
          "choice": "\nReply with the final answer only: the letter of the correct option."}


def prompt(it, perm=None):
    q = it["q"]
    gold = it["a"]
    if it["kind"] == "choice":
        stem = q[:q.index(" Answer A (")]
        correct = it["options"][LET.index(it["a"])]
        opts = [it["options"][i] for i in perm]
        gold = LET[opts.index(correct)]
        parts = [f"{LET[i]} ({o})" for i, o in enumerate(opts)]
        q = f"{stem} Answer {', '.join(parts[:-1])} or {parts[-1]}."
    unit = " in inches" if it.get("unit") == "in" else ""
    return HEAD + q + SUFFIX[it["kind"]].format(unit=unit), gold


def run(model_id, n, temperature, top_p, max_new_tokens, limit=None):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from d2u import vlm
    torch.set_num_threads(os.cpu_count())
    items = json.loads(QA.read_text())["items"][:limit]
    OUTD.mkdir(exist_ok=True)
    path = OUTD / (model_id.split("/")[-1] + ".jsonl")
    done = Counter()
    if path.exists():
        for r in map(json.loads, path.open()):
            done[r["id"]] += 1
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).eval()
    tok = proc.tokenizer
    tok.padding_side = "left"
    perms = list(itertools.permutations(range(3)))
    t0 = time.time()
    for k, it in enumerate(items):
        if done[it["id"]] >= n:
            continue
        # group samples by prompt (choice: one prompt per option permutation)
        groups = defaultdict(int)
        for s in range(n):
            groups[perms[s % 6] if it["kind"] == "choice" else None] += 1
        rows = []
        for perm, m in groups.items():
            text, gold = prompt(it, perm)
            msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
            chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok([chat], return_tensors="pt")
            mx = max_new_tokens * (4 if it["kind"] == "choice" else 1)
            torch.manual_seed(zlib.crc32(f"{it['id']}|{perm}".encode()))
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                                     num_return_sequences=m, max_new_tokens=mx,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for seq in out[:, enc["input_ids"].shape[1]:]:
                ans = tok.decode(seq, skip_special_tokens=True).strip()
                p = vlm.parse_answer(ans, it["kind"])
                if p is None and perm is not None:  # sentence answers: match the option text instead
                    hit = [LET[i] for i, j in enumerate(perm) if it["options"][j].lower() in ans.lower()]
                    p = hit[0] if len(hit) == 1 else None
                ok = vlm.qa_correct(p, gold, it["kind"], it.get("unit", "mm"))
                rows.append(dict(model=model_id, id=it["id"], kind=it["kind"], perm=perm, gold=gold,
                                 answer=ans[:60], pred=p, ok=bool(ok), temperature=temperature, top_p=top_p))
        with path.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        acc = sum(r["ok"] for r in rows) / len(rows)
        print(f"[{k+1}/{len(items)} {time.time()-t0:5.0f}s] {it['id']:16s} {it['kind']:6s} blind={acc:.2f} "
              f"e.g. {rows[0]['answer'][:30]!r} gold={it['a']}", flush=True)


def binom_sf(k, n, p):
    """P(X >= k), X ~ Bin(n, p)."""
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def decide(rows, it, label_rate):
    """An item is answerable without the figure if its blind accuracy is significantly above
    what the model would get from its own answer bias alone (one-sided binomial, p < 0.01):
      choice: chance 1/3 over the samples that gave a letter (options are permuted over the
              samples, so letter bias cancels; sentence answers with no letter are dropped);
      yesno : the model's rate of answering the gold label on the OTHER yes/no items;
      num   : the model's rate of answering the gold number on the OTHER number items
              (a model that says "12" to everything is not reading 12 off the figure),
              floored at 0.05."""
    if it["kind"] == "choice":
        rows = [r for r in rows if r["pred"] is not None]
        p0 = 1 / 3
    else:
        key = str(it["a"]) if it["kind"] == "yesno" else float(it["a"])
        # leave this item out, so its own (possibly memorised) answers do not raise its chance
        hits, tot = label_rate[it["kind"]]
        own = Counter(r["pred"] for r in rows)
        p0 = (hits.get(key, 0) - own.get(key, 0)) / max(tot - len(rows), 1)
        p0 = min(max(p0, 0.05), 0.95)
    n, k = len(rows), sum(r["ok"] for r in rows)
    if n == 0:
        return dict(n=0, acc=None, chance=round(p0, 3), p=1.0, answerable=False)
    pv = binom_sf(k, n, p0)
    return dict(n=n, acc=round(k / n, 3), chance=round(p0, 3), p=round(pv, 4), answerable=pv < 0.01)


def write():
    data = json.loads(QA.read_text())
    items = data["items"]
    for it in items:
        it.pop("blind", None)
        it.pop("image_required", None)
    for path in sorted(OUTD.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.open()]
        name = path.stem
        label_rate = {}
        for kind in ("yesno", "num"):
            rs = [r for r in rows if r["kind"] == kind]
            label_rate[kind] = (Counter(r["pred"] for r in rs), len(rs))
        by = defaultdict(list)
        for r in rows:
            by[r["id"]].append(r)
        for it in items:
            if it["id"] in by:
                it.setdefault("blind", {})[name] = decide(by[it["id"]], it, label_rate)
        print(name, "yes/no answer rate:", {k: round(v / max(label_rate["yesno"][1], 1), 2) for k, v in label_rate["yesno"][0].items()},
              "| top numbers:", sorted(((round(v / max(label_rate["num"][1], 1), 2), k) for k, v in label_rate["num"][0].items() if k is not None), reverse=True)[:4])
    for it in items:
        if "blind" in it:
            it["image_required"] = not any(b["answerable"] for b in it["blind"].values())
    QA.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    core = dict(_about="Subset of ada_qa_v2.json with image_required=true (no blind model answers it above "
                       "its own answer bias). Generated by tools/ada_blind_probe.py --write; do not edit.",
                items=[it for it in items if it.get("image_required", True)])
    CORE.write_text(json.dumps(core, indent=1, ensure_ascii=False) + "\n")
    flagged = [it["id"] for it in items if it.get("image_required") is False]
    print(f"{len(flagged)}/{len(items)} items answerable without the figure:", flagged)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=12)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.model:
        run(a.model, a.n, a.temperature, a.top_p, a.max_new_tokens, a.limit)
    if a.write:
        write()
