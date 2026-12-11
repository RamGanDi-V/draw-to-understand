"""Answer-bias recheck of the real-ADA transfer result (run in Colab after 00_run_all SETUP + GPU cells).

1. Rescore the cached strict-format v1 evals (eval_vllm/<name>_strict.json) with the fixed choice
   parser, and split them into numeric-only (value + count) vs choice / yes-no items, with the
   per-kind majority-answer baseline next to each model.
2. Evaluate every checkpoint on ADA QA v2 (data/real/ada_qa_v2.json: balanced letters and yes/no,
   73 items on the same 18 held-out figures) with vlm.QA_SUFFIX_STRICT, cached as <name>_adav2.json.
   Reports ALL, per kind, and the image_required subset, plus paired McNemar vs base.

Usage in a cell:
    import importlib, tools.eval_ada_v2 as E; importlib.reload(E)
    E.main(RUNS, DATA, CODE, MODEL_ID, DTYPE, TRAIN_MODE)
"""
import gc
import json
from collections import Counter
from pathlib import Path

NAMES = ["sft", "grpo_qa", "grpo_qa_base", "grpo_critic", "grpo_critic4"]
NUMERIC = ("num", "count", "int")


def ckpts(runs):
    out = {"base": None}
    for n in NAMES:
        if Path(f"{runs}/{n}/adapter").exists():
            out[n] = f"{runs}/{n}/adapter"
    for p in [f"{runs}/seed1/grpo_qa_base/adapter", f"{runs}/seed1/grpo_qa_base"]:
        if Path(p).is_dir():
            out["grpo_qa_base_s1"] = p
            break
    return out


def majority(rows):
    """Accuracy of always answering the most common gold per kind (numeric kinds: 0)."""
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(str(r["gold"]).strip().upper())
    hit = sum(Counter(g).most_common(1)[0][1] for k, g in by.items() if k not in NUMERIC)
    return hit / max(len(rows), 1)


def rescore(rows):
    from d2u import vlm
    for r in rows:   # only the choice parser changed; rows carry no unit, so keep num/yesno scores as cached
        if r["kind"] == "choice":
            r["correct2"] = bool(vlm.qa_correct(vlm.parse_answer(r["answer"], "choice"), r["gold"], "choice"))
        else:
            r["correct2"] = bool(r["correct"])
    return rows


def acc(rows, key="correct", pick=None):
    rs = [r for r in rows if pick is None or pick(r)]
    return (sum(bool(r[key]) for r in rs) / len(rs) if rs else float("nan")), len(rs)


def part1(ev_dir):
    from d2u import stats
    print("## v1 real_ada, strict format, rescored with the fixed choice parser\n")
    print("| model | ALL (old parser) | ALL (fixed) | numeric (value+count) | choice | yes/no |")
    print("|---|---|---|---|---|---|")
    R = {}
    for f in sorted(Path(ev_dir).glob("*_strict.json")):
        n = f.stem[:-len("_strict")]
        rows = json.load(open(f))
        rows = rows["qa"]["real_ada"] if "qa" in rows else rows["real_ada"]
        R[n] = rescore(rows)
    for n, rows in R.items():
        cells = [acc(rows)[0], acc(rows, "correct2")[0]]
        for pick in (lambda r: r["kind"] in NUMERIC, lambda r: r["kind"] == "choice", lambda r: r["kind"] == "yesno"):
            a, k = acc(rows, "correct2", pick)
            cells.append(f"{a:.3f} (n={k})")
        print(f"| {n} | {cells[0]:.3f} | {cells[1]:.3f} | " + " | ".join(cells[2:]) + " |")
    if R:
        any_rows = next(iter(R.values()))
        print(f"\nmajority-answer baseline (ALL, numeric counted wrong): {majority(any_rows):.3f}")
        if "base" in R:
            num = lambda r: r["kind"] in NUMERIC
            for n in R:
                if n == "base":
                    continue
                a = [r["correct2"] for r in R["base"] if num(r)]
                b = [r["correct2"] for r in R[n] if num(r)]
                gain = sum((not x) and y for x, y in zip(a, b)); lost = sum(x and (not y) for x, y in zip(a, b))
                print(f"numeric-only {n} vs base: +{gain} / -{lost}, McNemar p = {stats.mcnemar_p(a, b):.3f}")
    return R


def part2(runs, data, code, model_id, dtype, train_mode):
    import torch
    from d2u import real, synth, train, vlm, stats
    split = f"{data}/real_ada_v2"
    if not Path(f"{split}/data.jsonl").exists():
        real.build_real_split(f"{code}/data/real/ada", f"{code}/data/real/ada_qa_v2.json", split, "ada")
    recs = synth.load_split(split)
    items = {it["q"]: it for it in json.load(open(f"{code}/data/real/ada_qa_v2.json"))["items"]}
    ev = Path(f"{runs}/eval_vllm" if vlm._ENGINE is not None else f"{runs}/eval")
    ev.mkdir(parents=True, exist_ok=True)
    R = {}
    for n, p in ckpts(runs).items():
        f = ev / f"{n}_adav2.json"
        if f.exists():
            R[n] = json.load(open(f)); continue
        if p is None:
            model, proc = vlm.load(model_id, dtype=dtype, train_mode="lora_lm")
        else:
            model, proc = vlm.load_ckpt(model_id, p, train_mode, dtype=dtype)
        R[n] = train.eval_qa(model, proc, recs, suffix=vlm.QA_SUFFIX_STRICT)
        json.dump(R[n], open(f, "w"))
        del model; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for rows in R.values():
        for r in rows:
            it = items.get(r["q"], {})
            r["qid"] = it.get("id"); r["image_required"] = it.get("image_required", True)
    print("\n## ADA QA v2 (balanced), strict format\n")
    print("| model | ALL | numeric | choice | yes/no | CORE (image_required) | McNemar vs base (ALL) |")
    print("|---|---|---|---|---|---|---|")
    for n, rows in R.items():
        cells = [f"{acc(rows)[0]:.3f} (n={len(rows)})"]
        for pick in (lambda r: r["kind"] in NUMERIC, lambda r: r["kind"] == "choice", lambda r: r["kind"] == "yesno",
                     lambda r: r["image_required"]):  # CORE = ada_qa_v2_core.json
            a, k = acc(rows, "correct", pick)
            cells.append(f"{a:.3f} (n={k})")
        mc = ""
        if n != "base" and "base" in R:
            a = [r["correct"] for r in R["base"]]; b = [r["correct"] for r in rows]
            gain = sum((not x) and y for x, y in zip(a, b)); lost = sum(x and (not y) for x, y in zip(a, b))
            mc = f"+{gain}/-{lost}, p={stats.mcnemar_p(a, b):.3f}"
        print(f"| {n} | " + " | ".join(cells) + f" | {mc} |")
    if R:
        print(f"\nmajority-answer baseline: {majority(next(iter(R.values()))):.3f}")
        for n, rows in R.items():
            print(n, "choice answers", dict(Counter(vlm.parse_answer(r['answer'], 'choice') for r in rows if r['kind'] == 'choice')),
                  "yes/no answers", dict(Counter(vlm.parse_answer(r['answer'], 'yesno') for r in rows if r['kind'] == 'yesno')))
    return R


def main(runs, data, code, model_id, dtype, train_mode):
    from d2u import vlm
    r1 = part1(f"{runs}/eval_vllm")
    r2 = part2(runs, data, code, model_id, dtype, train_mode)
    return r1, r2
