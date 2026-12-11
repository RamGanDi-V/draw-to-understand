"""Audit cached QA evals: is a gain format (parse/unit) or reading?
Usage: python tools/qa_audit.py <eval_dir> model1 model2 ... [--split real_ada]"""
import json, re, sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d2u import vlm

d, args = sys.argv[1], sys.argv[2:]
split = "real_ada"
if "--split" in args:
    i = args.index("--split"); split = args[i + 1]; args = args[:i] + args[i + 2:]


def lenient(r):
    """Correct if ANY number / yes-no / letter in the answer text matches the gold."""
    t = r["answer"].lower()
    if r["kind"] == "yesno":
        return any(w == str(r["gold"]).lower() for w in re.findall(r"\b(yes|no)\b", t))
    if r["kind"] == "choice":
        return any(w.upper() == str(r["gold"]).upper() for w in re.findall(r"\b([abc])\b", t))
    nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", t) if x.replace(",", "").replace(".", "").isdigit()]
    return any(vlm.qa_correct(n, r["gold"], "num", "in" if "in" in str(r.get("unit", "")) else "mm") or
               vlm.qa_correct(n, r["gold"], "num", "in") for n in nums)


R = {m: json.load(open(f"{d}/{m}.json"))["qa"][split] for m in args}
for m, rows in R.items():
    c = collections.Counter()
    for r in rows:
        p = vlm.parse_answer(r["answer"], r["kind"])
        c["correct" if r["correct"] else ("no_parse" if p is None else "wrong_value")] += 1
        c["lenient"] += lenient(r)
        c["len>12"] += len(r["answer"]) > 12
    print(f"{m:14s} n={len(rows)} " + " ".join(f"{k}={v}" for k, v in c.items()))
    kinds = collections.defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r["correct"])
    print("   by kind:", {k: f"{sum(v)}/{len(v)}" for k, v in kinds.items()})
# paired view on the first two models
if len(args) >= 2:
    a, b = args[0], args[-1]
    print(f"\n{a} wrong -> {b} right (first 12):")
    n = 0
    for x, y in zip(R[a], R[b]):
        if not x["correct"] and y["correct"]:
            print(f" [{x['kind']}] gold={x['gold']} | {a}: {x['answer'][:40]!r} | {b}: {y['answer'][:30]!r} | {x['q'][:60]}")
            n += 1
            if n >= 12: break
    flip = collections.Counter((x["correct"], y["correct"]) for x, y in zip(R[a], R[b]))
    print("pairs (a,b):", dict(flip))
