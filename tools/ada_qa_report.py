"""Answer-bias report for the ADA QA sets: majority-answer baseline per kind/type (v1 vs v2)
and the sampled text-only (blind) accuracy stored in ada_qa_v2.json by tools/ada_blind_probe.py.

Majority baseline = always answer the most common gold of that kind (choice letter, yes/no, or
number). For v1 this is what a model with a constant answer gets for free.
Usage: python tools/ada_qa_report.py  (prints a markdown table)"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def majority(items):
    c = Counter(str(it["a"]) for it in items)
    a, k = c.most_common(1)[0]
    return a, k / len(items)


def table(items, key):
    g = defaultdict(list)
    for it in items:
        g[it[key]].append(it)
    return {k: (len(v), *majority(v)) for k, v in sorted(g.items())}


def main():
    v1 = json.loads((ROOT / "data/real/ada_qa.json").read_text())["items"]
    v2 = json.loads((ROOT / "data/real/ada_qa_v2.json").read_text())["items"]
    print("## Majority-answer baseline (always give the most common gold)\n")
    core = [it for it in v2 if it.get("image_required", True)]
    print("| group | v1 n | v1 majority | v2 n | v2 majority | v2 image_required n | majority |\n|---|---|---|---|---|---|---|")
    for key in ("kind", "type"):
        t1, t2, t3 = table(v1, key), table(v2, key), table(core, key)
        for k in sorted(set(t1) | set(t2)):
            a, b, c = t1.get(k), t2.get(k), t3.get(k)
            f = lambda x: f"{x[2]:.2f} (`{x[1]}`)" if x else "-"
            print(f"| {key}={k} | {a[0] if a else 0} | {f(a)} | {b[0] if b else 0} | {f(b)} | {c[0] if c else 0} | {f(c)} |")
    models = sorted({m for it in v2 for m in it.get("blind", {})})
    if not models:
        return
    print("\n## Sampled text-only (blind) accuracy, mean over items\n")
    print("| group | n | " + " | ".join(f"{m} blind acc | {m} answerable" for m in models) + " | image_required |")
    print("|---|---|" + "---|---|" * len(models) + "---|")
    groups = defaultdict(list)
    for it in v2:
        groups[f"kind={it['kind']}"].append(it)
        groups[f"type={it['type']}"].append(it)
        groups["ALL"].append(it)
    for g, its in sorted(groups.items(), key=lambda x: (x[0] == "ALL", x[0])):
        cells = []
        for m in models:
            b = [it["blind"][m] for it in its if m in it.get("blind", {})]
            cells.append(f"{sum(x['acc'] or 0 for x in b) / max(len(b), 1):.2f} | {sum(x['answerable'] for x in b)}")
        req = sum(it.get("image_required", True) for it in its)
        print(f"| {g} | {len(its)} | " + " | ".join(cells) + f" | {req}/{len(its)} |")
    print("\n## Items answerable without the figure\n")
    for it in v2:
        if it.get("image_required") is False:
            bl = ", ".join(f"{m} {b['acc'] if b['acc'] is not None else float('nan'):.2f} vs chance {b['chance']:.2f}"
                           for m, b in it["blind"].items())
            print(f"- `{it['id']}` ({it['kind']}, gold `{it['a']}`; blind {bl}): {it['q'][:90]}")


if __name__ == "__main__":
    main()
