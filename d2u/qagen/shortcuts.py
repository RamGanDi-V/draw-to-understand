"""Anti-shortcut checks for generated QA.

1. balance()            cap how often one answer appears per template (yes/no -> 50/50)
2. blind_baseline()     best text-only guess per template, learned on OTHER plans
                        (leave-one-plan-out majority). Templates where this is far above
                        chance are answerable from priors, not from the drawing.
3. text_only_filter()   run any answerer WITHOUT the image k times; drop items it always
                        gets right (works with a VLM fed a blank image, or an LLM).
4. leakage()            answer text that literally appears in the question.
5. visible()            every evidence element must actually be drawn on the sheet
                        (e.g. symbol counts are dropped at density 0).
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict


def balance(items, max_share=0.5, seed=0, min_keep=2):
    """Per template, keep at most ceil(max_share * n) items with the same answer; yes/no gets exact 50/50."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for it in items:
        by[it["template"]].append(it)
    out = []
    for t, its in by.items():
        rng.shuffle(its)
        cnt = Counter(i["answer"] for i in its)
        if its[0]["answer_type"] == "yesno" and len(cnt) == 2:
            cap = min(cnt.values())
        else:
            cap = max(min_keep, math.ceil(max_share * len(its)) if len(cnt) > 1 else len(its))
            cap = min(cap, max(min_keep, sorted(cnt.values())[-2] if len(cnt) > 1 else cap))
        seen = Counter()
        for i in its:
            if seen[i["answer"]] < cap:
                out.append(i); seen[i["answer"]] += 1
    return out


def answer_stats(items):
    """Per template: n, number of distinct answers, majority share, normalised entropy."""
    by = defaultdict(Counter)
    for it in items:
        by[it["template"]][it["answer"]] += 1
    rows = {}
    for t, c in by.items():
        n = sum(c.values())
        H = -sum(v / n * math.log(v / n) for v in c.values())
        rows[t] = dict(n=n, distinct=len(c), majority=round(max(c.values()) / n, 2),
                       entropy=round(H / math.log(len(c)), 2) if len(c) > 1 else 0.0)
    return rows


def blind_baseline(items):
    """Leave-one-plan-out majority answer per template = what a text-only model could learn from priors."""
    by = defaultdict(list)
    for it in items:
        by[it["template"]].append(it)
    res = {}
    for t, its in by.items():
        hits = 0
        for it in its:
            others = Counter(o["answer"] for o in its if o["plan"] != it["plan"])
            if others and others.most_common(1)[0][0] == it["answer"]:
                hits += 1
        res[t] = round(hits / len(its), 2)
    return res


def text_only_filter(items, answer_fn, k=3, score_fn=None):
    """answer_fn(prompt) -> text, called WITHOUT an image. Items answered correctly in all k tries are
    dropped (they test priors or question wording, not drawing reading). Returns (kept, dropped)."""
    from .qa import score
    score_fn = score_fn or score
    kept, dropped = [], []
    for it in items:
        ok = sum(score_fn(it, answer_fn(it["prompt"])) for _ in range(k))
        (dropped if ok == k else kept).append(it)
    return kept, dropped


def prior_guess_fn(items):
    """A cheap stand-in for a text-only model: answers with the global majority of the template whose
    question wording matches best. Use a real LLM/VLM (blank image) in the notebook for the paper."""
    maj = {t: Counter(i["answer"] for i in items if i["template"] == t).most_common(1)[0][0]
           for t in {i["template"] for i in items}}
    q2t = {i["prompt"]: i["template"] for i in items}

    def fn(prompt):
        return maj.get(q2t.get(prompt), "")
    return fn


def leakage(items):
    bad = []
    for it in items:
        a = it["answer"]
        if it["answer_type"] in ("int", "tag", "room") and re.search(rf"(?<![\w.]){re.escape(a)}(?![\w.])", it["question"]):
            bad.append(it["id"])
    return bad


def visible(items, rendered):
    """Keep items whose evidence elements were all drawn (have a pixel box) on some sheet."""
    boxes = {}
    for sh in rendered["sheets"]:
        boxes.update(sh["boxes"])
    keep = []
    for it in items:
        if all(e in boxes for e in it["evidence"]):
            keep.append(it)
    return keep
