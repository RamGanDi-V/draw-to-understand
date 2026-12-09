"""Small statistics helpers for honest comparisons on small eval sets."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(x, n=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def paired_diff_ci(a, b, n=2000, alpha=0.05, seed=0):
    """CI of mean(b - a) for paired per-item scores (same items, two models)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    return bootstrap_ci(b - a, n, alpha, seed)


def mcnemar_p(a, b):
    """Exact McNemar test on paired binary outcomes (a, b: 0/1 arrays)."""
    from math import comb
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return float(min(1.0, p))
