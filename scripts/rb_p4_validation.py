"""P4 of ANALYSIS_PLAN_REBUILD.md: are called orderings right on models the calibration never saw?

For each pair of VerifyBench's 22 models: calibrate on the other 20, compute the ordering confidence from
the grader's verdicts on the pair, compare a called ordering with the human ordering of the same items.
Resumable: finished pairs are kept in DATA/p4_cache.

Run: python scripts/rb_p4_validation.py      Out: results/rebuild/p4_validation.json
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from rb_p1_heterogeneity import load, table

from flipbudget import grader_error as E
from flipbudget import graders as G
from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "p4_validation.json"
SEED, REFITS, DRAWS, BOOT, CALL = 20261211, 200, 2000, 2000, 0.975
GRADERS, CACHE = ("mathverify", "xverify"), S.DATA / "p4_cache"


def pair_confidence(acc, h, m, t, shape, j, k, rng):
    """(confidence that j beats k, confidence that k beats j)"""
    rest = [i for i in range(shape[0]) if i not in (j, k)]
    fits = []
    for side in (h, ~h):
        x, n = table(acc, side, m, t, shape)
        fits.append(E.bootstrap_fits(x[rest], n[rest], REFITS, rng))
    pick = rng.integers(0, REFITS, DRAWS)
    ft, fb = ([f[i] for i in pick] for f in fits)
    draws = []
    for i in (j, k):
        mine = m == i
        weights = np.bincount(t[mine], minlength=shape[1]) / mine.sum()
        draws.append(E.accuracy_draws([acc[mine].mean()], int(mine.sum()), ft, fb, weights, rng)[0])
    return float(E.ordering_confidence(draws[0], draws[1])), float(E.ordering_confidence(draws[1], draws[0]))


def score(rows, human, weight):
    """Among called orderings: weighted share that the human ordering contradicts (human ties counted apart)."""
    called = [(j, k, weight[j] * weight[k]) for j, k, a, b in rows for j, k, c in ((j, k, a), (k, j, b)) if c >= CALL]
    total = sum(w for *_, w in called)
    wrong = sum(w for j, k, w in called if human[j] < human[k])
    return wrong / total if total else None


def main() -> None:
    import psutil
    import truststore
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    truststore.inject_into_ssl()
    models, types, m, t, h, acc = load()
    shape, M = (len(models), len(types)), len(models)
    human = np.array([h[m == i].mean() for i in range(M)])
    res = {"config": {"seed": SEED, "refits": REFITS, "draws": DRAWS, "bootstrap": BOOT, "call": CALL}}
    for g in GRADERS:
        cache = CACHE / f"{g}.jsonl"
        cache.parent.mkdir(parents=True, exist_ok=True)
        rows = [json.loads(x) for x in cache.read_text(encoding="utf-8").splitlines()] if cache.exists() else []
        done = {(r[0], r[1]) for r in rows}
        for n, (j, k) in enumerate(combinations(range(M), 2)):
            if (j, k) in done:
                continue
            if n % 20 == 0:
                G.wait_until_safe(patience_s=1800)
            rng = np.random.default_rng([SEED, j, k, len(g)])  # own stream per pair, so a resumed run is identical
            rows.append([j, k, *pair_confidence(acc[g], h, m, t, shape, j, k, rng)])
            with open(cache, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")
        rng = np.random.default_rng(SEED)
        boots = [score(rows, human, np.bincount(rng.integers(0, M, M), minlength=M)) for _ in range(BOOT)]
        boots = [b for b in boots if b is not None]
        called = [(j, k) for j, k, a, b in rows for j, k, c in ((j, k, a), (k, j, b)) if c >= CALL]
        raw = np.array([acc[g][m == i].mean() for i in range(M)])
        naive = [(j, k) if raw[j] > raw[k] else (k, j) for j, k in combinations(range(M), 2) if raw[j] != raw[k]]
        res[g] = {"pairs": len(rows), "called": len(called), "called_wrong": sum(human[j] < human[k] for j, k in called),
                  "called_human_tie": sum(human[j] == human[k] for j, k in called),
                  "wrong_share": score(rows, human, np.ones(M)), "wrong_share_ci95": [float(np.percentile(boots, q)) for q in (2.5, 97.5)] if boots else None,
                  "naive_score_order_wrong": sum(human[j] < human[k] for j, k in naive), "naive_pairs": len(naive)}
        print(g, res[g], flush=True)
    res["models"] = {mod: {"items": int((m == i).sum()), "human": round(float(human[i]), 4),
                           **{g: round(float(acc[g][m == i].mean()), 4) for g in ("mathverify", "xverify")}} for i, mod in enumerate(models)}
    OUT.write_text(json.dumps(res, indent=1, default=int), encoding="utf-8")


if __name__ == "__main__":
    main()
