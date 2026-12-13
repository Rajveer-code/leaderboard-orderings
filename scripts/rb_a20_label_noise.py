"""Amendment A20 (post hoc): can VerifyBench label noise explain Section 5's model-dependent grader error?

(a) Homogeneity of split verdicts on human-right answers (the three graders disagree), which a mislabelled wrong
answer produces only through a false accept. (b) Tipping point: how many of P1's events, removed greedily as label
errors, bring P1's p-value to 0.05.

Run: PYTHONPATH="scripts;src" python scripts/rb_a20_label_noise.py     Out: results/rebuild/a20_label_noise.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rb_p1_heterogeneity as P1
from flipbudget import grader_error as E

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a20_label_noise.json"
SEED, REPS, ALPHA = 20261214, 10_000, 0.05


def p_value(x: np.ndarray, n: np.ndarray) -> float:
    """P1's Monte Carlo p-value, with the same draws at every call (common random numbers)."""
    rng = np.random.default_rng(SEED)
    null = E._null(n, x.sum(0) / n.sum(0), 0.0, REPS, rng)
    return float((1 + np.sum(null >= E.q_stat(x, n))) / (REPS + 1))


def tipping_point(x: np.ndarray, n: np.ndarray, alpha: float = ALPHA) -> dict:
    """Remove events one at a time (x - 1 and n - 1 in one model-type cell), each time the one that lowers the
    statistic most, until p >= alpha. Greedy, so the count is an upper bound on the fewest removals needed."""
    x, n, path = x.copy(), n.copy(), []
    p = p_value(x, n)
    while p < alpha and x.sum() > 0:
        cells = np.argwhere(x > 0)
        q = []
        for i, j in cells:
            x[i, j] -= 1; n[i, j] -= 1  # noqa: E702
            q.append(E.q_stat(x, n))
            x[i, j] += 1; n[i, j] += 1  # noqa: E702
        i, j = cells[int(np.argmin(q))]
        x[i, j] -= 1; n[i, j] -= 1  # noqa: E702
        path.append([int(i), int(j)])
        p = p_value(x, n)
    return {"removed": len(path), "p_after": p, "path": path}


def main() -> None:
    models, types, m, t, h, acc = P1.load()
    shape = (len(models), len(types))
    n_acc = sum(acc[g].astype(int) for g in P1.TRIO)
    reject_all, split = n_acc == 0, (n_acc > 0) & (n_acc < len(P1.TRIO))
    res = {"config": {"seed": SEED, "reps": REPS, "alpha": ALPHA, "types": types}}
    x, n = P1.table(split, h, m, t, shape)
    out = E.homogeneity(x, n, REPS, np.random.default_rng(SEED))
    res["split_right"] = {**out, "events": int(x.sum()), "trials": int(n.sum()),
                          "by_model": {mod: [int(a), int(b)] for mod, a, b in zip(models, x.sum(1), n.sum(1))}}
    x, n = P1.table(reject_all, h, m, t, shape)
    res["tipping_point"] = {"events": int(x.sum()), "p_start": p_value(x, n), **tipping_point(x, n)}
    res["tipping_point"]["share_of_events"] = res["tipping_point"]["removed"] / res["tipping_point"]["events"]
    res["tipping_point"]["models_touched"] = len({i for i, _ in res["tipping_point"]["path"]})
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    s, tp = res["split_right"], res["tipping_point"]
    print(f"split verdicts: {s['events']}/{s['trials']} p={s['p_value']:.4f} sigma CI {s['sigma_ci95']}")
    print(f"tipping point: {tp['removed']} of {tp['events']} events ({100 * tp['share_of_events']:.1f}%), "
          f"{tp['models_touched']} models; p {tp['p_start']:.4f} -> {tp['p_after']:.4f}")


if __name__ == "__main__":
    main()
