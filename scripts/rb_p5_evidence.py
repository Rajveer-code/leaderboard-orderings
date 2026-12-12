"""P5 of ANALYSIS_PLAN_REBUILD.md, run as amendment A9: how much human evidence does the calibration need?

Recalibrates each grader on random subsets of VerifyBench (k models, L labels each; 100 subsets per setting) and
reports, per subset, Gamma_cal at the estimate, the share of MATH-Hard pairs called by the calibrated confidence
(P3's primary) and the share called by the odds-bound rule at that Gamma_cal (A9). Each recalibration follows P4:
200 refits, 2,000 draws picked from them. Finished subsets are kept in DATA/p5_cache.jsonl, so a stopped run resumes.

Run: python scripts/rb_p5_evidence.py      Out: results/rebuild/p5_evidence.json
"""
import json
from pathlib import Path

import numpy as np
import rb_p3_certify as P3
from rb_p1_heterogeneity import Z_GAMMA, load, table
from rb_p2_reversals import load_source

from flipbudget import grader_error as E
from flipbudget import graders as G
from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
OUT, CACHE = ROOT / "results" / "rebuild" / "p5_evidence.json", S.DATA / "p5_cache.jsonl"
SEED, REFITS, DRAWS, SUBSETS = 20261211, 200, 2000, 100
MODELS, LABELS = (5, 10, 15, 22), (10, 20, 40, None)  # None: all of each model's labels
GRADERS = ("mathverify", "xverify")


def draw(k, L, s, m, t, h, n_models, n_types):
    """(chosen models, row mask, redraws): k models, then L labels of each, both without replacement; redrawn while
    some answer type lacks a human-right or a human-wrong label (amendment A9)."""
    rng = np.random.default_rng([SEED, k, L or 0, s])
    redraws = 0
    while True:
        chosen = np.sort(rng.choice(n_models, k, replace=False))
        keep = np.zeros(len(m), bool)
        for j in chosen:
            idx = np.flatnonzero(m == j)
            keep[idx if L is None else rng.choice(idx, min(L, len(idx)), replace=False)] = True
        if all(np.bincount(t[keep & side], minlength=n_types).all() for side in (h, ~h)):
            return chosen, keep, redraws
        redraws += 1


def recalibrate(event, h, keep, chosen, m, t, shape, rng):
    """Gamma_cal at the estimate and P4-style draws for both error sides, fitted on the subset only."""
    sides = [tuple(a[chosen] for a in table(event, keep & side, m, t, shape)) for side in (h, ~h)]
    sigma = max(E.fit(x, n)["sigma"] for x, n in sides)
    pick = rng.integers(0, REFITS, DRAWS)
    ft, fb = ([f[i] for i in pick] for f in (E.bootstrap_fits(x, n, REFITS, rng) for x, n in sides))
    return float(np.exp(Z_GAMMA * sigma)), ft, fb


def board():
    """MATH-Hard verdict matrices (A7: xVerify on its 90 random-sample models) and the answer-type weights."""
    gold = json.loads((S.DATA / "verdicts" / "items_oll_v2_mathhard.json").read_text(encoding="utf-8"))["gold"]
    return {g: load_source("oll_v2_mathhard", xverify=g == "xverify")[1][g] for g in GRADERS}, P3.numeric_share("oll_v2_mathhard", gold)


def main() -> None:
    import psutil
    import truststore
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    truststore.inject_into_ssl()
    models, types, m, t, h, acc = load()
    shape = (len(models), len(types))
    X, numeric = board()
    w = np.array([{P3.NUMERIC: numeric, P3.EXPRESSION: 1 - numeric}.get(x, 0.0) for x in types])
    up = {g: np.triu_indices(len(X[g]), 1) for g in GRADERS}
    rows = [json.loads(x) for x in CACHE.read_text(encoding="utf-8").splitlines()] if CACHE.exists() else []
    done = {(r["k"], r["L"], r["s"]) for r in rows}
    for k in MODELS:
        for L in LABELS:
            for s in range(SUBSETS):
                if (k, L, s) in done:
                    continue
                if s % 20 == 0:
                    G.wait_until_safe(patience_s=1800)
                chosen, keep, redraws = draw(k, L, s, m, t, h, len(models), len(types))
                row = {"k": k, "L": L, "s": s, "labels": int(keep.sum()), "redraws": redraws}
                for g in GRADERS:
                    gamma, ft, fb = recalibrate(acc[g], h, keep, chosen, m, t, shape, np.random.default_rng([SEED, k, L or 0, s, len(g)]))
                    conf = P3.confidence(X[g].mean(1), X[g].shape[1], ft, fb, w, np.random.default_rng([SEED, k, L or 0, s, len(g)]))
                    called, rule = conf >= P3.CALL, P3.gamma_rule(X[g], gamma)
                    row[g] = {"gamma_cal": gamma, "called_share": float((called | called.T)[up[g]].mean()),
                              "gamma_rule_share": float((rule | rule.T)[up[g]].mean())}
                rows.append(row)
                with open(CACHE, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            print(f"k={k:2d} L={L or 'all'}: done", flush=True)
    pct = lambda v: {"median": float(np.median(v)), "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5))}  # noqa: E731
    res = {"config": {"seed": SEED, "refits": REFITS, "draws": DRAWS, "subsets": SUBSETS, "numeric_weight": numeric,
                      "board_models": {g: len(X[g]) for g in GRADERS}}}
    for k in MODELS:
        for L in LABELS:
            sel = [r for r in rows if r["k"] == k and r["L"] == L]
            res[f"{k}x{L or 'all'}"] = {"subsets": len(sel), "labels_median": float(np.median([r["labels"] for r in sel])),
                                        "redraws": sum(r["redraws"] for r in sel),
                                        **{g: {o: pct([r[g][o] for r in sel]) for o in ("gamma_cal", "called_share", "gamma_rule_share")}
                                           for g in GRADERS}}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
