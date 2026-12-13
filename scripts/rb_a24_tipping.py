"""A24 of ANALYSIS_PLAN_REBUILD.md: the tipping-point Gamma (Gamma*) of every pair on the Table 3 boards.
Gamma* = exp(paired lower 97.5% limit of the log score odds ratio), 1 when that limit is <= 0; an ordering is
certified at Gamma exactly when Gamma* > Gamma. Reported: certification curve, median and 90th percentile, shares at
the reference Gammas (VerifyBench, VAR, pooled), and Gamma* in each native top 10.
Run: python scripts/rb_a24_tipping.py      Out: results/rebuild/a24_tipping.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import rb_p3_certify as P  # noqa: E402
from flipbudget.odds_bound import lor_lower  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "rebuild"
OUT = RES / "a24_tipping.json"
GRID = np.logspace(0, 3, 61)  # Gamma from 1 to 1,000, 20 points per decade


def tipping(lo: np.ndarray, pairs=None) -> np.ndarray:
    """Gamma* of each pair (upper triangle, or the given (i, j) index arrays), in its better-supported direction."""
    i, j = pairs if pairs is not None else np.triu_indices(len(lo), 1)
    best = np.maximum(lo[i, j], lo[j, i])
    return np.where(best > 0, np.exp(np.minimum(best, 700)), 1.0)


def describe(g: np.ndarray, refs: dict) -> dict:
    return {"pairs": int(g.size), "median": float(np.median(g)), "p90": float(np.percentile(g, 90)),
            "separable_share": float((g > 1).mean()), "curve": [float((g > x).mean()) for x in GRID],
            "at": {k: None if v is None else float((g > v).mean()) for k, v in refs.items()}}


def references() -> dict:
    """Reference Gammas per grader: Gamma_cal and its upper limit on VerifyBench (P1), VAR and both pooled (A23)."""
    p1, a23 = (json.loads((RES / f).read_text(encoding="utf-8")) for f in ("p1_heterogeneity.json", "a23_var.json"))
    return {g: {"verifybench": p1[f"gamma_cal_{g}"]["at_estimate"], "verifybench_upper": p1[f"gamma_cal_{g}"]["at_upper_limit"],
                "var": a23["test"][g]["gamma"]["at_estimate"], "pooled": a23["pooled"][g]["gamma"]["at_estimate"],
                "pooled_upper": a23["pooled"][g]["gamma"]["at_upper_limit"]} for g in P.GRADERS}


def top10(nat: np.ndarray, alt: np.ndarray) -> dict:
    """Native top 10, rows in native rank order: Gamma* of the adjacent and of all pairs, under each verdict set."""
    adj = (np.arange(len(nat) - 1), np.arange(1, len(nat)))
    out = {}
    for k, x in (("native", nat), ("grader", alt)):
        lo = lor_lower(x)
        a, every = tipping(lo, adj), tipping(lo)
        out[k] = {"adjacent_median": float(np.median(a)), "adjacent_max": float(a.max()),
                  "all_median": float(np.median(every)), "all_max": float(every.max()), "all_above_1": int((every > 1).sum())}
    return out


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    refs = references()
    res = {"config": {"grid": GRID.tolist(), "references": refs}}
    for name in P.SOURCES:
        models, acc, _ = P.load_source(name)
        res[f"{name}/native"] = {"models": len(models), **describe(tipping(lor_lower(acc["native"])), refs["xverify"])}
        print(name, "native", {k: res[f"{name}/native"][k] for k in ("models", "median", "p90", "separable_share")}, flush=True)
    for grader in P.GRADERS:
        for name in P.SOURCES:
            models, acc, _ = P.load_source(name, xverify=grader == "xverify")
            if grader not in acc or len(models) < 2:
                continue
            _, nat, alt = P.top_board(name, grader)
            r = res[f"{name}/{grader}"] = {"models": len(models), **describe(tipping(lor_lower(acc[grader])), refs[grader]),
                                          "top10": top10(nat, alt)}
            print(name, grader, {k: r[k] for k in ("models", "median", "p90", "at")}, r["top10"], flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
