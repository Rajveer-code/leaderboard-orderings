"""A21 and A22 of ANALYSIS_PLAN_REBUILD.md: how much of "not certified" is item sampling, and how the certified share
moves at the upper 95% limit of Gamma_cal.

A21: share of pairs the items separate at Gamma = 1 (paired lower 97.5% limit of the log score odds ratio above 0),
beside the share certified at Gamma_cal; native top 10 counts. A22: certified share at P1's upper limit.

Run: python scripts/rb_a21_sampling.py      Out: results/rebuild/a21_sampling.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import rb_p3_certify as P  # noqa: E402
from flipbudget.odds_bound import GAMMA_CAL, lor_lower  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "results" / "rebuild" / "p1_heterogeneity.json"
OUT = ROOT / "results" / "rebuild" / "a21_sampling.json"


def separated(lo: np.ndarray, gamma: float) -> np.ndarray:
    """Pairs (upper triangle) whose lower limit exceeds log gamma in either direction."""
    t = np.log(gamma)
    return ((lo > t) | (lo.T > t))[np.triu_indices(len(lo), 1)]


def adjacent(lo: np.ndarray, gamma: float) -> int:
    t = np.log(gamma)
    return int(sum((lo[i, i + 1] > t) or (lo[i + 1, i] > t) for i in range(len(lo) - 1)))


def board(x: np.ndarray, gamma: float, gamma_up: float | None) -> dict:
    lo = lor_lower(x)
    sep, cert = separated(lo, 1.0), separated(lo, gamma)
    return {"models": len(x), "items": int(x.shape[1]), "pairs": int(sep.size),
            "separable_share": float(sep.mean()), "certified_share": float(cert.mean()),
            "kept_of_separable": float(cert.sum() / sep.sum()),
            "certified_share_at_upper": None if gamma_up is None else float(separated(lo, gamma_up).mean())}


def top(nat: np.ndarray, alt: np.ndarray, gamma: float) -> dict:
    ln, la = lor_lower(nat), lor_lower(alt)
    return {"models": len(nat), "pairs": int(len(nat) * (len(nat) - 1) // 2),
            "separable_native": int(separated(ln, 1.0).sum()), "separable_grader": int(separated(la, 1.0).sum()),
            "certified": int(separated(la, gamma).sum()),
            "adjacent_separable_native": adjacent(ln, 1.0), "adjacent_separable_grader": adjacent(la, 1.0),
            "adjacent_certified": adjacent(la, gamma)}


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    p1 = json.loads(P1.read_text(encoding="utf-8"))
    res = {"config": {"gamma_cal": GAMMA_CAL, "gamma_upper": {g: p1[f"gamma_cal_{g}"]["at_upper_limit"] for g in P.GRADERS}}}
    for grader in P.GRADERS:
        gamma, up = GAMMA_CAL[grader], res["config"]["gamma_upper"][grader]
        for name in P.SOURCES:
            models, acc, _ = P.load_source(name, xverify=grader == "xverify")
            if grader not in acc or len(models) < 2:
                continue
            _, nat, alt = P.top_board(name, grader)
            r = res[f"{name}/{grader}"] = {**board(acc[grader], gamma, up), "top": top(nat, alt, gamma)}
            print(f"{name:16s} {grader:10s} separable {100 * r['separable_share']:.1f}% certified {100 * r['certified_share']:.1f}% "
                  f"kept {100 * r['kept_of_separable']:.1f}% | top10 {r['top']}", flush=True)
    res["summary"] = summary(res)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


def summary(res: dict) -> dict:
    """Ranges over boards and graders, for the text."""
    b = [v for k, v in res.items() if k not in ("config", "summary")]
    rng = lambda f: [min(map(f, b)), max(map(f, b))]  # noqa: E731
    return {"separable_share": rng(lambda v: v["separable_share"]), "kept_of_separable": rng(lambda v: v["kept_of_separable"]),
            "top_separable_native": rng(lambda v: v["top"]["separable_native"]),
            "top_separable_grader": rng(lambda v: v["top"]["separable_grader"]),
            "top_separable_any": rng(lambda v: max(v["top"]["separable_native"], v["top"]["separable_grader"])),
            "top_certified_max": max(v["top"]["certified"] for v in b),
            "top_adjacent_separable_native_max": max(v["top"]["adjacent_separable_native"] for v in b),
            "top_pairs": b[0]["top"]["pairs"]}


if __name__ == "__main__":
    main()
