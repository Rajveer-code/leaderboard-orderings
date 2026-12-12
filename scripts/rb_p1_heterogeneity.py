"""P1 of ANALYSIS_PLAN_REBUILD.md: do grader error rates differ between models on VerifyBench?

Run: python scripts/rb_p1_heterogeneity.py      Out: results/rebuild/p1_heterogeneity.json
"""
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from flipbudget import grader_error as E
from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
VERDICTS = ROOT / "results" / "rebuild" / "t4_verifybench_verdicts.json.gz"
OUT = ROOT / "results" / "rebuild" / "p1_heterogeneity.json"
SEED, NULL_REPS = 20261211, 10_000
TRIO = ("mathverify", "boxed", "xverify")
Z_GAMMA = float(np.sqrt(2) * norm.ppf(0.9875))


def load(split: str = "verify_bench"):
    """(models, types, model index, type index, human label, {grader: accepted})"""
    recs = S.verifybench(split)
    with gzip.open(VERDICTS, "rt", encoding="utf-8") as f:
        v = json.load(f)[split]
    assert v["item_id"] == [r["item_id"] for r in recs]
    models, types = sorted({r["model"] for r in recs}), sorted({r["extra"]["answer_type"] for r in recs})
    m = np.array([models.index(r["model"]) for r in recs])
    t = np.array([types.index(r["extra"]["answer_type"]) for r in recs])
    return models, types, m, t, np.array([r["native"] == 1 for r in recs]), {g: np.array(v[g]) == 1 for g in v if g in TRIO}


def table(event, keep, m, t, shape):
    """(events, trials) as models x types counts over the rows in keep."""
    x, n = np.zeros(shape, int), np.zeros(shape, int)
    np.add.at(n, (m[keep], t[keep]), 1)
    np.add.at(x, (m[keep], t[keep]), event[keep])
    return x, n


def holm(p: dict) -> dict:
    out, worst = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, v * (len(p) - i)))
        out[k] = worst
    return out


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    rng = np.random.default_rng(SEED)
    models, types, m, t, h, acc = load()
    shape = (len(models), len(types))
    reject_all = ~acc["mathverify"] & ~acc["boxed"] & ~acc["xverify"]
    tests = {"all_three_reject_right": (reject_all, h), "mathverify_rejects_right": (~acc["mathverify"], h),
             "boxed_rejects_right": (~acc["boxed"], h), "xverify_rejects_right": (~acc["xverify"], h),
             "xverify_accepts_wrong": (acc["xverify"], ~h)}
    res = {"config": {"seed": SEED, "null_reps": NULL_REPS, "primary": "all_three_reject_right", "types": types}, "tests": {}}
    for name, (event, keep) in tests.items():
        for scope, sel in (("all_types", keep), ("numeric_and_expression", keep & (t < 2))):
            x, n = table(event, sel, m, t, shape)
            if scope != "all_types":
                x, n = x[:, :2], n[:, :2]
            out = {**E.homogeneity(x, n, NULL_REPS, rng), "sigma_mle": E.fit(x, n)["sigma"], "events": int(x.sum()), "trials": int(n.sum())}
            expected = (n * (x.sum(0) / n.sum(0))).sum(1)
            out["by_model"] = {mod: {"events": int(a), "trials": int(b), "expected_if_equal": round(float(e), 2)}
                               for mod, a, b, e in zip(models, x.sum(1), n.sum(1), expected)}
            res["tests"][f"{name}/{scope}"] = out
    res["holm_secondary"] = holm({k: res["tests"][f"{k}/all_types"]["p_value"] for k in tests if k != "all_three_reject_right"})
    for g in ("mathverify", "xverify"):
        sides = {"t": E.homogeneity(*table(acc[g], h, m, t, shape), NULL_REPS, rng) | {"sigma_mle": E.fit(*table(acc[g], h, m, t, shape))["sigma"]},
                 "b": E.homogeneity(*table(acc[g], ~h, m, t, shape), NULL_REPS, rng) | {"sigma_mle": E.fit(*table(acc[g], ~h, m, t, shape))["sigma"]}}
        res[f"gamma_cal_{g}"] = {"sigma_t": sides["t"]["sigma_mle"], "sigma_b": sides["b"]["sigma_mle"],
                                 "sigma_t_ci95": sides["t"]["sigma_ci95"], "sigma_b_ci95": sides["b"]["sigma_ci95"],
                                 "at_estimate": float(np.exp(Z_GAMMA * max(s["sigma_mle"] for s in sides.values()))),
                                 # None: an interval reaches the edge of the sigma grid, so the labels set no upper limit, or is
                                 # empty (sigma_ci95 None: models differ less than equal rates predict, at every sigma)
                                 "at_upper_limit": None if any(s["sigma_ci95"] is None or s["sigma_ci95"][1] >= E.SIGMA_GRID[-1] for s in sides.values())
                                 else float(np.exp(Z_GAMMA * max(s["sigma_ci95"][1] for s in sides.values())))}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, r in res["tests"].items():
        print(f"{k:50s} events {r['events']:4d}/{r['trials']:4d} p={r['p_value']:.4f} sigma {r['sigma_mle']:.2f} {r['sigma_ci95']}")
    print("Holm:", {k: round(v, 4) for k, v in res["holm_secondary"].items()})
    for g in ("mathverify", "xverify"):
        print(g, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res[f"gamma_cal_{g}"].items()})


if __name__ == "__main__":
    main()
