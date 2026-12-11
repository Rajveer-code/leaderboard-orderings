"""T6: power of the error-rate homogeneity test, before any per-model human label is read.

Uses only VerifyBench's structure (items per model and answer type, halved because the split holds one
human-correct and one human-incorrect response per question by design) and the pooled false-reject rates
already published in t4_verifybench_errors.json. Labels are simulated:
    logit P(error | model m, type t) = mu_t + sigma * z_m,  z_m ~ N(0, 1),  mu_t set so the mean rate matches.
Test: Q = sum_m (O_m - E_m)^2 / V_m with type-specific pooled rates; null by simulation at sigma = 0.

Run: python scripts/rb_t6_power_sim.py      Out: results/rebuild/t6_power_sim.json
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit

from flipbudget import sources as S
from flipbudget.grader_error import _mu_for as mu_for
from flipbudget.grader_error import q_stat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "t6_power_sim.json"
T4 = ROOT / "results" / "rebuild" / "t4_verifybench_errors.json"
SEED, REPS, ALPHA = 20261211, 4000, 0.05
SIGMAS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]


def simulate(n: np.ndarray, rates: np.ndarray, sigma: float, rng) -> np.ndarray:
    mu = np.array([mu_for(r, sigma) for r in rates])
    z = rng.standard_normal((REPS, n.shape[0], 1))
    return q_stat(rng.binomial(n, expit(mu + sigma * z)), n)


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    rng = np.random.default_rng(SEED)
    recs = S.verifybench("verify_bench")
    g = json.loads(T4.read_text(encoding="utf-8"))["verify_bench"]
    models = sorted({r["model"] for r in recs})
    types = sorted({r["extra"]["answer_type"] for r in recs})
    c = Counter((r["model"], r["extra"]["answer_type"]) for r in recs)
    n = np.array([[round(c[(m, t)] / 2) for t in types] for m in models])
    cells = g["agreement_cells"]
    ab = cells["numeric_and_expression/all_incorrect"]["human_contradicts"] / 500
    cd = (cells["all_types/all_incorrect"]["human_contradicts"] - 500 * ab) / 500
    by = {k: np.array([v["by_answer_type"][t]["false_reject"] for t in types]) for k, v in g["graders"].items()}
    fa = np.array([g["graders"]["xverify"]["by_answer_type"][t]["false_accept"] for t in types])
    tests = {"all_three_reject_right (all types)": (n, np.array([ab, ab, cd, cd])),
             "all_three_reject_right (numeric+expression)": (n[:, :2], np.array([ab, ab])),
             "mathverify_rejects_right": (n, by["mathverify"]), "boxed_rejects_right": (n, by["boxed"]),
             "xverify_rejects_right": (n, by["xverify"]), "xverify_accepts_wrong": (n, fa)}
    res = {"config": {"seed": SEED, "reps": REPS, "alpha": ALPHA, "n_models": len(models), "answer_types": types}, "power": {}}
    for name, (nn, rates) in tests.items():
        crit = np.quantile(simulate(nn, rates, 0.0, rng), 1 - ALPHA)
        res["power"][name] = {"items": int(nn.sum()), "rates_by_type": [round(float(x), 4) for x in rates],
                              **{f"sigma={s}": float(np.mean(simulate(nn, rates, s, rng) > crit)) for s in SIGMAS}}
        print(f"{name:46s}", " ".join(f"{s}:{res['power'][name][f'sigma={s}']:.2f}" for s in SIGMAS))
    res["what_sigma_means"] = {f"sigma={s}": [round(float(expit(mu_for(0.125, s) + s * z)), 3) for z in (-1.96, 0, 1.96)] for s in SIGMAS}
    print("central 95% of model rates around 12.5%:", res["what_sigma_means"])
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
