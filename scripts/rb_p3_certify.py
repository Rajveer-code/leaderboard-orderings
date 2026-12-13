"""P3 of ANALYSIS_PLAN_REBUILD.md: which leaderboard orderings survive a grader whose errors depend on the model?

Calibrates on VerifyBench's human labels, carries the error-rate distribution to each leaderboard, and calls an
ordering when its confidence reaches 0.975. Reads DATA/verdicts (scripts/rb_p2_grade.py).

Run: python scripts/rb_p3_certify.py      Out: results/rebuild/p3_certified.json
"""
import json
import re
from pathlib import Path

import numpy as np
from rb_p1_heterogeneity import load as load_verifybench
from rb_p1_heterogeneity import table
from rb_p2_grade import jobs
from rb_p2_reversals import load_source

from flipbudget import grader_error as E
from flipbudget import graders as G
from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
OUT, P1 = ROOT / "results" / "rebuild" / "p3_certified.json", ROOT / "results" / "rebuild" / "p1_heterogeneity.json"
SEED, DRAWS, BOOT, CALL, K = 20261211, 2000, 2000, 0.975, 10
SOURCES = {"oll_v2_mathhard": "oll_v2", "oll_v1_gsm8k": "oll_v1_gsm8k", "helm_lite_gsm": "helm", "helm_lite_math": "helm"}
GRADERS = ("mathverify", "xverify")
ORIGINAL = {"oll_v2_mathhard": "em_2024"}  # plan amendment A4: the recorded MATH score mixes three graders
NUMERIC, EXPRESSION = "A - Numeric Values", "B - Expressions"  # VerifyBench answer types
PLAIN_NUMBER = re.compile(r"-?\$?\d[\d,]*(\.\d+)?%?")


def numeric_share(name: str, gold: list) -> float:
    """Weight of the "numeric" answer type (plan P3): 1 for GSM8K; for MATH, the share of reference final answers that
    are plain numbers. HELM's references are worked solutions, so the final answer is taken first (amendment A7)."""
    return 1.0 if "gsm" in name else float(np.mean([bool(PLAIN_NUMBER.fullmatch(G.final_answer(str(g)).strip().strip("$"))) for g in gold]))


def calibration(grader: str, rng) -> tuple[list, list]:
    """DRAWS refits of the grader's acceptance rates given human-correct and given human-incorrect."""
    models, types, m, t, h, acc = load_verifybench()
    shape = (len(models), len(types))
    return types, *(E.bootstrap_fits(*table(acc[grader], side, m, t, shape), DRAWS, rng) for side in (h, ~h))


def confidence(scores, n_items, fits_t, fits_b, weights, rng, corr=0.0) -> np.ndarray:
    """(models x models) share of draws in which the row model is more accurate than the column model."""
    d = E.accuracy_draws(scores, n_items, fits_t, fits_b, weights, rng, corr)
    return np.stack([E.ordering_confidence(d[i], d) for i in range(len(d))])


def lor_lower(x: np.ndarray, crit: float = 1.959964) -> np.ndarray:
    """(models x models) paired lower limit of the log score odds ratio of row over column; -inf where undefined."""
    q = x.mean(1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = ((x - q[:, None]) / (q * (1 - q))[:, None]).astype(np.float32)
        s = z @ z.T
        var = np.maximum(np.diag(s)[:, None] + np.diag(s)[None, :] - 2 * s, 0) / x.shape[1] ** 2
        lor = np.log(E.score_odds_ratio(q[:, None], q[None, :]))
        return np.nan_to_num(lor - crit * np.sqrt(var), nan=-np.inf)


def gamma_rule(x: np.ndarray, gamma: float, crit: float = 1.959964) -> np.ndarray:
    """Row beats column when the paired lower limit (97.5% by default) of the score odds ratio exceeds gamma."""
    return lor_lower(x, crit) > np.log(gamma)


def summary(conf: np.ndarray, native: np.ndarray, rng) -> dict:
    """Share of all pairs called (interval: models resampled) and how often the call opposes the native order."""
    M = len(conf)
    called = (conf >= CALL).astype(np.float32)
    either = called + called.T
    against = called * (native[:, None] < native[None, :])
    up = np.triu_indices(M, 1)
    boots = []
    for _ in range(BOOT):
        w = np.bincount(rng.integers(0, M, M), minlength=M).astype(np.float32)
        pairs = w.sum() ** 2 - (w ** 2).sum()
        boots.append((w @ either @ w) / pairs)
    return {"pairs": len(up[0]), "called": int(either[up].sum()), "called_share": float(either[up].mean()),
            "called_share_ci95": [float(np.percentile(boots, p)) for p in (2.5, 97.5)], "called_against_native": int(against.sum())}


def top_board(name: str, grader: str):
    """Native top K among the graded candidates (plan amendment A2): keys and verdict matrices."""
    rows = []
    keys = [k for k, _ in jobs(SOURCES[name])] if name.startswith("helm") else S.native_top_candidates(SOURCES[name])
    for key in keys:
        path = S.DATA / "verdicts" / name / (S._safe(key.replace("/", "__")) + ".json")
        if path.exists():
            v = json.loads(path.read_text(encoding="utf-8"))["verdicts"]
            if grader in v:
                rows.append((key, *(np.frombuffer(v[g].encode(), np.uint8) == ord("1") for g in ("native", grader))))
    rows.sort(key=lambda r: (-r[1].sum(), r[0]))
    rows = rows[:K]
    return [r[0] for r in rows], np.array([r[1] for r in rows], np.uint8), np.array([r[2] for r in rows], np.uint8)


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    p1 = json.loads(P1.read_text(encoding="utf-8"))
    res = {"config": {"seed": SEED, "draws": DRAWS, "bootstrap": BOOT, "call": CALL, "k": K}}
    for grader in GRADERS:
        types, fits_t, fits_b = calibration(grader, np.random.default_rng(SEED))
        gamma = p1[f"gamma_cal_{grader}"]["at_estimate"]
        for name in SOURCES:
            models, acc, counts = load_source(name, xverify=grader == "xverify")
            if grader not in acc or len(models) < 2:
                continue
            gold = json.loads((S.DATA / "verdicts" / f"items_{name}.json").read_text(encoding="utf-8"))["gold"]
            numeric = numeric_share(name, gold)
            weights = np.array([{NUMERIC: numeric, EXPRESSION: 1 - numeric}.get(t, 0.0) for t in types])
            assert abs(weights.sum() - 1) < 1e-9, types
            x, native = acc[grader], acc[ORIGINAL.get(name, "native")].mean(1)
            r = res[f"{name}/{grader}"] = {**counts, "numeric_weight": numeric, "gamma_cal": gamma}
            for label, corr in (("independent", 0.0), ("corr+1", 1.0), ("corr-1", -1.0)):
                conf = confidence(x.mean(1), x.shape[1], fits_t, fits_b, weights, np.random.default_rng(SEED), corr)
                r[label] = summary(conf, native, np.random.default_rng(SEED))
            g = gamma_rule(x, gamma)
            r["gamma_rule_share"] = float((g | g.T)[np.triu_indices(len(x), 1)].mean())
            keys, nat, alt = top_board(name, grader)
            conf = confidence(alt.mean(1), alt.shape[1], fits_t, fits_b, weights, np.random.default_rng(SEED))
            rule = gamma_rule(alt, gamma)
            r["top"] = {"models": keys, "native": nat.mean(1).round(4).tolist(), grader: alt.mean(1).round(4).tolist(),
                        "adjacent_confidence": [float(conf[i, i + 1]) for i in range(len(keys) - 1)],
                        "adjacent_called_in_order": int(sum(conf[i, i + 1] >= CALL for i in range(len(keys) - 1))),
                        "adjacent_called_against": int(sum(conf[i + 1, i] >= CALL for i in range(len(keys) - 1))),
                        "adjacent_gamma_rule": int(sum(rule[i, i + 1] or rule[i + 1, i] for i in range(len(keys) - 1)))}
            i = r["independent"]
            print(f"{name:16s} {grader:10s} M={len(models)} called {100 * i['called_share']:.1f}% {np.round(100 * np.array(i['called_share_ci95']), 1)} "
                  f"against native {i['called_against_native']} | gamma rule {100 * r['gamma_rule_share']:.1f}% | adjacent top-{K}: "
                  f"{r['top']['adjacent_called_in_order']} in order, {r['top']['adjacent_called_against']} against", flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
