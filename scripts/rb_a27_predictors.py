"""A27 of ANALYSIS_PLAN_REBUILD.md: does the tipping point find a grader change's reversals better than a simpler number?
Each predictor uses the first grader only; the outcome is whether the second grader reverses the pair.
Run: python scripts/rb_a27_predictors.py      Out: results/rebuild/a27_predictors.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import rb_a25_frontier as A25  # noqa: E402
import rb_p3_certify as P  # noqa: E402
from flipbudget.odds_bound import lor_lower, score_odds_ratio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a27_predictors.json"
SEED, BOOT, MIN_REVERSED = 20261219, 1000, 5
EDGES = (2.0, 10.0)  # addendum: reversals among pairs with a tipping point above each
PREDICTORS = ("tipping", "gap", "z", "log_odds_ratio")


def predictors(x: np.ndarray) -> dict:
    """One number per pair (upper triangle), larger = safer, from the first grader's verdicts."""
    i, j = np.triu_indices(len(x), 1)
    q, n, lo = x.mean(1), x.shape[1], lor_lower(x)
    gap = q[i] - q[j]
    discordant = q[i] + q[j] - 2 * (x.astype(np.float32) @ x.T.astype(np.float32) / n)[i, j]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.abs(gap) / np.sqrt(np.maximum(discordant - gap ** 2, 0) / n)
        lor = np.abs(np.log(score_odds_ratio(q[i], q[j])))
    return {"tipping": np.maximum(lo[i, j], lo[j, i]), "gap": np.abs(gap), "z": np.nan_to_num(z, nan=0.0, posinf=1e9),
            "log_odds_ratio": np.nan_to_num(lor, nan=0.0, posinf=1e9)}


def auc(rank: np.ndarray, safe: np.ndarray, w: np.ndarray) -> float:
    """P(a pair that keeps its order scores above a reversed one), ties half; rank = dense rank of the predictor."""
    k = rank.max() + 1
    pos, neg = np.bincount(rank, w * safe, k), np.bincount(rank, w * ~safe, k)
    below = np.cumsum(neg) - neg
    return float((pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum()))


def evaluate(a: np.ndarray, b: np.ndarray, rng) -> dict:
    i, j = np.triu_indices(len(a), 1)
    qa, qb = a.mean(1), b.mean(1)
    d = (qa[i] - qa[j]) * (qb[i] - qb[j])
    u = d != 0
    safe = d[u] > 0
    by = predictors(a)
    ranks = {k: np.unique(v[u], return_inverse=True)[1] for k, v in by.items()}
    out = {"models": len(a), "untied_pairs": int(u.sum()), "reversed_pairs": int((~safe).sum()), "above": {}}
    for edge in EDGES:
        m = by["tipping"][u] > np.log(edge)
        out["above"][f"{edge:g}"] = {"pairs": int(m.sum()), "reversed": int((~safe & m).sum()),
                                     "share": float((~safe)[m].mean()) if m.any() else None}
    if out["reversed_pairs"] < 1:
        return out
    est = {k: auc(r, safe, np.ones(u.sum())) for k, r in ranks.items()}
    draws = {k: [] for k in PREDICTORS}
    for _ in range(BOOT):
        c = np.bincount(rng.integers(0, len(a), len(a)), minlength=len(a))
        w = (c[i] * c[j])[u].astype(float)
        if (w * ~safe).sum() == 0 or (w * safe).sum() == 0:
            continue
        for k, r in ranks.items():
            draws[k].append(auc(r, safe, w))
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    out["auc"] = {k: {"estimate": est[k], "ci95": ci(draws[k])} for k in PREDICTORS}
    out["tipping_minus"] = {}
    for k in PREDICTORS[1:]:
        lo, hi = ci(np.array(draws["tipping"]) - np.array(draws[k]))
        reading = None if out["reversed_pairs"] < MIN_REVERSED else "better" if lo > 0 else "worse" if hi < 0 else "no different"
        out["tipping_minus"][k] = {"estimate": est["tipping"] - est[k], "ci95": [lo, hi], "reading": reading}
    return out


def boards():
    for name, load in (("helm_omni_math", A25.helm_board), ("arena_hard_v2_hard_prompt", lambda: A25.arena_board("hard_prompt")),
                       ("arena_hard_v2_creative_writing", lambda: A25.arena_board("creative_writing")),
                       ("matharena_aime_2026", A25.matharena_board)):
        b = load()
        yield name, b["a"], b["b"]
    for name in P.SOURCES:
        _, acc, _ = P.load_source(name)
        yield f"{name}/native vs mathverify", acc[P.ORIGINAL.get(name, "native")], acc["mathverify"]
        _, acc, _ = P.load_source(name, xverify=True)
        yield f"{name}/mathverify vs xverify", acc["mathverify"], acc["xverify"]


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    rng = np.random.default_rng(SEED)
    res = {"config": {"seed": SEED, "resamples": BOOT, "min_reversed": MIN_REVERSED}, "boards": {}}
    for name, a, b in boards():
        r = res["boards"][name] = evaluate(a, b, rng)
        print(name, r["models"], "models", r["reversed_pairs"], "/", r["untied_pairs"], r["above"], {k: round(v["estimate"], 3) for k, v in r.get("auc", {}).items()},
              {k: (round(v["estimate"], 3), [round(c, 3) for c in v["ci95"]], v["reading"]) for k, v in r.get("tipping_minus", {}).items()}, flush=True)
    read = [r["tipping_minus"] for r in res["boards"].values() if r["reversed_pairs"] >= MIN_REVERSED]
    res["readings"] = {k: {v: sum(r[k]["reading"] == v for r in read) for v in ("better", "no different", "worse")} for k in PREDICTORS[1:]}
    print(res["readings"])
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
