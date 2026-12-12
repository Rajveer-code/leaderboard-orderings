"""P2 of ANALYSIS_PLAN_REBUILD.md: how often does swapping the grader reverse a pair of models?

Reads DATA/verdicts (scripts/rb_p2_grade.py) and IndiaFinBench. For the Open LLM Leaderboard only the
unbroken prefix of the random order is used, so the models are a simple random sample.

Run: python scripts/rb_p2_reversals.py      Out: results/rebuild/p2_reversals.json
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from rb_p2_grade import GRADERS, XV_RANDOM_N, jobs
from scipy.stats import norm

from flipbudget import grader_error as E
from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "p2_reversals.json"
SEED, BOOT, ALPHA = 20261211, 2000, 0.05


def load_source(name: str, xverify: bool = False) -> tuple[list[str], dict, dict]:
    """(models, {grader: models x items 0/1 matrix}, counts). A timeout or unparsed output counts as not accepted.
    With xverify: the xVerify sample's random part (plan section 4, amendment A6), xVerify included."""
    if name == "indiafinbench":
        recs = {m: sorted(S.indiafinbench(m), key=lambda r: r["item_id"]) for m in S.indiafinbench_models()}
        judged = {m: [r["extra"]["judge"] for r in rs] for m, rs in recs.items()}
        return list(recs), {"native": np.array([[r["native"] for r in rs] for rs in recs.values()], np.uint8),
                            "judge": np.array(list(judged.values()), np.uint8)}, {"models": len(recs), "excluded": 0, "timeouts": {}}
    order = {"oll_v2_mathhard": "oll_v2", "oll_v2_ifeval": "oll_v2", "oll_v1_gsm8k": "oll_v1_gsm8k"}.get(name, "helm")
    log = S.DATA / "verdicts" / f"excluded_{order}.jsonl"
    excluded = {d["key"] for d in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if d["source"] == name} if log.exists() else set()
    graders = GRADERS[name] + ["xverify"] * xverify
    models, rows, n_excluded = [], [], 0
    for key, _ in jobs(order):
        if xverify and order != "helm" and len(models) == XV_RANDOM_N:
            break
        path = S.DATA / "verdicts" / name / (S._safe(key.replace("/", "__")) + ".json")
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            models.append(key)
            rows.append(d["verdicts"])
        elif key in excluded:
            n_excluded += 1
        else:
            break  # not processed yet: the prefix ends here
    acc = {g: np.array([np.frombuffer(r[g].encode(), np.uint8) == ord("1") for r in rows], np.uint8) for g in graders}
    return models, acc, {"models": len(models), "excluded": n_excluded,
                         "timeouts": {g: sum(r[g].count("-") for r in rows) for g in graders}}


def compare(a: np.ndarray, b: np.ndarray, rng) -> dict:
    """Reversals between graders a and b (models x items). DEFINITIONS.md: pairs tied under either are left out."""
    M, N = a.shape
    n_pairs = M * (M - 1) // 2
    crit = norm.ppf(1 - ALPHA / (2 * 2 * n_pairs))
    gaps, sig = [], []
    for x in (a, b):
        x = x.astype(np.float32)
        c, both = x.sum(1), x @ x.T
        disagree = c[:, None] + c[None, :] - 2 * both
        gap = c[:, None] - c[None, :]
        gaps.append(gap)
        sig.append(np.abs(gap) > crit * np.sqrt(np.maximum(disagree, 1e-9)))  # McNemar z
    reversed_ = (gaps[0] * gaps[1] < 0).astype(np.float32)
    untied = (gaps[0] * gaps[1] != 0).astype(np.float32)
    clear = reversed_ * sig[0] * sig[1]
    stats = {"reversed": [], "clear": []}
    for _ in range(BOOT):
        w = np.bincount(rng.integers(0, M, M), minlength=M).astype(np.float32)  # a model never pairs with its own copy
        denom = w @ untied @ w
        stats["reversed"].append(w @ reversed_ @ w / denom)
        stats["clear"].append(w @ clear @ w / denom)
    up = np.triu_indices(M, 1)
    q = [x.mean(1) for x in (a, b)]
    hit = clear[up] > 0
    gamma = E.label_free_gamma(q[0][up[0]][hit], q[0][up[1]][hit], q[1][up[0]][hit], q[1][up[1]][hit])
    ci = lambda k: [float(np.percentile(stats[k], p)) for p in (2.5, 97.5)]  # noqa: E731
    return {"pairs": n_pairs, "untied_pairs": int(untied[up].sum()), "reversed_pairs": int(reversed_[up].sum()),
            "reversed_share": float(reversed_[up].sum() / untied[up].sum()), "reversed_share_ci95": ci("reversed"),
            "reversed_share_ties_kept": float(reversed_[up].sum() / n_pairs),
            "beyond_noise_pairs": int(hit.sum()), "beyond_noise_share": float(hit.sum() / untied[up].sum()), "beyond_noise_share_ci95": ci("clear"),
            # a model scoring 0 under one grader makes the bound infinite: report the maximum as is (inf), not interpolated (nan)
            "label_free_gamma_beyond_noise": {"50": float(np.percentile(gamma, 50)), "90": float(np.percentile(gamma, 90)), "100": float(gamma.max()),
                                              "infinite": int(np.isinf(gamma).sum())} if hit.any() else None,
            "mean_score": [float(x.mean()) for x in (a, b)]}


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    res = {"config": {"seed": SEED, "bootstrap": BOOT, "alpha": ALPHA}}
    for name in [*GRADERS, "indiafinbench"]:
        models, acc, counts = load_source(name)
        if len(models) < 2:
            continue
        res[name] = {**counts, "items": next(iter(acc.values())).shape[1], "comparisons": {}}
        for g, h in combinations(acc, 2):
            r = res[name]["comparisons"][f"{g} vs {h}"] = compare(acc[g], acc[h], np.random.default_rng(SEED))
            print(f"{name:16s} M={len(models):4d} {g + ' vs ' + h:30s} reversed {100 * r['reversed_share']:5.1f}% "
                  f"[{100 * r['reversed_share_ci95'][0]:.1f}, {100 * r['reversed_share_ci95'][1]:.1f}]  beyond noise {r['beyond_noise_pairs']} "
                  f"({100 * r['beyond_noise_share']:.2f}%)  gamma {r['label_free_gamma_beyond_noise']}", flush=True)
        if name in GRADERS and "ifeval" not in name:  # IFEval has no reference answer for xVerify
            models, acc, counts = load_source(name, xverify=True)
            xs = res[name]["xverify_sample"] = {**counts, "comparisons": {}}
            for g in GRADERS[name]:
                r = xs["comparisons"][f"{g} vs xverify"] = compare(acc[g], acc["xverify"], np.random.default_rng(SEED))
                print(f"{name:16s} M={len(models):4d} {g + ' vs xverify':30s} reversed {100 * r['reversed_share']:5.1f}% "
                      f"[{100 * r['reversed_share_ci95'][0]:.1f}, {100 * r['reversed_share_ci95'][1]:.1f}]  beyond noise {r['beyond_noise_pairs']} "
                      f"({100 * r['beyond_noise_share']:.2f}%)  gamma {r['label_free_gamma_beyond_noise']}", flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
