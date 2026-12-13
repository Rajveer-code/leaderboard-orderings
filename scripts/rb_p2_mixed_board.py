"""Plan amendment A4, descriptive: one MATH column, two graders.

Before the February 2025 re-grade the Open LLM Leaderboard ranked models scored by MATH task version 1.0 against
models scored by version 2.0. Share of model pairs affected, and how often the published order of such a pair
reverses when both models get the same grader. Models are the random sample of scripts/rb_p2_grade.py.

A13: the published table (last revision before the re-grade) had been re-scored; for each model, whether its published
score is its version 1.0 or 2.0 score, and the mixed pairs of the table itself.

Run: python scripts/rb_p2_mixed_board.py      Out: results/rebuild/p2_mixed_board.json
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rb_p2_reversals import load_source

from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "p2_mixed_board.json"
SEED, BOOT = 20261211, 2000
LAST_V1, FIRST_V2, REGRADE = "2024-10-30", "2024-11-06", "2025-02-13"  # run dates; see the plan
TOL = 0.01  # A13: published score equals a grade when within this many points


def published_scores(keys: list) -> np.ndarray:
    """A13: each model's MATH Lvl 5 scores in the last table before the re-grade (one per listed precision); [] if absent."""
    repo, rev, col, _ = S.TABLES["oll_v2"]
    rows = pq.read_table(next((S.DATA / "listings").glob(f"oll_v2_table_{rev}*.parquet")), columns=["fullname", col]).to_pylist()
    pub = {}
    for r in rows:
        pub.setdefault(r["fullname"], []).append(r[col])
    return [pub.get(k.split("/")[-1].removesuffix("-details").replace("__", "/", 1), []) for k in keys]


def bootstrap_share(rev: np.ndarray, mixed: np.ndarray, rng) -> list:
    boots = []
    for _ in range(BOOT):
        w = np.bincount(rng.integers(0, len(mixed), len(mixed)), minlength=len(mixed)).astype(float)
        boots.append((w @ rev @ w) / max(w @ mixed @ w, 1e-9))
    return [float(np.percentile(boots, q)) for q in (2.5, 97.5)]


def reversed_pairs(published: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Pairs ordered oppositely by the two score vectors; pairs tied under either do not count."""
    return np.sign(published[:, None] - published[None, :]) * np.sign(uniform[:, None] - uniform[None, :]) < 0


def table_check(keys, runs, score, early, late, rng) -> dict:
    """A13: is each model's published score its version 1.0 or 2.0 score, and how mixed was the published table?"""
    n = 1324  # MATH-Hard items
    pct = {g: 100 * score[g] / n for g in ("em_2024", "em_v2")}
    pub = published_scores(keys)
    listed = np.array([len(p) > 0 for p in pub])
    differ = np.abs(pct["em_2024"] - pct["em_v2"]) >= TOL
    shows = {g: np.array([any(abs(x - pct[g][i]) < TOL for x in p) for i, p in enumerate(pub)]) & differ for g in pct}
    out = {"tolerance_points": TOL, "listed": int(listed.sum()), "not_listed": int((~listed).sum())}
    for name, grp in (("run_before_switch", early), ("run_after_switch", late)):
        sel = grp & listed & differ
        out[name] = {"two_grades_differ": int(sel.sum()), "published_equals_v1": int(shows["em_2024"][sel].sum()),
                     "published_equals_v2": int(shows["em_v2"][sel].sum())}
    v1, v2 = shows["em_2024"], shows["em_v2"] & ~shows["em_2024"]
    mixed = (v1[:, None] & v2[None, :]) | (v2[:, None] & v1[None, :])
    published = np.where(v1, score["em_2024"], score["em_v2"])
    rev = mixed & reversed_pairs(published, score["em_v2"])
    out["mixed_pairs"] = int(mixed.sum() // 2)
    out["reversed_under_uniform_em_v2"] = {"pairs": int(rev.sum() // 2), "share_of_mixed": float(rev.sum() / max(mixed.sum(), 1)),
                                           "ci95": bootstrap_share(rev, mixed, rng)}
    return out


def main() -> None:
    runs, keys, score = [], [], {g: [] for g in ("native", "em_2024", "em_v2")}
    models, _, _ = load_source("oll_v2_mathhard")  # the random sample: the unbroken prefix of the random order
    for key in models:
        d = json.loads((S.DATA / "verdicts" / "oll_v2_mathhard" / (S._safe(key.replace("/", "__")) + ".json")).read_text(encoding="utf-8"))
        if d["run"] < REGRADE:
            runs.append(d["run"])
            keys.append(key)
            for g in score:
                score[g].append(d["verdicts"][g].count("1"))
    runs, score = np.array(runs), {g: np.array(v) for g, v in score.items()}
    v1 = score["native"] == score["em_2024"]
    v2 = score["native"] == score["em_v2"]
    early, late = runs < LAST_V1, runs >= FIRST_V2
    mixed = early[:, None] & late[None, :]
    res = {"models": len(runs), "run_before_switch": int(early.sum()), "run_after_switch": int(late.sum()), "between": int((~early & ~late).sum()),
           "recorded_total_equals_v1_before_switch": int(v1[early].sum()), "recorded_total_equals_v2_after_switch": int(v2[late].sum()),
           "recorded_total_differs": [{"key": k, "run": r, **{g: int(score[g][i]) for g in score}} for i, (k, r) in enumerate(zip(keys, runs))
                                      if not (v1[i] if early[i] else v2[i] if late[i] else False)],
           "pairs": len(runs) * (len(runs) - 1) // 2, "mixed_pairs": int(mixed.sum())}
    rng = np.random.default_rng(SEED)
    for g in ("em_2024", "em_v2"):
        rev = mixed & reversed_pairs(score["native"], score[g])
        boots = []
        for _ in range(BOOT):
            w = np.bincount(rng.integers(0, len(runs), len(runs)), minlength=len(runs)).astype(float)
            boots.append((w @ rev @ w) / max(w @ mixed @ w, 1e-9))
        res[f"reversed_under_uniform_{g}"] = {"pairs": int(rev.sum()), "share_of_mixed": float(rev.sum() / mixed.sum()),
                                              "ci95": [float(np.percentile(boots, q)) for q in (2.5, 97.5)]}
    res["mean_gain_v2_over_v1_points"] = float((score["em_v2"] - score["em_2024"]).mean() / 13.24)
    res["published_table"] = table_check(keys, runs, score, early, late, rng)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
