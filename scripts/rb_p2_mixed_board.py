"""Plan amendment A4, descriptive: one MATH column, two graders.

Before the February 2025 re-grade the Open LLM Leaderboard ranked models scored by MATH task version 1.0 against
models scored by version 2.0. Share of model pairs affected, and how often the published order of such a pair
reverses when both models get the same grader. Models are the random sample of scripts/rb_p2_grade.py.

Run: python scripts/rb_p2_mixed_board.py      Out: results/rebuild/p2_mixed_board.json
"""
import json
from pathlib import Path

import numpy as np
from rb_p2_reversals import load_source

from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "p2_mixed_board.json"
SEED, BOOT = 20261211, 2000
LAST_V1, FIRST_V2, REGRADE = "2024-10-30", "2024-11-06", "2025-02-13"  # run dates; see the plan


def reversed_pairs(published: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Pairs ordered oppositely by the two score vectors; pairs tied under either do not count."""
    return np.sign(published[:, None] - published[None, :]) * np.sign(uniform[:, None] - uniform[None, :]) < 0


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
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
