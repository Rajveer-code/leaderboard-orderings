"""Amendment A6, secondary check: xVerify on VerifyBench given the reference final answer instead of the reference field.

P1 and P4 calibrated xVerify with VerifyBench's own reference field, which for some items is a whole worked
solution. The leaderboard run (T8) gives xVerify the final answer (graders.final_answer). This re-runs xVerify on
the VerifyBench split P1 used with final-answer references and reports the error rates of both versions, overall,
by answer type, and on the items whose reference changes. The calibration itself is not changed.

Run: python scripts/rb_a6_xverify_final_answer.py      Out: results/rebuild/a6_xverify_final_answer.json (summary and per-item verdicts)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import functools  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import transformers  # noqa: E402,F401  before flipbudget.verifiers installs its stub 'datasets' module
from rb_t4_verifybench_errors import OUT_VERDICTS, SEED, XV_TOKEN_BUDGET, confusion, summarise  # noqa: E402

from flipbudget import graders as G  # noqa: E402
from flipbudget import sources as S  # noqa: E402

# ---- CONFIG ----
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a6_xverify_final_answer.json"
SPLIT = "verify_bench"  # the split P1 and P4 use
G.wait_until_safe = functools.partial(G.wait_until_safe, min_commit_gb=3.0)  # as in rb_t8_xverify (amendment A6)


def main() -> None:
    import psutil
    import truststore
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    truststore.inject_into_ssl()
    recs = S.verifybench(SPLIT)
    with gzip.open(OUT_VERDICTS, "rt", encoding="utf-8") as f:
        t4 = json.load(f)[SPLIT]
    assert t4["item_id"] == [r["item_id"] for r in recs]
    final = [{**r, "gold": G.final_answer(r["gold"])} for r in recs]
    changed = np.array([a["gold"] != b["gold"] for a, b in zip(recs, final)])
    xv = G.xverify(final, cache_dir=S.DATA, token_budget=XV_TOKEN_BUDGET,
                   checkpoint=S.DATA / "t4_cache" / f"xverify_final_answer_{SPLIT}.jsonl")
    verdicts = {"reference_field": t4["xverify"], "final_answer": [x["verdict"] for x in xv]}
    h = np.array([r["native"] == 1 for r in recs])
    res = {"split": SPLIT, "n": len(recs), "reference_changed": int(changed.sum()),
           "graders": summarise(verdicts, recs, np.random.default_rng(SEED)),
           "changed_items": {k: confusion(np.array(v)[changed], h[changed]) for k, v in verdicts.items()},
           "verdict_differs": int((np.array(verdicts["reference_field"]) != np.array(verdicts["final_answer"])).sum()),
           "final_answer_verdicts": verdicts["final_answer"]}  # item order of S.verifybench(SPLIT); read by amendment A8
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, s in res["graders"].items():
        print(f"{k:16s} agreement {s['agreement']:.4f}  false accept {s['false_accept']:.4f}  false reject {s['false_reject']:.4f}  {s['confusion']}")
    print("reference changed on", res["reference_changed"], "items; verdict differs on", res["verdict_differs"])


if __name__ == "__main__":
    main()
