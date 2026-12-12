"""Amendment A8 (post hoc sensitivity analysis): P1, P4 for xVerify and P3 for xVerify, with xVerify calibrated on its
VerifyBench verdicts given the reference final answer (rb_a6_xverify_final_answer.py) instead of the reference field.

Runs the primary scripts unchanged, with only their VerifyBench loader and output paths pointed elsewhere, so seeds,
draws, thresholds and samples are the primary ones. P4 keeps its own cache (DATA/p4_cache_a8).

Run: python scripts/rb_a8_final_answer_calibration.py
Out: results/rebuild/a8_p1_heterogeneity.json, a8_p4_validation.json, a8_p3_certified.json
"""
import json
from pathlib import Path

import numpy as np
import rb_p1_heterogeneity as P1
import rb_p3_certify as P3
import rb_p4_validation as P4

from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "rebuild"
A6 = RES / "a6_xverify_final_answer.json"
P1_LOAD = P1.load  # kept: main() points P1.load at load() below


def load(split: str = "verify_bench"):
    """P1.load with xVerify's final-answer verdicts in place of its reference-field verdicts."""
    a6 = json.loads(A6.read_text(encoding="utf-8"))
    assert split == a6["split"]
    models, types, m, t, h, acc = P1_LOAD(split)
    xv = np.array(a6["final_answer_verdicts"]) == 1
    assert len(xv) == len(h)
    return models, types, m, t, h, {**acc, "xverify": xv}


def main() -> None:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    P1.load, P1.OUT = load, RES / "a8_p1_heterogeneity.json"
    P4.load, P4.OUT, P4.GRADERS, P4.CACHE = load, RES / "a8_p4_validation.json", ("xverify",), S.DATA / "p4_cache_a8"
    P3.load_verifybench, P3.P1, P3.OUT, P3.GRADERS = load, P1.OUT, RES / "a8_p3_certified.json", ("xverify",)
    for step in (P1, P4, P3):
        print(f"--- {step.__name__}", flush=True)
        step.main()


if __name__ == "__main__":
    main()
