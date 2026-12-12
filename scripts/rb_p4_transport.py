"""P4 transport (ANALYSIS_PLAN_REBUILD.md, section 5): do Math-Verify's error rates on MATH-Hard fall in the range the
VerifyBench calibration predicts for 95% of models?

Labels: P14's 400 MATH-Hard human labels (results/flipbudget/audit_k3_map.json), human reference under the harness
routine, indeterminate answers as incorrect as in P14 (dropped, as a sensitivity analysis). Math-Verify verdicts:
P14's census, the same verifiers.mv call on the same response and solution as graders.mathverify.
Weights: the audit's design, stratified simple random sampling on (boxed stratum, subject, length quartile) over
27 models (THEORY_CERTIFICATION.md section 1): population / labels in the cell (results/analysis/mathhard_frame.json).
Range: P1's logit-normal model fitted on VerifyBench, answer types weighted as in P3 for MATH-Hard, at z = -1.96
and +1.96. Section 6: outside the range, level calibration is not carried to MATH-Hard.

Run: python scripts/rb_p4_transport.py      Out: results/rebuild/p4_transport.json
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from rb_p1_heterogeneity import load as load_verifybench
from rb_p1_heterogeneity import table
from rb_p3_certify import EXPRESSION, NUMERIC, numeric_share
from scipy.special import expit

from flipbudget import grader_error as E
from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "p4_transport.json"
AUDIT, KEY, FRAME = (ROOT / "results" / p for p in ("flipbudget/audit_k3_map.json", "analysis/mathhard_labelling_key.json",
                                                    "analysis/mathhard_frame.json"))
SEED, BOOT, Z95 = 20261211, 2000, 1.959964


def weighted_rates(w, h, v) -> dict:
    """Design-weighted (Hajek) P(accept | human right) and P(accept | human wrong)."""
    w, h, v = (np.asarray(x, float) for x in (w, h, v))
    return {"t": float((w * h * v).sum() / (w * h).sum()), "b": float((w * (1 - h) * v).sum() / (w * (1 - h)).sum())}


def audit_rows(indeterminate: str, verdict: dict | None = None):
    """(cell, design weight, human label, grader verdict) per labelled response. Grader: Math-Verify from P14's
    census, or verdict[uid] when given (amendment A10)."""
    key = {k["uid"]: k for k in json.loads(KEY.read_text(encoding="utf-8"))}
    frame = json.loads(FRAME.read_text(encoding="utf-8"))["targets_by_stratum"]
    items = json.loads(AUDIT.read_text(encoding="utf-8"))["items"]
    cells = [(key[i["uid"]]["stratum"], f'{key[i["uid"]]["subject"]}|q{key[i["uid"]]["quartile"]}') for i in items]
    n = Counter(cells)
    rows = [(c, frame[c[0]]["population_by_cell"][c[1]] / n[c], 0 if i["indeterminate"] else i["ystar"]["sympy"], int(i["k3_sympy"][2]) if verdict is None else verdict[i["uid"]])
            for c, i in zip(cells, items) if not (indeterminate == "drop" and i["indeterminate"])]
    return rows


def bootstrap(rows, rng) -> dict:
    """95% interval: labels resampled with replacement within each design cell."""
    by = {}
    for r in rows:
        by.setdefault(r[0], []).append(r[1:])
    groups = [np.array(g, float) for g in by.values()]
    out = {"t": [], "b": []}
    for _ in range(BOOT):
        x = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        if x[:, 1].any() and not x[:, 1].all():
            for k, v in weighted_rates(*x.T).items():
                out[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def predicted_range(grader: str = "mathverify") -> dict:
    """Acceptance rates the VerifyBench fit predicts for models at z = -1.96, 0, +1.96, MATH-Hard answer-type mix."""
    models, types, m, t, h, acc = load_verifybench()
    gold = json.loads((S.DATA / "verdicts" / "items_oll_v2_mathhard.json").read_text(encoding="utf-8"))["gold"]
    numeric = numeric_share("oll_v2_mathhard", gold)
    w = np.array([{NUMERIC: numeric, EXPRESSION: 1 - numeric}.get(x, 0.0) for x in types])
    out = {"numeric_weight": numeric}
    for side, keep in (("t", h), ("b", ~h)):
        f = E.fit(*table(acc[grader], keep, m, t, (len(models), len(types))))
        rate = [float(expit(f["mu"] + f["sigma"] * z) @ w) for z in (-Z95, 0.0, Z95)]
        out[side] = {"sigma": f["sigma"], "range95": [rate[0], rate[2]], "median_model": rate[1]}
    return out


def estimate(rows, pred: dict) -> dict:
    """Design-weighted t and b with bootstrap interval, and whether each falls in the predicted range."""
    _, w, h, v = zip(*rows)
    est = weighted_rates(w, h, v)
    ci = bootstrap(rows, np.random.default_rng(SEED))
    inside = {k: pred[k]["range95"][0] <= est[k] <= pred[k]["range95"][1] for k in est}
    print(f"n={len(rows)} t={est['t']:.4f} {np.round(ci['t'], 4)} b={est['b']:.4f} {np.round(ci['b'], 4)} inside {inside}", flush=True)
    return {"labels": len(rows), "human_right": int(sum(h)), "estimate": est, "ci95": ci,
            "unweighted": weighted_rates(np.ones(len(rows)), h, v), "inside_range": inside, "transport_holds": all(inside.values())}


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    pred = predicted_range()
    res = {"config": {"seed": SEED, "bootstrap": BOOT, "human_reference": "sympy (P14 primary)"}, "predicted": pred}
    for indet in ("as_incorrect", "drop"):
        res[indet] = estimate(audit_rows(indet), pred)
    print("predicted", {k: (v if not isinstance(v, dict) else {kk: np.round(vv, 4) for kk, vv in v.items()}) for k, v in pred.items()})
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
