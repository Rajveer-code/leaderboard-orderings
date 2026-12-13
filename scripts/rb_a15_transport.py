"""Amendments A15 and A16 (post hoc): does the spread of grader error carry to the leaderboard, and how many
certificates may be wrong.

A15(a) label-free test: pairs that Math-Verify and xVerify order oppositely, both beyond their paired 97.5% limits,
       with the smaller limit above the larger Gamma_cal, prove that one grader exceeds its own Gamma_cal.
A15(b) target-board validation: odds-bound certificates for the 27 audit models against the labels-only estimate E1.
A16    simultaneous certificates: Gamma_sim from the range of the board's model effects, Bonferroni score limits.

Run: PYTHONPATH="scripts;src" python scripts/rb_a15_transport.py     Out: results/rebuild/a15_transport.json
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm

import rb_a11_proxy_reader as R
import rb_p2_reversals as P2
import rb_p3_certify as P3

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a15_transport.json"
P1 = ROOT / "results" / "rebuild" / "p1_heterogeneity.json"
A11 = ROOT / "results" / "rebuild" / "a11_proxy_reader.json"
SEED, SIM_DRAWS, LIMIT = 20261213, 20_000, 0.05  # A16 seed and draws; A15(a) decision limit
BOARDS = ("oll_v2_mathhard", "oll_v1_gsm8k", "helm_lite_gsm", "helm_lite_math")


def proven_violations(lo_g: np.ndarray, lo_h: np.ndarray, gamma_max: float) -> dict:
    """A15(a). lo_*: (models x models) lower limits of the log score odds ratio, row over column."""
    opposite = ((lo_g > 0) & (lo_h.T > 0)) | ((lo_g.T > 0) & (lo_h > 0))
    smaller = np.where((lo_g > 0) & (lo_h.T > 0), np.minimum(lo_g, lo_h.T), np.minimum(lo_g.T, lo_h))
    iu = np.triu_indices(len(lo_g), 1)
    detectable, proven = opposite[iu], (opposite & (smaller > np.log(gamma_max)))[iu]
    return {"pairs": int(len(iu[0])), "detectable": int(detectable.sum()), "proven": int(proven.sum()),
            "detectable_share": float(detectable.mean()), "proven_share": float(proven.mean()),
            "contradicted": bool(proven.mean() > LIMIT)}


def gamma_sim(n_models: int, sigma_t: float, sigma_b: float, rng) -> float:
    """A16: 97.5th percentile of exp(max(sigma_t R_t, sigma_b R_b)), R the range of n_models standard normals."""
    ranges = []
    for _ in range(2):
        r = np.empty(SIM_DRAWS)
        for s in range(0, SIM_DRAWS, 1000):
            z = rng.standard_normal((min(1000, SIM_DRAWS - s), n_models), dtype=np.float32)
            r[s:s + len(z)] = z.max(1) - z.min(1)
        ranges.append(r)
    return float(np.exp(np.percentile(np.maximum(sigma_t * ranges[0], sigma_b * ranges[1]), 97.5)))


def audit_matrices() -> tuple[list, dict]:
    """Reader verdicts of the 27 audit models on the items all of them answered (A11 frame)."""
    models, fr, _, keys, _ = R.load()
    by = defaultdict(set)
    for m, i in keys:
        by[m].add(i)
    common = sorted(set.intersection(*by.values()))
    col = {i: n for n, i in enumerate(common)}
    out = {g: np.zeros((len(models), len(common)), np.uint8) for g in ("xverify", "mathverify")}
    for n, (m, i) in enumerate(keys):
        if i in col:
            for g in out:
                out[g][models.index(m), col[i]] = fr[g][n]
    return models, out


def validate(models, x: np.ndarray, gamma: float, e1: dict) -> dict:
    """A15(b): certified pairs against E1 (point estimate and A14's valid bounds)."""
    g, q = P3.gamma_rule(x, gamma), x.mean(1)
    point = np.array([e1[m]["E1"][0] for m in models])
    lo = np.array([e1[m]["A14_per_pair"]["E1"][0] for m in models])
    hi = np.array([e1[m]["A14_per_pair"]["E1"][1] for m in models])
    cert, agree, contra, unc, unc_agree = 0, 0, 0, 0, 0
    for j in range(len(models)):
        for k in range(j + 1, len(models)):
            if g[j, k] or g[k, j]:
                a, b = (j, k) if g[j, k] else (k, j)
                cert += 1
                agree += point[a] > point[b]
                contra += lo[b] > hi[a]
            elif q[j] != q[k]:
                a, b = (j, k) if q[j] > q[k] else (k, j)
                unc += 1
                unc_agree += point[a] > point[b]
    return {"items": int(x.shape[1]), "gamma_cal": gamma, "certified": cert, "contradicted": contra,
            "certified_agree_E1": agree, "uncertified_untied": unc, "uncertified_agree_E1": unc_agree,
            "certified_agree_share": agree / cert if cert else None,
            "uncertified_agree_share": unc_agree / unc if unc else None, "contradicts_certificate": contra > 0}


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    p1 = json.loads(P1.read_text(encoding="utf-8"))
    gam = {g: p1[f"gamma_cal_{g}"]["at_estimate"] for g in P3.GRADERS}
    sig = {g: (p1[f"gamma_cal_{g}"]["sigma_t"], p1[f"gamma_cal_{g}"]["sigma_b"]) for g in P3.GRADERS}
    res = {"config": {"seed": SEED, "sim_draws": SIM_DRAWS, "limit": LIMIT, "gamma_cal": gam}, "a15a": {}, "a16": {}}
    for name in BOARDS:  # A15(a)
        _, acc, counts = P2.load_source(name, xverify=True)
        lo = {g: P3.lor_lower(acc[g]) for g in P3.GRADERS}
        r = res["a15a"][name] = {"models": counts["models"], **proven_violations(lo["mathverify"], lo["xverify"], max(gam.values()))}
        print("A15a", name, r, flush=True)
    models, mats = audit_matrices()  # A15(b)
    e1 = json.loads(A11.read_text(encoding="utf-8"))["xverify_as_incorrect"]["models"]
    res["a15b"] = {g: validate(models, mats[g], gam[g], e1) for g in P3.GRADERS}
    print("A15b", res["a15b"], flush=True)
    rng = np.random.default_rng(SEED)  # A16
    for grader in P3.GRADERS:
        for name in P3.SOURCES:
            models_b, acc, _ = P2.load_source(name, xverify=grader == "xverify")
            if grader not in acc or len(models_b) < 2:
                continue
            x, n = acc[grader], len(models_b)
            pairs = n * (n - 1) // 2
            gs = gamma_sim(n, *sig[grader], rng)
            crit = norm.ppf(1 - 0.025 / pairs)
            g = P3.gamma_rule(x, gs, crit)
            keys, _, alt = P3.top_board(name, grader)
            top = P3.gamma_rule(alt, gs, norm.ppf(1 - 0.025 / (len(keys) * (len(keys) - 1) // 2)))
            r = res["a16"][f"{name}/{grader}"] = {
                "models": n, "pairs": pairs, "gamma_cal": gam[grader], "gamma_sim": gs, "crit": float(crit),
                "per_pair_share": float((P3.gamma_rule(x, gam[grader]) | P3.gamma_rule(x, gam[grader]).T)[np.triu_indices(n, 1)].mean()),
                "simultaneous_share": float((g | g.T)[np.triu_indices(n, 1)].mean()),
                "adjacent_top10_simultaneous": int(sum(top[i, i + 1] or top[i + 1, i] for i in range(len(keys) - 1)))}
            print("A16", name, grader, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item()), encoding="utf-8")


if __name__ == "__main__":
    main()
