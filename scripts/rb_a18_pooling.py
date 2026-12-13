"""Amendment A18 (post hoc): partial pooling of label corrections (E6).

Each model's rectifier (label minus reader verdict, design-weighted) is shrunk toward the pooled rectifier, with
lambda_m = tau_m^2 / (tau_m^2 + v_m). v_m comes from the pooled disagreement shares and the model's Kish effective
size. tau_m^2: (i) transported, from VerifyBench's sigma_t and sigma_b by the delta method around the audit's pooled
reader rates; (ii) audit, one DerSimonian-Laird estimate. Empirical-Bayes intervals, not valid certificates.

Run: PYTHONPATH="scripts;src" python scripts/rb_a18_pooling.py     Out: results/rebuild/a18_pooling.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rb_a11_proxy_reader as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a18_pooling.json"
P1 = ROOT / "results" / "rebuild" / "p1_heterogeneity.json"
Z = 1.959964


def dersimonian_laird(r: np.ndarray, v: np.ndarray) -> float:
    w = 1 / v
    mean = (w * r).sum() / w.sum()
    q = (w * (r - mean) ** 2).sum()
    return float(max(0.0, (q - (len(r) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())))


@np.errstate(invalid="ignore")
def shrink(r_m, r, v, tau2):
    """Posterior mean, variance and weight; a model without labels (v = inf) gets the pooled value and tau2."""
    lam = np.where(np.isinf(v), 0.0, tau2 / (tau2 + v))
    return r + lam * np.where(np.isinf(v), 0.0, r_m - r), np.where(np.isinf(v), tau2, lam * v), lam


def calls(est: np.ndarray, var: np.ndarray) -> dict:
    out = {}
    for j in range(len(est)):
        for k in range(j + 1, len(est)):
            d = est[j] - est[k]
            if abs(d) > Z * np.sqrt(var[j] + var[k]):
                out[(j, k)] = j if d > 0 else k
    return out


def analyse(reader: str, indet: str, sig: tuple, data) -> dict:
    models, fr, cell, keys, labelled = data
    rows, w = R.design(labelled, cell, keys, indet)
    pos = np.array([r["pos"] for r in rows])
    y, f, mi = np.array([r["y"] for r in rows], float), fr[reader][pos].astype(float), fr["model"][pos]
    K = len(models)
    fbar = np.bincount(fr["model"], fr[reader], K) / np.bincount(fr["model"], minlength=K)
    sw, sw2 = np.bincount(mi, w, K), np.bincount(mi, w ** 2, K)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_eff = np.where(sw > 0, sw ** 2 / sw2, 0.0)
        r_m = np.where(sw > 0, np.bincount(mi, w * (y - f), K) / sw, 0.0)
    r = (w * (y - f)).sum() / w.sum()
    p_plus, p_minus = (w * ((y == 1) & (f == 0))).sum() / w.sum(), (w * ((y == 0) & (f == 1))).sum() / w.sum()
    v = np.where(n_eff > 0, (p_plus + p_minus - (p_plus - p_minus) ** 2) / np.where(n_eff > 0, n_eff, 1), np.inf)
    t = (w * f)[y == 1].sum() / w[y == 1].sum()
    b = (w * f)[y == 0].sum() / w[y == 0].sum()
    a = fbar + r  # E5
    tau2 = {"transported": a ** 2 * (sig[0] * t * (1 - t)) ** 2 + (1 - a) ** 2 * (sig[1] * b * (1 - b)) ** 2,
            "audit": np.full(K, dersimonian_laird(r_m[sw > 0], v[sw > 0]))}
    res = {"labels": len(rows), "models_without_labels": int((sw == 0).sum()), "pooled_rectifier": float(r), "p_plus": float(p_plus), "p_minus": float(p_minus),
           "reader_t": float(t), "reader_b": float(b), "pairs": K * (K - 1) // 2}
    for name, t2 in tau2.items():
        rt, var, lam = shrink(r_m, r, v, t2)
        est = fbar + rt
        c = calls(est, var)
        res[name] = {"tau_median": float(np.sqrt(np.median(t2))), "lambda_median": float(np.median(lam)),
                     "lambda_range": [float(lam.min()), float(lam.max())], "called": len(c),
                     "called_share": len(c) / res["pairs"],
                     "against_reader_order": int(sum(fbar[win] < fbar[k if win == j else j] for (j, k), win in c.items())),
                     "models": {m: [float(est[n]), float(est[n] - Z * np.sqrt(var[n])), float(est[n] + Z * np.sqrt(var[n]))]
                                for n, m in enumerate(models)}}
    return res


def main() -> None:
    p1 = json.loads(P1.read_text(encoding="utf-8"))
    data = R.load()
    res = {"config": {"z": Z}}
    for reader in ("xverify", "mathverify"):
        sig = (p1[f"gamma_cal_{reader}"]["sigma_t"], p1[f"gamma_cal_{reader}"]["sigma_b"])
        for indet in ("as_incorrect", "drop"):
            r = res[f"{reader}_{indet}"] = analyse(reader, indet, sig, data)
            print(reader, indet, {k: {kk: vv for kk, vv in r[k].items() if kk != "models"} for k in ("transported", "audit")}, flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
