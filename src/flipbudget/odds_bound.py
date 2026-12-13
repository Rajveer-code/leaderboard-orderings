"""Certify pairwise orderings against grader error (the odds bound of the paper, Section 6).

An ordering of model j over model k survives a grader whose error odds differ between any two models by at most
gamma when the paired lower 97.5% limit of the log score odds ratio exceeds log gamma. Numpy only.
"""
from __future__ import annotations

import csv
from statistics import NormalDist

import numpy as np

# Gamma_cal calibrated on VerifyBench's human labels: results/rebuild/p1_heterogeneity.json, gamma_cal_*/at_estimate.
GAMMA_CAL = {"mathverify": 5.317935098198566, "xverify": 3.5602968540368716}
Z_PAIR = 1.959964


def score_odds_ratio(qj, qk):
    """Odds ratio of two scores; inf when qj = 1 or qk = 0, nan when both scores are 0 or both are 1."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.asarray(qj) * (1 - np.asarray(qk))) / (np.asarray(qk) * (1 - np.asarray(qj)))


def lor_lower(x: np.ndarray, crit: float = Z_PAIR) -> np.ndarray:
    """(models x models) paired lower limit of the log score odds ratio of row over column; -inf where undefined."""
    q = x.mean(1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = ((x - q[:, None]) / (q * (1 - q))[:, None]).astype(np.float32)
        s = z @ z.T
        var = np.maximum(np.diag(s)[:, None] + np.diag(s)[None, :] - 2 * s, 0) / x.shape[1] ** 2
        lor = np.log(score_odds_ratio(q[:, None], q[None, :]))
        return np.nan_to_num(lor - crit * np.sqrt(var), nan=-np.inf)


def gamma_rule(x: np.ndarray, gamma: float, crit: float = Z_PAIR) -> np.ndarray:
    """Row beats column when the paired lower limit (97.5% by default) of the score odds ratio exceeds gamma."""
    return lor_lower(x, crit) > np.log(gamma)


def simultaneous_crit(models: int) -> float:
    """Bonferroni limit over all pairs of a board (amendment A16)."""
    return NormalDist().inv_cdf(1 - 0.025 / (models * (models - 1) / 2))


def read_long(path: str) -> tuple[list[str], np.ndarray]:
    """(models, models x items 0/1) from a CSV with columns model, item, verdict. Verdicts other than 1 (0, or -1
    for not graded) count as rejected, as in the paper. Every model must have a verdict on every item."""
    cells: dict[str, dict[str, int]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cells.setdefault(row["model"], {})[row["item"]] = int(float(row["verdict"]) == 1)
    models = list(cells)
    items = list(dict.fromkeys(i for c in cells.values() for i in c))  # file order: sums run in the same order
    missing = [m for m in models if len(cells[m]) != len(items)]
    if missing:
        raise ValueError(f"{len(missing)} models lack verdicts on some items (first: {missing[0]}); pairs must be paired")
    return models, np.array([[cells[m][i] for i in items] for m in models], np.uint8)


def certify(models: list[str], x: np.ndarray, gamma: float, simultaneous: bool = False) -> list[dict]:
    """One row per pair, higher score first: scores, the lower limit, tipping-point Gamma and the verdict at gamma."""
    lo = lor_lower(x, simultaneous_crit(len(models)) if simultaneous else Z_PAIR)
    q = x.mean(1)
    rows = []
    for j in range(len(models)):
        for k in range(j + 1, len(models)):
            a, b = (j, k) if q[j] >= q[k] else (k, j)
            limit = float(lo[a, b])
            rows.append({"model_a": models[a], "model_b": models[b], "score_a": float(q[a]), "score_b": float(q[b]),
                         "log_odds_ratio_lower": limit, "tipping_gamma": float(np.exp(limit)) if limit > 0 else 1.0,
                         "certified": bool(limit > np.log(gamma))})
    return rows
