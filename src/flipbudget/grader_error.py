"""Orderings under a grader whose error rates differ between models.

Notation, for one grader: t_m = P(accept | human says correct, model m), b_m = P(accept | human says
incorrect, model m), A_m = human accuracy, q_m = A_m t_m + (1 - A_m) b_m = expected score.

Proposition (odds bound). Let the grader be no worse than chance on j (t_j >= b_j) and let its error odds
differ by at most Gamma: odds(t_j) <= Gamma odds(t_k) and odds(b_j) <= Gamma odds(b_k).
If A_j <= A_k then odds(q_j) <= Gamma odds(q_k).
Proof. f(p) = Gamma p / (1 + (Gamma - 1) p) is increasing and, for Gamma >= 1, concave. So
q_j <= A_k t_j + (1 - A_k) b_j <= A_k f(t_k) + (1 - A_k) f(b_k) <= f(q_k).  QED
The bound is attained at A_j = A_k = 1. This is the odds-scale form of a known result: VanderWeele and Li
(arXiv 1811.00638, Corollary 1) bound an observed risk ratio by max(t_j / t_k, b_j / b_k) when there is no true
effect. The odds scale treats accepting and rejecting alike. Consequences:
  certificate   a score odds ratio above Gamma implies A_j > A_k;
  label-free    if graders g and h order j, k oppositely, one of them is wrong about the pair, so the larger
                of their two Gammas is at least min(OR_g, OR_h).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit

_X, _W = np.polynomial.hermite_e.hermegauss(40)
_W = _W / _W.sum()
SIGMA_GRID = np.round(np.arange(0, 4.01, 0.05), 2)


def odds_map(p, gamma):
    """The largest probability whose odds are at most gamma times the odds of p."""
    return gamma * p / (1 + (gamma - 1) * p)


def score_odds_ratio(qj, qk):
    """Odds ratio of two scores; inf when qj = 1 or qk = 0, nan when both scores are 0 or both are 1."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.asarray(qj) * (1 - np.asarray(qk))) / (np.asarray(qk) * (1 - np.asarray(qj)))


def label_free_gamma(qg_j, qg_k, qh_j, qh_k):
    """Lower bound on the larger of two graders' Gammas from their scores alone; 1 when they agree on order."""
    g, h = np.asarray(qg_j) - qg_k, np.asarray(qh_j) - qh_k
    or_g, or_h = score_odds_ratio(qg_j, qg_k), score_odds_ratio(qh_j, qh_k)
    up = lambda r: np.where(r < 1, 1 / np.where(r == 0, np.nan, r), r)  # noqa: E731
    up_g, up_h = np.where(or_g == 0, np.inf, up(or_g)), np.where(or_h == 0, np.inf, up(or_h))
    return np.where(g * h < 0, np.minimum(up_g, up_h), 1.0)


# ---------------------------------------------------------------- how much do error rates vary by model?
def _negloglik(theta, x, n):
    """Minus the marginal log likelihood and its gradient. x, n: (models, types) events and trials;
    theta = (mu_1..mu_T, log sigma)."""
    sigma = np.exp(theta[-1])
    p = np.clip(expit(theta[None, :-1] + sigma * _X[:, None]), 1e-12, 1 - 1e-12)  # nodes x types
    ll = x @ np.log(p).T + (n - x) @ np.log1p(-p).T  # models x nodes
    top = ll.max(1, keepdims=True)
    joint = np.exp(ll - top) * _W
    total = joint.sum(1, keepdims=True)
    post = joint / total
    d_mu = x.sum(0) - (post @ p * n).sum(0)
    d_log_sigma = sigma * ((post @ _X) @ x.sum(1) - ((post * _X) @ p * n).sum())
    return -float((top + np.log(total)).sum()), -np.r_[d_mu, d_log_sigma]


def fit(x, n) -> dict:
    """Maximum likelihood for logit p_mt = mu_t + sigma z_m, z_m ~ N(0, 1)."""
    x, n = np.asarray(x, float), np.asarray(n, float)
    start = logit((x.sum(0) + 0.5) / (n.sum(0) + 1))
    best = min((minimize(_negloglik, np.r_[start, np.log(s)], args=(x, n), jac=True, method="L-BFGS-B",
                         bounds=[(-9, 9)] * x.shape[1] + [(np.log(1e-3), np.log(5))]) for s in (0.2, 0.8)), key=lambda r: r.fun)
    return {"mu": best.x[:-1], "sigma": float(np.exp(best.x[-1])), "loglik": -float(best.fun)}


def q_stat(x, n):
    """Homogeneity statistic over models, with one pooled rate per type. x: (..., models, types)."""
    p = x.sum(-2) / n.sum(0)
    e, v = p @ n.T, (p * (1 - p)) @ n.T
    return np.where(v > 0, (x.sum(-1) - e) ** 2 / np.where(v > 0, v, 1), 0).sum(-1)


def _mu_for(rate, sigma):
    return brentq(lambda mu: float(_W @ expit(mu + sigma * _X)) - rate, -25, 25)


def _null(n, rates, sigma, reps, rng):
    mu = np.array([_mu_for(min(max(r, 1e-6), 1 - 1e-6), sigma) for r in rates])
    return q_stat(rng.binomial(n, expit(mu + sigma * rng.standard_normal((reps, n.shape[0], 1)))), n)


def homogeneity(x, n, reps, rng) -> dict:
    """Monte Carlo p-value for 'same error rate for every model, given answer type', and a 95% interval for
    sigma: the values whose simulated statistic does not put the observed one in either 2.5% tail."""
    x, n = np.asarray(x), np.asarray(n)
    rates, obs = x.sum(0) / n.sum(0), float(q_stat(x, n))
    tail = lambda s: np.mean(_null(n, rates, s, reps, rng) >= obs)  # noqa: E731
    upper = np.array([tail(s) for s in SIGMA_GRID])  # P(Q >= observed), rises with sigma
    keep = SIGMA_GRID[(upper > 0.025) & (upper < 0.975)]
    return {"statistic": obs, "models": int((n.sum(1) > 0).sum()), "p_value": float((1 + np.sum(_null(n, rates, 0.0, reps, rng) >= obs)) / (reps + 1)),
            "sigma_ci95": [float(keep.min()), float(keep.max())] if len(keep) else None}


# ---------------------------------------------------------------- calibrated ordering confidence
def bootstrap_fits(x, n, reps, rng) -> list[dict]:
    """Refits on models resampled with replacement: uncertainty from few models and few labels together."""
    x, n = np.asarray(x), np.asarray(n)
    out = []
    while len(out) < reps:
        i = rng.integers(0, len(x), len(x))
        if (n[i].sum(0) > 0).all():
            out.append(fit(x[i], n[i]))
    return out


def accuracy_draws(scores, n_items, fits_t, fits_b, type_weights, rng, corr=0.0):
    """(models, draws) human accuracies implied by the scores: each draw takes one calibration refit, gives
    every model its own error rates, redraws its score, and inverts q = A t + (1 - A) b. nan where t <= b.
    corr: correlation between a model's effects on the two error sides."""
    q, w = np.asarray(scores, float), np.asarray(type_weights, float)
    out = np.empty((len(q), len(fits_t)), dtype=np.float32)
    for d, (ft, fb) in enumerate(zip(fits_t, fits_b)):
        z = rng.standard_normal((len(q), 1))
        z_b = corr * z + np.sqrt(1 - corr ** 2) * rng.standard_normal((len(q), 1))
        t, b = (expit(f["mu"][None, :] + f["sigma"] * e) @ w for f, e in ((ft, z), (fb, z_b)))
        a = (rng.binomial(n_items, q) / n_items - b) / np.where(t > b, t - b, np.nan)
        out[:, d] = np.clip(a, 0, 1)
    return out


def ordering_confidence(draws_j, draws_k):
    """Share of draws with A_j > A_k; ties after clipping and undefined draws count against."""
    return np.mean(draws_j > draws_k, axis=-1)
