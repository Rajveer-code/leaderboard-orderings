import numpy as np
import pytest
from scipy.special import expit, logit

from flipbudget import grader_error as E

RNG = np.random.default_rng(0)


def _random_pairs(n, gamma):
    """Pairs whose error odds ratios are at most gamma, better than chance, with A_j <= A_k."""
    u = lambda lo=0.0, hi=1.0: RNG.uniform(lo, hi, n)  # noqa: E731
    t_k, b_k = u(), u()
    shift = lambda: np.log(gamma) * u(-1, 1)  # noqa: E731
    t_j, b_j = expit(logit(t_k) + shift()), expit(logit(b_k) + shift())
    a = np.sort(RNG.uniform(size=(n, 2)), 1)
    ok = (t_j >= b_j) & (t_k >= b_k)
    return [v[ok] for v in (t_j, b_j, t_k, b_k, a[:, 0], a[:, 1])]


@pytest.mark.parametrize("gamma", [1.0, 1.5, 4.0, 30.0])
def test_odds_bound_holds_and_is_attained(gamma):
    t_j, b_j, t_k, b_k, a_j, a_k = _random_pairs(400_000, gamma)
    ratio = E.score_odds_ratio(a_j * t_j + (1 - a_j) * b_j, a_k * t_k + (1 - a_k) * b_k)
    assert np.nanmax(ratio) <= gamma * (1 + 1e-9)
    t = 0.3  # attained at A_j = A_k = 1
    assert E.score_odds_ratio(E.odds_map(t, gamma), t) == pytest.approx(gamma)


def test_bound_needs_better_than_chance():
    # t_j < b_j: the less accurate model can score higher with equal error rates
    q = lambda a: a * 0.2 + (1 - a) * 0.8  # noqa: E731
    assert E.score_odds_ratio(q(0.1), q(0.9)) > 1


def test_label_free_gamma():
    assert E.label_free_gamma(0.6, 0.5, 0.7, 0.4) == 1.0
    assert E.label_free_gamma(0.6, 0.5, 0.4, 0.7) == pytest.approx(min(1.5, 3.5))
    assert E.label_free_gamma(0.5, 0.0, 0.4, 0.5) == pytest.approx(1.5)


def _simulate(sigma, mu, n, rng):
    return rng.binomial(n, expit(np.array(mu) + sigma * rng.standard_normal((len(n), 1))))


def test_fit_recovers_sigma_and_levels():
    rng = np.random.default_rng(1)
    n = np.full((300, 2), 200)
    f = E.fit(_simulate(0.8, [1.0, -1.0], n, rng), n)
    assert f["sigma"] == pytest.approx(0.8, abs=0.12) and f["mu"] == pytest.approx([1.0, -1.0], abs=0.15)


def test_homogeneity_size_and_interval_coverage():
    rng = np.random.default_rng(2)
    n = np.full((22, 2), 22)
    null = [E.homogeneity(_simulate(0.0, [-1, 0], n, rng), n, 400, rng)["p_value"] for _ in range(120)]
    assert np.mean(np.array(null) < 0.05) <= 0.11
    cover = [(lambda c: c is not None and c[0] <= 0.6 <= c[1])(E.homogeneity(_simulate(0.6, [-1, 0], n, rng), n, 400, rng)["sigma_ci95"])
             for _ in range(60)]
    assert np.mean(cover) >= 0.88


def test_ordering_confidence_is_calibrated_enough():
    """Orderings called at 97.5% are rarely wrong when the calibration models and the board share one population."""
    rng = np.random.default_rng(3)
    wrong = called = 0
    for _ in range(12):
        n = np.full((22, 1), 45)
        fits = [E.bootstrap_fits(_simulate(s, [m], n, rng), n, 150, rng) for s, m in ((0.6, 1.0), (0.6, -2.5))]
        a = rng.uniform(0.1, 0.9, 30)
        t, b = expit(1.0 + 0.6 * rng.standard_normal(30)), expit(-2.5 + 0.6 * rng.standard_normal(30))
        draws = E.accuracy_draws(rng.binomial(1000, a * t + (1 - a) * b) / 1000, 1000, *fits, [1.0], rng)
        conf = E.ordering_confidence(draws[:, None, :], draws[None, :, :])
        called += (conf >= 0.975).sum()
        wrong += ((conf >= 0.975) & (a[:, None] < a[None, :])).sum()
    assert called > 1000 and wrong / called <= 0.025
