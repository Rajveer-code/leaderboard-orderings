import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_a11_proxy_reader as A  # noqa: E402


def test_estimates_by_hand():
    # model 0: labels w 1 and 3, human 1 and 0, reader 1 and 1; model 1: w 2, human 1, reader 0
    w, y, f, mi, fbar = np.array([1., 3, 2]), np.array([1., 0, 1]), np.array([1., 1, 0]), np.array([0, 0, 1]), np.array([.5, .2])
    e = A.estimates(np.ones((1, 3)), w, y, f, mi, fbar)
    assert np.allclose(e["E1"][0], [0.25, 1.0])
    assert np.allclose(e["E4"][0], [0.5 - 0.75, 0.2 + 1.0])
    assert np.allclose(e["E5"][0], fbar - 1 / 6)


def test_called_needs_975_and_counts_nan_against():
    draws = np.array([[1.0, 0.0, np.nan]] * 39 + [[0.0, 1.0, np.nan]])  # model 0 ahead in 39 of 40 = 0.975
    assert A.called(draws) == {(0, 1): 0}


def test_poisson_pi_hits_the_budget_and_caps_at_one():
    pi = A.poisson_pi(np.array([1., 1, 1, 10]), {True: 1.0, False: 0.0}, np.array([True] * 4), 2)
    assert np.allclose(pi, [1 / 3, 1 / 3, 1 / 3, 1]) and np.isclose(pi.sum(), 2)


def test_boot_counts_keep_each_cell_size():
    c = A.boot_counts(["a", "a", "b", "a", "b"], np.random.default_rng(0), boot=50)
    assert np.all(c[:, [0, 1, 3]].sum(1) == 3) and np.all(c[:, [2, 4]].sum(1) == 2)


def test_degenerate_flags_zero_width_models():
    y = np.array([1, 1, 0, 1, 0, 0], float)
    f = np.array([1, 1, 0, 0, 0, 0], float)
    mi = np.array([0, 0, 0, 1, 1, 2])
    d = A.degenerate(y, f, mi, 4)
    assert d["E4"].tolist() == [True, False, True, True]  # model 1 has one disagreement; model 3 has no labels
    assert d["E1"].tolist() == [False, False, True, True]  # model 2 all labels 0
    assert A.conservative({(0, 1): 0, (1, 2): 1}, np.array([False, False, True, True])) == 1


def test_a14_zero_disagreement_gets_a_clopper_pearson_width():
    # 5 equally weighted labels, all agreeing with the reader: rectifier bounds are the one-sided CP limits at a/2
    w, y, f, mi, fbar, a = np.ones(5), np.ones(5), np.ones(5), np.zeros(5, int), np.array([0.6]), 0.0125
    lo, hi = A.exact_bounds(w, y, f, mi, fbar, a)
    u = 1 - (a / 2) ** (1 / 5)  # CP upper bound with 0 of 5
    assert np.isclose(hi["E4"][0], min(0.6 + u, 1.0)) and np.isclose(lo["E4"][0], max(0.6 - u, 0.0))
    assert np.isclose(lo["E1"][0], a ** (1 / 5)) and hi["E1"][0] == 1.0  # all labels 1: CP lower bound a^(1/n)


def test_a14_bounds_narrow_with_labels_and_cover_no_label_models():
    a = 0.0125
    lo5, hi5 = A.exact_bounds(np.ones(5), np.ones(5), np.ones(5), np.zeros(5, int), np.array([0.5, 0.5]), a)
    lo40, hi40 = A.exact_bounds(np.ones(40), np.ones(40), np.ones(40), np.zeros(40, int), np.array([0.5, 0.5]), a)
    assert hi40["E4"][0] - lo40["E4"][0] < hi5["E4"][0] - lo5["E4"][0]
    assert (lo5["E1"][1], hi5["E1"][1], lo5["E4"][1], hi5["E4"][1]) == (0.0, 1.0, 0.0, 1.0)  # model 1 has no labels


def test_a14_interval_calls_need_separation():
    assert A.interval_calls(np.array([0.5, 0.1, 0.45]), np.array([0.9, 0.4, 0.8])) == {(0, 1): 0, (1, 2): 2}  # 0.45 > 0.4 separates too; 0 vs 2 overlap
