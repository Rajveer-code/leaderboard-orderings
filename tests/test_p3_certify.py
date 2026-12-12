import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_p3_certify as P  # noqa: E402

FIT_T = [{"mu": np.array([1.5]), "sigma": 0.4}] * 400
FIT_B = [{"mu": np.array([-4.0]), "sigma": 0.4}] * 400


def test_confidence_calls_clear_pairs_only_and_is_antisymmetric():
    c = P.confidence(np.array([0.2, 0.21, 0.7]), 1000, FIT_T, FIT_B, np.ones(1), np.random.default_rng(0))
    assert c[2, 0] >= 0.975 and c[0, 2] <= 0.025
    assert 0.1 < c[1, 0] < 0.9
    assert (c + c.T)[~np.eye(3, dtype=bool)].max() <= 1


def test_gamma_rule_matches_a_bootstrap_of_the_paired_odds_ratio():
    rng = np.random.default_rng(1)
    base = rng.random(800)
    x = np.array([base < 0.60, base < 0.35], np.uint8)
    i = rng.integers(0, 800, (4000, 800))
    q = x[:, i].mean(2)
    low = np.percentile(np.log(q[0] / (1 - q[0])) - np.log(q[1] / (1 - q[1])), 2.5)
    assert P.gamma_rule(x, np.exp(low - 0.05))[0, 1] and not P.gamma_rule(x, np.exp(low + 0.05))[0, 1]
    assert not P.gamma_rule(x, 1.0)[1, 0]


def test_gamma_rule_never_calls_a_model_scoring_zero():
    x = np.array([[0] * 50, [1] * 25 + [0] * 25], np.uint8)
    assert not P.gamma_rule(x, 1.0).any()


def test_summary_counts_calls_and_calls_against_the_native_order():
    conf = np.array([[0, 0.99, 0.5], [0.01, 0, 0.98], [0.5, 0.02, 0]])
    s = P.summary(conf, np.array([0.9, 0.2, 0.4]), np.random.default_rng(0))
    assert (s["pairs"], s["called"], s["called_against_native"]) == (3, 2, 1)


def test_numeric_share_reads_the_final_answer_of_a_worked_solution():
    assert P.numeric_share("helm_lite_math", ["So $x \\cdot y = \\boxed{364}$.", "Hence \\boxed{\\frac{1}{2}}."]) == 0.5
    assert P.numeric_share("oll_v2_mathhard", ["4.5", "\\frac{1}{2}"]) == 0.5
    assert P.numeric_share("helm_lite_gsm", ["anything"]) == 1.0
