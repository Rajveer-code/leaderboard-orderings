import numpy as np

import rb_a15_transport as A


def test_proven_violation_needs_opposite_orders_beyond_the_larger_gamma():
    # Three models. Pair (0, 1): grader g says 0 > 1 with log limit 2.0, grader h says 1 > 0 with limit 1.9.
    # Pair (0, 2): opposite orders but h's limit 0.5 is below log(gamma_max). Pair (1, 2): no disagreement.
    lo_g, lo_h = np.full((3, 3), -1.0), np.full((3, 3), -1.0)
    lo_g[0, 1], lo_h[1, 0] = 2.0, 1.9
    lo_g[0, 2], lo_h[2, 0] = 3.0, 0.5
    lo_g[1, 2], lo_h[1, 2] = 1.0, 1.0
    r = A.proven_violations(lo_g, lo_h, gamma_max=np.exp(1.5))
    assert (r["pairs"], r["detectable"], r["proven"]) == (3, 2, 1)
    assert r["contradicted"]  # 1 of 3 pairs > 5%


def test_gamma_sim_grows_with_the_number_of_models():
    rng = np.random.default_rng(0)
    small, large = (A.gamma_sim(n, 0.5, 0.1, rng) for n in (10, 400))
    assert 1 < small < large
