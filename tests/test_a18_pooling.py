import numpy as np

import rb_a18_pooling as A


def test_dersimonian_laird_is_zero_for_homogeneous_and_positive_for_spread():
    v = np.full(5, 0.01)
    assert A.dersimonian_laird(np.zeros(5), v) == 0.0
    assert A.dersimonian_laird(np.array([-0.5, -0.2, 0.0, 0.2, 0.5]), v) > 0.05


def test_shrink_moves_toward_pooled_and_never_gives_zero_variance_with_positive_tau():
    est, var, lam = A.shrink(np.array([0.0, 0.3]), 0.1, np.array([0.04, 0.04]), np.array([0.04, 0.04]))
    assert np.allclose(est, [0.05, 0.2]) and np.allclose(lam, 0.5) and (var > 0).all()


def test_shrink_gives_a_model_without_labels_the_pooled_value_and_prior_variance():
    est, var, lam = A.shrink(np.array([0.0, 0.3]), 0.1, np.array([np.inf, 0.04]), np.array([0.01, 0.01]))
    assert est[0] == 0.1 and var[0] == 0.01 and lam[0] == 0
