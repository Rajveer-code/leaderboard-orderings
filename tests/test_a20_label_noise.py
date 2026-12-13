import numpy as np

import rb_a20_label_noise as A


def test_tipping_point_removes_nothing_when_rates_are_equal():
    n = np.full((6, 2), 50)
    x = np.full((6, 2), 5)
    assert A.tipping_point(x, n)["removed"] == 0


def test_tipping_point_removes_excess_events_from_the_outlying_model():
    n = np.full((6, 2), 50)
    x = np.full((6, 2), 5)
    x[0] = 20  # one model errs far more often
    out = A.tipping_point(x, n)
    assert out["removed"] > 0 and out["p_after"] >= A.ALPHA
    assert {i for i, _ in out["path"]} == {0}
