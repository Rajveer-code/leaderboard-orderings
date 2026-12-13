import numpy as np

import rb_a17_tiers as A


def test_tier_counts_recorded_graders():
    assert A.tier("oll_v2_mathhard", "em_2024", "em_v2") == "versions"
    assert A.tier("oll_v2_mathhard", "em_2024", "mathverify") == "tier1"
    assert A.tier("helm_lite_gsm", "gsm_flexible", "mathverify") == "tier2"


def test_split_separates_resolved_and_unresolved_reversals():
    a = np.zeros((3, 400), np.uint8)
    a[0, :300] = 1  # model 0 far ahead of both
    a[1, :100], a[1, 200:210] = 1, 1  # models 1 and 2 differ on 24 items, 2 ahead by 4: z = 4 / sqrt(24), unresolved
    a[2, :100], a[2, 210:224] = 1, 1
    b = a.copy()
    b[1, 300:310] = 1  # the second grader puts model 1 ahead of model 2
    out = A.split(a, b)
    assert out["untied"] == 3 and out["reversed"] == 1
    assert out["resolved"]["reversed"] == 0 and out["unresolved"]["reversed"] == 1
