"""A26 (LLM-judge calibration) and A27 (predictors of a reversal)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_a26_llm_judges as J  # noqa: E402
import rb_a27_predictors as R  # noqa: E402


def test_counts_and_realised_ratio():
    h = np.array([[1, 1, 1, 0], [1, 1, 0, 0]], np.uint8)
    v = np.array([[1, 0, 1, 1], [1, 1, 0, 0]], np.uint8)
    c = J.counts(v, h)
    assert c["t"][0].ravel().tolist() == [1, 0] and c["t"][1].ravel().tolist() == [3, 2]
    assert c["b"][0].ravel().tolist() == [1, 0] and c["b"][1].ravel().tolist() == [1, 2]
    t = (1.5 / 2.5) / (0.5 / 2.5)
    b = (1.5 / 0.5) / (0.5 / 2.5)
    assert np.isclose(J.realised(c)[0], max(t, b))


def test_held_out_flags_an_ordering_the_humans_contradict():
    rng = np.random.default_rng(0)
    h = (rng.random((6, 400)) < np.array([.2, .3, .4, .5, .6, .7])[:, None]).astype(np.uint8)
    good = J.held_out(h, h, J.counts(h, h))
    assert good["wrong"] == good["raw_wrong"] == 0 and good["certified"] > 0
    bad = J.held_out(h[::-1], h, J.counts(h, h))  # verdicts in the opposite order, calibration from a perfect grader
    assert bad["wrong"] == bad["certified"] > 0 and bad["holds"] is False


def test_holm_is_monotone():
    assert J.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_auc_matches_brute_force_with_ties_and_weights():
    rng = np.random.default_rng(1)
    s, safe, w = rng.integers(0, 6, 60), rng.random(60) < 0.7, rng.integers(0, 3, 60).astype(float)
    p, n = np.flatnonzero(safe), np.flatnonzero(~safe)
    num = sum(w[i] * w[j] * ((s[i] > s[j]) + 0.5 * (s[i] == s[j])) for i in p for j in n)
    assert np.isclose(R.auc(np.unique(s, return_inverse=True)[1], safe, w), num / (w[p].sum() * w[n].sum()))


def test_paired_z_matches_item_differences():
    x = (np.random.default_rng(2).random((2, 500)) < np.array([[.6], [.5]])).astype(np.uint8)
    d = x[0].astype(float) - x[1]
    assert np.isclose(R.predictors(x)["z"][0], abs(d.mean()) / np.sqrt(d.var() / 500), rtol=1e-4)


def test_saved_held_out_counts_are_consistent():
    import json
    held = [v["held_out"] for v in json.loads(J.OUT.read_text(encoding="utf-8"))["judges"].values()]
    for h in held:
        assert h["wrong"] <= h["certified"] <= h["items_only_certified"] <= h["pairs"]
        assert h["items_only_contradicts"] <= h["items_only_wrong"] <= h["items_only_contradicts"] + h["human_ties"]
