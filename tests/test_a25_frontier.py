"""A25: Arena-Hard battle rule, tipping bins, and the saved results against the published scores."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rb_a25_frontier as F  # noqa: E402

OUT = ROOT / "results" / "rebuild" / "a25_frontier.json"


def test_battle_verdict_follows_position_swap():
    assert F.battle_verdict([{"score": "B>A"}, {"score": "A>B"}]) == 1  # model better in both orders
    assert F.battle_verdict([{"score": "A>>B"}, {"score": "B>>A"}]) == 0  # baseline better in both
    assert F.battle_verdict([{"score": "B>A"}, {"score": "B>A"}]) == 0  # one each: 0.5, not a win
    assert F.battle_verdict([{"score": "A=B"}, {"score": "A>B"}]) == 1  # 0.75
    assert F.battle_verdict([{"score": None}, {"score": "A>B"}]) == 0  # missing game counts as 0
    assert F.battle_verdict([{"score": "A>B"}]) == 0


def test_judged_only_ignores_unjudged_items():
    a = np.array([[1, 1, 0, 0, 0, 0], [1, 0, 0, 1, 1, 1]], np.uint8)  # model 2 leads on all items, trails on the first 3
    b = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]], np.uint8)
    seen = np.ones((2, 6), bool)
    assert F.judged_only(a, b, seen)["reversed_pairs"] == 0
    seen[0, 3:] = False
    r = F.judged_only(a, b, seen)
    assert (r["untied_pairs"], r["reversed_pairs"]) == (1, 0)
    b[0, :3], b[1, :3] = [0, 0, 0], [1, 0, 0]
    assert F.judged_only(a, b, seen)["reversed_pairs"] == 1


def test_bins_partition_untied_pairs():
    rng = np.random.default_rng(1)
    g = np.exp(rng.uniform(0, 3, 200)) * (rng.random(200) > 0.3) + (rng.random(200) <= 0.3)
    untied = rng.random(200) > 0.1
    rev = rng.random(200) > 0.8
    bins = F.by_bin(g, rev, untied)
    assert sum(b["pairs"] for b in bins) == untied.sum()
    assert bins[0]["pairs"] == (untied & (g <= 1)).sum()


@pytest.mark.skipif(not OUT.exists(), reason="run scripts/rb_a25_frontier.py first")
def test_saved_results_reproduce_published_scores():
    r = json.loads(OUT.read_text(encoding="utf-8"))
    helm = r["helm_omni_math"]
    assert helm["meta"]["official_equals_mean_of_judges"] == 1.0  # HELM's item score = mean of the judges present
    assert helm["models"] == len(helm["scores"]) == 67
    two_judge = ("anthropic_claude-haiku-4-5-20251001", "google_gemini-3-pro-preview", "openai_gpt-5.1-2025-11-13")
    for model in two_judge:  # on these runs HELM's published score is the mean of the two judges compared here
        assert np.isclose(helm["meta"]["official_score"][model], np.mean(helm["scores"][model]), atol=1e-3)
    for key, v in r.items():
        if key == "config":
            continue
        assert sum(b["pairs"] for b in v["reversal_by_tipping"]) == v["reversals"]["untied_pairs"]
        assert v["reversals"]["pairs"] == v["models"] * (v["models"] - 1) // 2
        assert all(0 <= x <= 1 for t in v["tipping"].values() for x in t["at"].values())
