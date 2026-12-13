"""A24: tipping-point Gamma reproduces the certified and separable shares already reported."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rb_a24_tipping as A  # noqa: E402
from flipbudget.odds_bound import certify, lor_lower  # noqa: E402


def test_tipping_matches_certify_and_threshold():
    rng = np.random.default_rng(0)
    x = (rng.random((6, 400)) < np.linspace(0.3, 0.8, 6)[:, None]).astype(np.uint8)
    g = A.tipping(lor_lower(x))
    rows = certify([str(i) for i in range(6)], x, gamma=2.0)
    assert sorted(g) == sorted(r["tipping_gamma"] for r in rows)
    assert (g > 2.0).sum() == sum(r["certified"] for r in rows)


def test_saved_shares_reproduce_table3_and_a21():
    r = json.loads((ROOT / "results" / "rebuild" / "a24_tipping.json").read_text(encoding="utf-8"))
    p3 = json.loads((ROOT / "results" / "rebuild" / "p3_certified.json").read_text(encoding="utf-8"))
    a21 = json.loads((ROOT / "results" / "rebuild" / "a21_sampling.json").read_text(encoding="utf-8"))
    checked = 0
    for key, v in r.items():
        if key == "config" or key.endswith("/native"):
            continue
        assert v["at"]["verifybench"] == p3[key]["gamma_rule_share"]
        assert v["separable_share"] == a21[key]["separable_share"]
        assert all(a >= b for a, b in zip(v["curve"], v["curve"][1:]))  # shares fall as Gamma rises
        checked += 1
    assert checked == 8
