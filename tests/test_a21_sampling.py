import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_a21_sampling as A  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "rebuild" / "a21_sampling.json"


def test_certified_pairs_are_a_subset_of_separable_pairs():
    rng = np.random.default_rng(0)
    x = (rng.random((8, 400)) < np.linspace(0.3, 0.8, 8)[:, None]).astype(np.uint8)
    r = A.board(x, 3.5, 10.0)
    assert r["certified_share"] <= r["separable_share"]
    assert r["certified_share_at_upper"] <= r["certified_share"]
    assert abs(r["kept_of_separable"] - r["certified_share"] / r["separable_share"]) < 1e-12


def test_identical_models_are_never_separable():
    x = np.tile((np.arange(300) % 3 == 0).astype(np.uint8), (4, 1))
    assert A.board(x, 1.5, None)["separable_share"] == 0.0


def test_saved_results_agree_with_table_3():
    res = json.loads(OUT.read_text(encoding="utf-8"))
    p3 = json.loads((OUT.parent / "p3_certified.json").read_text(encoding="utf-8"))
    for key, r in res.items():
        if key not in ("config", "summary"):
            assert abs(r["certified_share"] - p3[key]["gamma_rule_share"]) < 1e-12
            assert r["top"]["certified"] <= r["top"]["separable_grader"]
