import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_a23_var as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_block_keeps_sources_apart():
    a = (np.array([[1, 2]]), np.array([[5, 6]]))
    b = (np.array([[3], [4]]), np.array([[7], [8]]))
    x, n = A.block(a, b)
    assert x.tolist() == [[1, 2, 0], [0, 0, 3], [0, 0, 4]] and n.tolist() == [[5, 6, 0], [0, 0, 7], [0, 0, 8]]


def test_replication_reading():
    p1 = {"sigma_t": 0.5, "sigma_t_ci95": [0.3, 0.8], "sigma_b": 0.2, "sigma_b_ci95": [0.0, 0.6]}
    near = {"t": {"sigma_mle": 0.6, "sigma_ci95": [0.4, 0.9]}, "b": {"sigma_mle": 0.1, "sigma_ci95": [0.0, 0.5]}}
    far = {"t": {"sigma_mle": 1.5, "sigma_ci95": [1.1, 2.0]}, "b": near["b"]}
    assert A.replicates(near, p1)["both"] is True
    assert A.replicates(far, p1)["both"] is False


def test_tables_reproduce_p1_sigma_on_verifybench():
    import rb_p1_heterogeneity as P1
    from flipbudget import grader_error as E
    p1 = json.loads((ROOT / "results" / "rebuild" / "p1_heterogeneity.json").read_text(encoding="utf-8"))
    models, types, m, t, h, acc = P1.load()
    for g in ("mathverify", "xverify"):
        tabs = A.tables(acc[g], h, m, t, (len(models), len(types)))
        for s in ("t", "b"):
            assert abs(E.fit(*tabs[s])["sigma"] - p1[f"gamma_cal_{g}"][f"sigma_{s}"]) < 1e-4  # L-BFGS-B tolerance; a table difference would move sigma far more


def test_saved_per_model_rates_add_up():
    """Per-model rates, weighted by each model's right/wrong counts, give the split's overall error rates."""
    r = json.loads((ROOT / "results" / "rebuild" / "a23_var.json").read_text(encoding="utf-8"))
    for split in ("test", "generalization"):
        for g, per in r[split]["per_model"].items():
            right = sum(v["right"] for v in per.values())
            assert right == r[split]["human_correct"]
            fr = sum(v["false_reject"] * v["right"] for v in per.values()) / right
            assert abs(fr - r[split]["error_rates"][g]["false_reject"]) < 1e-12
