import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from flipbudget import odds_bound as O

ROOT = Path(__file__).resolve().parents[1]


def write(path, verdicts):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "item", "verdict"])
        for m, row in verdicts.items():
            w.writerows([m, i, v] for i, v in enumerate(row))


def test_gamma_cal_matches_the_calibration_results():
    p1 = json.loads((ROOT / "results" / "rebuild" / "p1_heterogeneity.json").read_text(encoding="utf-8"))
    assert O.GAMMA_CAL == {g: p1[f"gamma_cal_{g}"]["at_estimate"] for g in O.GAMMA_CAL}


def test_certify_orders_pairs_and_reports_tipping_gamma(tmp_path):
    rng = np.random.default_rng(0)
    write(tmp_path / "v.csv", {"strong": (rng.random(2000) < 0.9).astype(int), "weak": (rng.random(2000) < 0.3).astype(int)})
    models, x = O.read_long(tmp_path / "v.csv")
    (row,) = O.certify(models, x, gamma=3.0)
    assert row["model_a"] == "strong" and row["certified"]
    assert row["tipping_gamma"] == pytest.approx(np.exp(row["log_odds_ratio_lower"])) and row["tipping_gamma"] > 3.0
    assert not O.certify(models, x, gamma=row["tipping_gamma"] * 1.01)[0]["certified"]


def test_not_graded_counts_as_rejected_and_missing_items_fail(tmp_path):
    write(tmp_path / "v.csv", {"a": [1, -1, 1], "b": [0, 1, 1]})
    _, x = O.read_long(tmp_path / "v.csv")
    assert x.tolist() == [[1, 0, 1], [0, 1, 1]]
    write(tmp_path / "w.csv", {"a": [1, 0, 1], "b": [0, 1]})
    with pytest.raises(ValueError):
        O.read_long(tmp_path / "w.csv")


def test_cli_certify_writes_one_row_per_pair(tmp_path):
    write(tmp_path / "v.csv", {"a": [1] * 50 + [0] * 50, "b": [1] * 10 + [0] * 90, "c": [1] * 12 + [0] * 88})
    out = tmp_path / "out.csv"
    r = subprocess.run([sys.executable, "-m", "flipbudget.cli", "certify", str(tmp_path / "v.csv"), "--gamma", "2",
                        "--out", str(out)], capture_output=True, text=True, check=True)
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 3 and "pairs certified" in r.stderr
