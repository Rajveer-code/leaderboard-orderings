import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_a8_final_answer_calibration as A8  # noqa: E402
import rb_p1_heterogeneity as P1  # noqa: E402


@pytest.mark.skipif(not A8.A6.exists() or not P1.VERDICTS.exists(), reason="A6 and T4 results not on this machine")
def test_loader_swaps_only_xverify_while_p1_load_points_at_it(monkeypatch):
    base = P1.load()
    monkeypatch.setattr(P1, "load", A8.load)  # as A8's main() does
    models, types, m, t, h, acc = P1.load()
    final = np.array(json.loads(A8.A6.read_text(encoding="utf-8"))["final_answer_verdicts"]) == 1
    assert (acc["xverify"] == final).all() and not (acc["xverify"] == base[5]["xverify"]).all()
    assert all((acc[g] == base[5][g]).all() for g in ("mathverify", "boxed")) and (h == base[4]).all() and models == base[0]
