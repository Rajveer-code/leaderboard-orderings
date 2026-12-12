import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_p4_transport as T  # noqa: E402


def test_weighted_rates_weight_each_label_by_its_cell():
    # human right: weights 3 (accepted) and 1 (rejected) -> t = 0.75; human wrong: weights 2 (accepted), 6 -> b = 0.25
    r = T.weighted_rates([3, 1, 2, 6], [1, 1, 0, 0], [1, 0, 1, 0])
    assert r == {"t": 0.75, "b": 0.25}


def test_design_weights_add_up_to_the_population():
    rows = T.audit_rows("as_incorrect")
    assert len(rows) == 400 and abs(sum(w for _, w, _, _ in rows) - 35613) < 1e-6
