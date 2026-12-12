import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_p5_evidence as P  # noqa: E402

M = np.repeat(np.arange(22), 40)                    # 22 models x 40 labels
T = np.tile(np.arange(4), 22 * 10)                  # 4 answer types, cycling
H = np.tile(np.repeat([True, False], 4), 22 * 5)    # right/wrong, so every type has both


def test_draw_takes_k_models_and_l_labels_each_with_every_type_on_both_sides():
    chosen, keep, redraws = P.draw(5, 10, 0, M, T, H, 22, 4)
    assert len(set(chosen)) == 5 and keep.sum() == 50 and set(M[keep]) == set(chosen)
    assert all(np.bincount(T[keep & side], minlength=4).all() for side in (H, ~H)) and redraws >= 0
    again = P.draw(5, 10, 0, M, T, H, 22, 4)
    assert (again[1] == keep).all()  # seeded per subset: a resumed run draws the same rows
    assert P.draw(22, None, 0, M, T, H, 22, 4)[1].all()
