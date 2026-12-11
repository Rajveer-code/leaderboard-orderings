"""The leaderboard's MATH scorer changed in November 2024: version 2.0 accepts equal strings that 1.0 cannot parse."""
import pytest

from flipbudget import graders as G

TAIL = "Final Answer: The final answer is ${}$. I hope it is correct."


@pytest.mark.parametrize("answer, gold, v1, v2", [
    ("100\\%", "100\\%", 0, 1),
    ("[-3, 2]", "[-3, 2]", 0, 1),
    ("\\frac{1}{2}", "\\frac{1}{2}", 1, 1),
    ("0.5", "\\frac{1}{2}", 1, 1),
    ("3", "4", 0, 0),
])
def test_versions_differ_only_on_strings_the_parser_rejects(answer, gold, v1, v2):
    rec = {"source": "oll_v2_mathhard", "response": TAIL.format(answer), "gold": gold, "extra": {}}
    assert (G.grade(rec, "em_2024"), G.grade(rec, "em_v2")) == (v1, v2)


def test_both_versions_need_the_answer_template():
    rec = {"source": "oll_v2_mathhard", "response": "so the area is $\\boxed{4.5}$.", "gold": "4.5", "extra": {}}
    assert (G.grade(rec, "em_2024"), G.grade(rec, "em_v2"), G.grade(rec, "boxed")) == (0, 0, 1)
