"""Rule-based graders (flipbudget.graders) on hand-built records. CPU only."""
import pytest

from flipbudget import graders as G


def rec(response, gold, source="oll_v2_mathhard", **extra):
    return {"source": source, "model": "m", "item_id": "0", "question": "q", "response": response,
            "gold": gold, "native": 0, "extra": extra}


@pytest.mark.parametrize("gold, expected", [
    ("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 72", "72"),
    ("#### 1,250", "1250"),
    ("The total is 40+50+30 = 120 minutes. The answer is 120.", "120"),
])
def test_gold_number(gold, expected):
    assert G.gold_number(gold) == expected


def test_gsm_strict_needs_hash_marker():
    assert G.grade(rec("so 3+4 = 7\n#### 7", "#### 7", "oll_v1_gsm8k"), "gsm_strict") == 1
    assert G.grade(rec("so 3+4 = 7. The answer is 7", "#### 7", "oll_v1_gsm8k"), "gsm_strict") == 0


def test_gsm_flexible_takes_last_number():
    assert G.grade(rec("3+4 = 7. The answer is 7", "#### 7", "oll_v1_gsm8k"), "gsm_flexible") == 1
    assert G.grade(rec("The answer is 7 apples, then 8", "#### 7", "oll_v1_gsm8k"), "gsm_flexible") == 0
    assert G.grade(rec("It costs $1,250.", "The answer is 1250.", "helm_lite_gsm"), "gsm_flexible") == 1


def test_boxed_and_mathverify_on_equivalent_forms():
    r = rec(r"so the result is $\boxed{\frac{1}{2}}$", r"\frac12", solution=r"Hence $\boxed{\frac{1}{2}}$.")
    assert G.grade(r, "boxed") == 1
    assert G.grade(r, "mathverify") == 1
    wrong = rec(r"so the result is $\boxed{\frac{1}{3}}$", r"\frac12", solution=r"Hence $\boxed{\frac{1}{2}}$.")
    assert G.grade(wrong, "boxed") == 0
    assert G.grade(wrong, "mathverify") == 0


def test_em_2024_needs_final_answer_template():
    gold = "5"
    assert G.grade(rec("Final Answer: The final answer is $5$. I hope it is correct.", gold), "em_2024") == 1
    assert G.grade(rec(r"the answer is $\boxed{5}$", gold), "em_2024") == 0  # boxed only: 2024 scorer misses it


def test_worked_solution_gold_is_reduced_to_its_final_answer():
    gold = r"Let $s$ be the side, so the error is \(12/2\). Hence $\boxed{6}$ in 1 step."
    r = rec(r"therefore \boxed{6}", gold, "verify_bench")
    assert G.final_answer(gold) == "6" and G.final_answer(r"\frac12") == r"\frac12"
    assert G.final_answer(r"empty \boxed{}") == r"empty \boxed{}"
    assert [G.grade(r, g) for g in ("boxed", "gsm_flexible", "mathverify")] == [1, 1, 1]


def test_solution_never_wraps_text_that_already_has_math():
    for gold in (r"Let's say \( s = 6 \), so it is 6", "so $x = 6$ holds"):
        assert G.solution(rec("x", gold, "verify_bench")) == gold


def test_solution_falls_back_to_dollar_gold():
    assert G.solution(rec("x", "#### 72", "oll_v1_gsm8k")) == "$72$"
    assert G.solution(rec("x", r"\frac12", "verify_bench")) == r"$\frac12$"


@pytest.mark.parametrize("text, verdict", [("Correct", 1), (" incorrect\n", 0), ("Incorrect.", 0), ("unsure", -1)])
def test_parse_xverify(text, verdict):
    assert G.parse_xverify(text) == verdict


def test_batches_cover_every_index_once_and_respect_budget():
    lengths = [900, 50, 4000, 120, 120, 3000, 10]
    fixed = G._batches(lengths, 3, None)
    assert fixed == [[0, 1, 2], [3, 4, 5], [6]]
    budgeted = G._batches(lengths, 16, 4000)
    assert sorted(i for b in budgeted for i in b) == list(range(len(lengths)))
    assert all(len(b) * max(lengths[i] for i in b) <= 4000 or len(b) == 1 for b in budgeted)


def test_gsm_strict_is_the_recorded_v1_scorer():
    """lighteval quasi_exact_match_gsm8k: first '####' number, commas removed, no other normalisation."""
    assert G.grade(rec("#### 7\n\nQuestion: next one\n#### 9", "#### 7", "oll_v1_gsm8k"), "gsm_strict") == 1
    assert G.grade(rec("#### 9\n\nQuestion: next one\n#### 7", "#### 7", "oll_v1_gsm8k"), "gsm_strict") == 0
    assert G.grade(rec("#### 1,000", "1000", "oll_v1_gsm8k"), "gsm_strict") == 1
    assert G.grade(rec("#### 7.", "7", "oll_v1_gsm8k"), "gsm_strict") == 0
