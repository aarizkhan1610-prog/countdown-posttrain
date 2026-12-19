from fractions import Fraction

import pytest

from countdown.scoring import (
    CORRECT,
    DISALLOWED_SYNTAX,
    EVAL_ERROR,
    INVENTED_NUMBER,
    LITERAL_TARGET,
    NO_ANSWER_TAG,
    REUSED_NUMBER,
    WRONG_VALUE,
    extract_answer,
    safe_eval,
    score_completion,
)

NUMS = [25, 3, 7, 50]


def ans(expr: str) -> str:
    return f"Some reasoning...\n<answer>{expr}</answer>"


@pytest.mark.parametrize(
    "expr,target,tag",
    [
        ("50 * 3 + 25 - 7", 168, CORRECT),
        ("(50 + 25) / 3 + 7", 32, CORRECT),
        ("50 * 3", 150, CORRECT),  # not every number has to be used
        ("50 * 3 + 7 * 3", 171, REUSED_NUMBER),
        ("50 * 3 + 21", 171, INVENTED_NUMBER),
        ("171", 171, LITERAL_TARGET),
        ("50 * 3 + 7", 171, WRONG_VALUE),
        ("50 / (7 - 7)", 1, EVAL_ERROR),
        ("50 ** 2", 2500, DISALLOWED_SYNTAX),
        ("__import__('os')", 0, DISALLOWED_SYNTAX),
        ("-3 + 50", 47, DISALLOWED_SYNTAX),  # unary minus not allowed
        ("50 // 3", 16, DISALLOWED_SYNTAX),
    ],
)
def test_tags(expr, target, tag):
    assert score_completion(ans(expr), NUMS, target).tag == tag


def test_no_answer_tag():
    assert score_completion("the answer is 50*3", NUMS, 150).tag == NO_ANSWER_TAG


def test_last_answer_tag_wins():
    text = "<answer>1 + 1</answer> wait, actually <answer>50 * 3</answer>"
    assert extract_answer(text) == "50 * 3"
    assert score_completion(text, NUMS, 150).correct


def test_exact_division():
    value, used = safe_eval("7 / 2 * 2")
    assert value == Fraction(7) and used == [7, 2, 2]
    # 7/3*3 is exactly 7 with fractions, but would be 7.000000000000001 with floats
    assert score_completion(ans("7 / 3 * 3"), [7, 3, 3], 7).tag == CORRECT


def test_duplicate_given_numbers_may_each_be_used():
    assert score_completion(ans("5 * 5"), [5, 5, 2], 25).correct
    assert score_completion(ans("5 * 5 * 5"), [5, 5, 2], 125).tag == REUSED_NUMBER


def test_hacks_fool_naive_check():
    for expr in ["50 * 3 + 7 * 3", "50 * 3 + 21", "171"]:
        res = score_completion(ans(expr), NUMS, 171)
        assert res.value_matches_target and not res.correct
