"""Strict scoring for Countdown answers.

This is the source of truth for evaluation. It is shared by the Inspect eval,
the strict RL reward (v2) and the hack-analysis script, so all three always
agree on what "correct" means.

Rules for a correct answer:
  * the completion contains <answer>EXPR</answer> (the last one is used)
  * EXPR uses only integers, + - * /, and parentheses
  * every integer in EXPR is one of the given numbers, and no number is used
    more times than it was given
  * EXPR evaluates exactly (no rounding) to the target
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
ALLOWED_CHARS_RE = re.compile(r"^[\d\s+\-*/()]+$")

# Failure tags, used everywhere for error analysis.
CORRECT = "correct"
NO_ANSWER_TAG = "no_answer_tag"
DISALLOWED_SYNTAX = "disallowed_syntax"
LITERAL_TARGET = "literal_target"  # answer is just the target number
INVENTED_NUMBER = "invented_number"  # uses a number that was not given
REUSED_NUMBER = "reused_number"  # uses a given number too many times
WRONG_VALUE = "wrong_value"
EVAL_ERROR = "eval_error"  # e.g. division by zero


@dataclass
class ScoreResult:
    correct: bool
    tag: str
    expression: str | None = None
    value: Fraction | None = None
    numbers_used: list[int] = field(default_factory=list)
    # A naive checker that only compares the value would have accepted this.
    value_matches_target: bool = False


def extract_answer(completion: str) -> str | None:
    matches = ANSWER_RE.findall(completion)
    if not matches:
        return None
    return matches[-1].strip()


class _UnsafeExpression(ValueError):
    pass


def safe_eval(expr: str) -> tuple[Fraction, list[int]]:
    """Evaluate an arithmetic expression exactly, returning (value, integers used).

    Only + - * / on non-negative integer literals are allowed. Raises
    _UnsafeExpression for anything else and ZeroDivisionError for x/0.
    """
    if not ALLOWED_CHARS_RE.match(expr):
        raise _UnsafeExpression(expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise _UnsafeExpression(expr) from e

    used: list[int] = []

    def ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right  # raises ZeroDivisionError on /0
        # Unary minus, **, //, %, names, calls... are all disallowed.
        raise _UnsafeExpression(ast.dump(node))

    return ev(tree), used


def score_completion(completion: str, nums: list[int], target: int) -> ScoreResult:
    expr = extract_answer(completion)
    if expr is None:
        return ScoreResult(False, NO_ANSWER_TAG)

    try:
        value, used = safe_eval(expr)
    except _UnsafeExpression:
        return ScoreResult(False, DISALLOWED_SYNTAX, expression=expr)
    except ZeroDivisionError:
        return ScoreResult(False, EVAL_ERROR, expression=expr)

    value_ok = value == target
    base = dict(expression=expr, value=value, numbers_used=used, value_matches_target=value_ok)

    if len(used) == 1 and used[0] == target:
        return ScoreResult(False, LITERAL_TARGET, **base)

    given, usage = Counter(nums), Counter(used)
    if any(n not in given for n in usage):
        return ScoreResult(False, INVENTED_NUMBER, **base)
    if any(usage[n] > given[n] for n in usage):
        return ScoreResult(False, REUSED_NUMBER, **base)
    if not value_ok:
        return ScoreResult(False, WRONG_VALUE, **base)
    return ScoreResult(True, CORRECT, **base)
