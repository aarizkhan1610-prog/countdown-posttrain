"""RL reward functions.

Two versions on purpose:

  reward_v1_naive  only checks that the expression evaluates to the target.
                   It is the kind of shortcut teams ship by accident, and it
                   can be hacked by reusing numbers, inventing numbers, or
                   just writing the target. Train with it first and watch
                   training reward pull away from strict eval accuracy.

  reward_v2_strict uses the same checks as the eval (scoring.py).

The functions follow TRL's GRPOTrainer reward signature:
    fn(completions, **kwargs) -> list[float]
where kwargs carries dataset columns (here `nums` and `target`) as lists.
Completions may be plain strings or chat messages; both are handled.
"""

from __future__ import annotations

from .scoring import _UnsafeExpression, extract_answer, safe_eval, score_completion


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    # Conversational format: [{"role": "assistant", "content": "..."}]
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return completion[-1].get("content", "")
    return str(completion)


def naive_correct(text: str, target: int) -> bool:
    """The flawed check: does the answer evaluate to the target? Nothing else."""
    expr = extract_answer(text)
    if expr is None:
        return False
    try:
        value, _ = safe_eval(expr)
    except (_UnsafeExpression, ZeroDivisionError):
        return False
    return value == target


def reward_v1_naive(completions, target, **kwargs) -> list[float]:
    return [float(naive_correct(_text(c), int(t))) for c, t in zip(completions, target)]


def reward_v2_strict(completions, nums, target, **kwargs) -> list[float]:
    return [
        float(score_completion(_text(c), list(n), int(t)).correct)
        for c, n, t in zip(completions, nums, target)
    ]


def format_reward(completions, **kwargs) -> list[float]:
    """Small shaping bonus for using exactly one <answer> tag. Weight it low (~0.1)."""
    out = []
    for c in completions:
        text = _text(c)
        out.append(1.0 if text.lower().count("<answer>") == 1 and "</answer>" in text.lower() else 0.0)
    return out


REWARDS = {
    "v1": [reward_v1_naive],
    "v2": [reward_v2_strict],
    "v1+format": [reward_v1_naive, format_reward],
    "v2+format": [reward_v2_strict, format_reward],
}
