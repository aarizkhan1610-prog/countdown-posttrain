"""Countdown post-training project: data, scoring and rewards."""

from .generator import Problem, generate_problem, generate_split
from .scoring import ScoreResult, score_completion, extract_answer
from .rewards import reward_v1_naive, reward_v2_strict, format_reward

__all__ = [
    "Problem",
    "generate_problem",
    "generate_split",
    "ScoreResult",
    "score_completion",
    "extract_answer",
    "reward_v1_naive",
    "reward_v2_strict",
    "format_reward",
]
