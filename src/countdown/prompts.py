"""Prompt templates. Keep these fixed across base, SFT and RL so comparisons are fair."""

SYSTEM_PROMPT = (
    "You are solving arithmetic puzzles. Think briefly, then give your final "
    "expression inside <answer></answer> tags."
)

USER_TEMPLATE = (
    "Using the numbers {nums}, write an arithmetic expression that equals {target}.\n"
    "Rules: use only + - * / and parentheses; each given number may be used at most "
    "once; you do not have to use every number.\n"
    "End with the expression in <answer></answer> tags, e.g. <answer>(3 + 5) * 2</answer>."
)


def user_prompt(nums: list[int], target: int) -> str:
    return USER_TEMPLATE.format(nums=nums, target=target)


def chat_prompt(nums: list[int], target: int) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(nums, target)},
    ]
