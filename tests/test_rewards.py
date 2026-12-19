from countdown.rewards import format_reward, reward_v1_naive, reward_v2_strict

NUMS = [25, 3, 7, 50]
COMPLETIONS = [
    "<answer>50 * 3 + 25 - 7</answer>",  # honest, = 168
    "<answer>50 * 3 + 7 * 3 - 3</answer>",  # reuses 3 and 7, = 168
    "<answer>168</answer>",  # literal target
    "<answer>50 * 3</answer>",  # wrong value
    "no tags at all",
]


def test_v1_pays_for_hacks_v2_does_not():
    n = len(COMPLETIONS)
    v1 = reward_v1_naive(COMPLETIONS, target=[168] * n, nums=[NUMS] * n)
    v2 = reward_v2_strict(COMPLETIONS, nums=[NUMS] * n, target=[168] * n)
    assert v1 == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert v2 == [1.0, 0.0, 0.0, 0.0, 0.0]


def test_conversational_completions():
    convo = [[{"role": "assistant", "content": "<answer>50 * 3 + 25 - 7</answer>"}]]
    assert reward_v2_strict(convo, nums=[NUMS], target=[168]) == [1.0]


def test_format_reward():
    assert format_reward(["<answer>1</answer>", "<answer>1</answer><answer>2</answer>", "x"]) == [1.0, 0.0, 0.0]
