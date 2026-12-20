from countdown.generator import PRESETS, generate_split
from countdown.scoring import score_completion


def test_reference_solutions_are_valid():
    for preset in PRESETS:
        for p in generate_split(200, preset, "test", seed=123):
            res = score_completion(f"<answer>{p.solution}</answer>", p.nums, p.target)
            assert res.correct, (p, res)
            lo, hi = PRESETS[preset]["target_range"]
            assert lo <= p.target <= hi
            assert p.target not in p.nums
            assert len(res.numbers_used) >= PRESETS[preset]["min_used"]


def test_operator_diversity():
    probs = generate_split(1000, "standard", "train", seed=11)
    sigs = {}
    for p in probs:
        sigs[p.ops] = sigs.get(p.ops, 0) + 1
        assert set(p.ops) == {c for c in p.solution if c in "+-*/"}
    assert max(sigs.values()) <= 120  # max_share=0.12 cap
    assert sum("*" in p.ops for p in probs) / len(probs) > 0.4
    assert sum("/" in p.ops for p in probs) / len(probs) > 0.2


def test_deterministic_and_unique():
    a = generate_split(100, "standard", "train", seed=7)
    b = generate_split(100, "standard", "train", seed=7)
    assert [x.to_json() for x in a] == [x.to_json() for x in b]
    keys = {(tuple(sorted(p.nums)), p.target) for p in a}
    assert len(keys) == len(a)
