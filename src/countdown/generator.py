"""Countdown problem generator.

Every problem is built by combining a random subset of the input numbers, so a
solution is guaranteed to exist. The reference solution is stored for debugging
and for SFT baselines, but it is never shown to the model.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Problem:
    id: str
    nums: list[int]
    target: int
    solution: str  # one valid expression (there are usually many)
    split: str

    def to_json(self) -> str:
        return json.dumps(asdict(self))


# Difficulty presets. "ood" is deliberately harder than anything in train.
PRESETS: dict[str, dict] = {
    # min_used: the reference solution must combine at least this many numbers.
    # Without it, about half of "standard" problems were one-step a+b or a-b.
    "easy": dict(n_nums=(3, 3), num_range=(1, 50), target_range=(10, 200), min_used=2),
    "standard": dict(n_nums=(3, 4), num_range=(1, 100), target_range=(10, 1000), min_used=3),
    "ood": dict(n_nums=(5, 6), num_range=(1, 100), target_range=(100, 5000), min_used=4),
}


def _combine(a: tuple[int, str], b: tuple[int, str], rng: random.Random) -> tuple[int, str] | None:
    """Combine two (value, expr) items with a random legal operation.

    Only integer, positive intermediate results are allowed, which keeps the
    task in classic Countdown territory.
    """
    (va, ea), (vb, eb) = a, b
    if va < vb:
        (va, ea), (vb, eb) = (vb, eb), (va, ea)
    ops = ["+", "*"]
    if va > vb:
        ops.append("-")
    if vb > 1 and va % vb == 0:
        ops.append("/")
    op = rng.choice(ops)
    if op == "*" and (va == 1 or vb == 1):
        return None  # multiplying by 1 is a wasted step
    value = {"+": va + vb, "-": va - vb, "*": va * vb, "/": va // vb}[op]
    return value, f"({ea} {op} {eb})"


def generate_problem(
    rng: random.Random,
    n_nums: tuple[int, int],
    num_range: tuple[int, int],
    target_range: tuple[int, int],
    min_used: int = 2,
    split: str = "train",
    idx: int = 0,
    max_tries: int = 1000,
) -> Problem:
    for _ in range(max_tries):
        n = rng.randint(*n_nums)
        nums = [rng.randint(*num_range) for _ in range(n)]
        k = rng.randint(min(min_used, n), n)
        pool = [(v, str(v)) for v in rng.sample(nums, k)]
        ok = True
        while len(pool) > 1:
            i, j = rng.sample(range(len(pool)), 2)
            combined = _combine(pool[i], pool[j], rng)
            if combined is None:
                ok = False
                break
            pool = [p for t, p in enumerate(pool) if t not in (i, j)] + [combined]
        if not ok:
            continue
        target, expr = pool[0]
        lo, hi = target_range
        if not (lo <= target <= hi) or target in nums:
            continue
        expr = expr[1:-1] if expr.startswith("(") and expr.endswith(")") else expr
        return Problem(id=f"{split}-{idx:06d}", nums=nums, target=target, solution=expr, split=split)
    raise RuntimeError("Could not generate a problem; loosen the preset ranges.")


def generate_split(n: int, preset: str, split: str, seed: int) -> list[Problem]:
    rng = random.Random(seed)
    cfg = PRESETS[preset]
    problems: list[Problem] = []
    seen: set[tuple] = set()
    while len(problems) < n:
        p = generate_problem(rng, split=split, idx=len(problems), **cfg)
        key = (tuple(sorted(p.nums)), p.target)
        if key in seen:
            continue
        seen.add(key)
        problems.append(p)
    return problems


def write_jsonl(problems: list[Problem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in problems:
            f.write(p.to_json() + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]
