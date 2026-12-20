"""Countdown problem generator.

Every problem is built by combining a random subset of the input numbers, so a
solution is guaranteed to exist. The reference solution is stored for debugging
and analysis, but it is never shown to the model.

Diversity controls (added after data_stats.py showed ~85% of solutions were
only + and -):
  * numbers are a mix of small (1-10) and large values, as in real Countdown,
    so multiplication and division stay inside the target range
  * operators are picked with weights among the ones that are feasible at
    each step, upweighting * and / which are otherwise rarely possible
  * generate_split caps each "operator signature" (the set of distinct
    operators a reference solution uses, e.g. "+*" or "-/") at max_share of
    the split, so no single pattern dominates
Each problem records its signature, shape and number of numbers used, so
evals can be broken down by them later.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

OPS = "+-*/"


@dataclass
class Problem:
    id: str
    nums: list[int]
    target: int
    solution: str  # one valid expression (there are usually several)
    split: str
    ops: str = ""  # distinct operators in the reference solution, in "+-*/" order
    n_used: int = 0  # how many of the given numbers the reference solution uses
    shape: str = ""  # "linear" (each step adds one number) or "branching"

    def to_json(self) -> str:
        return json.dumps(asdict(self))


DEFAULT_OP_WEIGHTS = {"+": 1.0, "-": 1.0, "*": 1.6, "/": 2.5}

# Difficulty presets. "ood" uses more numbers and bigger targets than train.
PRESETS: dict[str, dict] = {
    # min_used: the reference solution must combine at least this many numbers.
    # Without it, about half of "standard" problems were one-step a+b or a-b.
    "easy": dict(n_nums=(3, 3), small=(1, 10), large=(11, 50), small_frac=0.4,
                 target_range=(10, 200), min_used=2),
    "standard": dict(n_nums=(3, 4), small=(1, 10), large=(11, 100), small_frac=0.4,
                     target_range=(10, 1000), min_used=3),
    "ood": dict(n_nums=(5, 6), small=(1, 10), large=(11, 100), small_frac=0.35,
                target_range=(100, 5000), min_used=4),
}


@dataclass
class _Node:
    value: int
    expr: str
    ops: frozenset
    leaves: int


def _combine(a: _Node, b: _Node, rng: random.Random, max_value: int,
             weights: dict[str, float]) -> tuple[_Node, bool] | None:
    """Combine two nodes with a weighted-random operation that keeps values positive integers.

    Returns (node, branching) where branching is True if both inputs were
    already compound expressions, e.g. (a + b) * (c - d).
    """
    if a.value < b.value:
        a, b = b, a
    va, vb = a.value, b.value
    feasible = ["+"]
    if va > vb:
        feasible.append("-")
    if va > 1 and vb > 1 and va * vb <= max_value:
        feasible.append("*")
    if vb > 1 and va % vb == 0:
        feasible.append("/")
    op = rng.choices(feasible, weights=[weights[o] for o in feasible])[0]
    value = {"+": va + vb, "-": va - vb, "*": va * vb, "/": va // vb}[op]
    node = _Node(value, f"({a.expr} {op} {b.expr})", a.ops | b.ops | {op}, a.leaves + b.leaves)
    return node, (a.leaves > 1 and b.leaves > 1)


def _draw_number(rng: random.Random, small: tuple[int, int], large: tuple[int, int], small_frac: float) -> int:
    return rng.randint(*small) if rng.random() < small_frac else rng.randint(*large)


def generate_problem(
    rng: random.Random,
    n_nums: tuple[int, int],
    small: tuple[int, int],
    large: tuple[int, int],
    small_frac: float,
    target_range: tuple[int, int],
    min_used: int = 2,
    op_weights: dict[str, float] | None = None,
    split: str = "train",
    idx: int = 0,
    max_tries: int = 1000,
) -> Problem:
    weights = op_weights or DEFAULT_OP_WEIGHTS
    lo, hi = target_range
    for _ in range(max_tries):
        n = rng.randint(*n_nums)
        nums = [_draw_number(rng, small, large, small_frac) for _ in range(n)]
        k = rng.randint(min(min_used, n), n)
        pool = [_Node(v, str(v), frozenset(), 1) for v in rng.sample(nums, k)]
        branching = False
        while len(pool) > 1:
            i, j = rng.sample(range(len(pool)), 2)
            # Allow intermediate values above the target range: a big product
            # can still be divided or subtracted back down.
            node, br = _combine(pool[i], pool[j], rng, max_value=hi * 10, weights=weights)
            branching |= br
            pool = [p for t, p in enumerate(pool) if t not in (i, j)] + [node]
        root = pool[0]
        if not (lo <= root.value <= hi) or root.value in nums:
            continue
        expr = root.expr[1:-1] if root.expr.startswith("(") else root.expr
        return Problem(
            id=f"{split}-{idx:06d}", nums=nums, target=root.value, solution=expr, split=split,
            ops="".join(o for o in OPS if o in root.ops), n_used=k,
            shape="branching" if branching else "linear",
        )
    raise RuntimeError("Could not generate a problem; loosen the preset ranges.")


def generate_split(n: int, preset: str, split: str, seed: int, max_share: float = 0.12) -> list[Problem]:
    """Generate n unique problems, capping any one operator signature at max_share of the split."""
    rng = random.Random(seed)
    cfg = PRESETS[preset]
    cap = max(1, int(max_share * n))
    problems: list[Problem] = []
    seen: set[tuple] = set()
    per_sig: Counter[str] = Counter()
    attempts = 0
    while len(problems) < n:
        attempts += 1
        if attempts > 500 * n:
            raise RuntimeError(f"max_share={max_share} is too strict for preset {preset!r}; raise it.")
        p = generate_problem(rng, split=split, idx=len(problems), **cfg)
        key = (tuple(sorted(p.nums)), p.target)
        if key in seen or per_sig[p.ops] >= cap:
            continue
        seen.add(key)
        per_sig[p.ops] += 1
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
