"""Inspect generated splits before training on them.

    uv run python scripts/data_stats.py                 # all splits in data/
    uv run python scripts/data_stats.py --solve 300     # also brute-force solution counts

Prints, per split: how many numbers per problem, target range, how many
numbers the reference solution uses, and which operators it uses. With
--solve it brute-forces every valid expression for a sample of problems and
reports how many distinct solutions each has. Fewer solutions = harder.
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from countdown.generator import read_jsonl
from countdown.scoring import safe_eval


def all_values(nums: tuple[int, ...]) -> dict[Fraction, set[str]]:
    """Every value reachable from SOME subset of nums (each used at most once)."""
    memo: dict[tuple[int, ...], dict[Fraction, set[str]]] = {}

    def exact(ns: tuple[int, ...]) -> dict[Fraction, set[str]]:
        # values that use ALL of ns exactly once
        if ns in memo:
            return memo[ns]
        if len(ns) == 1:
            memo[ns] = {Fraction(ns[0]): {str(ns[0])}}
            return memo[ns]
        out: dict[Fraction, set[str]] = {}
        idx = range(len(ns))
        for r in range(1, len(ns)):
            for left in combinations(idx, r):
                if 0 not in left:  # avoid counting each split twice
                    continue
                lt = tuple(sorted(ns[i] for i in left))
                rt = tuple(sorted(ns[i] for i in idx if i not in left))
                for a, ea in exact(lt).items():
                    for b, eb in exact(rt).items():
                        cands = [(a + b, f"({ea}+{eb})"), (a * b, f"({ea}*{eb})"),
                                 (a - b, f"({ea}-{eb})"), (b - a, f"({eb}-{ea})")]
                        if b:
                            cands.append((a / b, f"({ea}/{eb})"))
                        if a:
                            cands.append((b / a, f"({eb}/{ea})"))
                        for v, e in cands:
                            out.setdefault(v, set()).add(e)
        memo[ns] = out
        return out

    reach: dict[Fraction, set[str]] = {}
    for r in range(1, len(nums) + 1):
        for sub in set(combinations(sorted(nums), r)):
            for v, es in exact(sub).items():
                reach.setdefault(v, set()).update(es)
    return reach


def describe(name: str, rows: list[dict], solve: int) -> None:
    n_nums = Counter(len(r["nums"]) for r in rows)
    targets = [r["target"] for r in rows]
    used = Counter(len(safe_eval(r["solution"])[1]) for r in rows)
    ops = Counter(ch for r in rows for ch in r["solution"] if ch in "+-*/")
    total_ops = sum(ops.values())

    print(f"\n== {name}: {len(rows)} problems")
    print("  numbers per problem :", dict(sorted(n_nums.items())))
    print(f"  target              : min {min(targets)}, median {int(statistics.median(targets))}, max {max(targets)}")
    print("  numbers used by ref :", dict(sorted(used.items())))
    print("  operator mix        :", {o: f"{c / total_ops:.0%}" for o, c in ops.most_common()})
    has = {o: sum(o in r["solution"] for r in rows) / len(rows) for o in "+-*/"}
    print("  solutions using op  :", {o: f"{v:.0%}" for o, v in has.items()})
    if "ops" in rows[0]:
        sigs = Counter(r["ops"] for r in rows)
        print(f"  op signatures ({len(sigs)}) :", ", ".join(f"{s}={c / len(rows):.0%}" for s, c in sigs.most_common()))
        shapes = Counter(r["shape"] for r in rows if r["n_used"] >= 4)
        if shapes:
            tot = sum(shapes.values())
            print("  shape (4+ numbers)  :", {s: f"{c / tot:.0%}" for s, c in shapes.items()})

    if solve:
        counts = []
        for r in rows[:solve]:
            sols = all_values(tuple(r["nums"])).get(Fraction(r["target"]), set())
            counts.append(len(sols))
        buckets = Counter("1" if c == 1 else "2-5" if c <= 5 else "6-20" if c <= 20 else ">20" for c in counts)
        print(f"  solutions (sample {len(counts)}): median {int(statistics.median(counts))}, "
              + ", ".join(f"{k}: {buckets[k] / len(counts):.0%}" for k in ["1", "2-5", "6-20", ">20"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--solve", type=int, default=0, help="brute-force solution counts for this many problems per split")
    args = ap.parse_args()
    for split in ["train", "val", "test", "ood"]:
        path = args.data / f"{split}.jsonl"
        if path.exists():
            describe(split, read_jsonl(path), args.solve if split != "ood" else min(args.solve, 30))


if __name__ == "__main__":
    main()
