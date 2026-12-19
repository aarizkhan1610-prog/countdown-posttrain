"""Generate train / val / test / ood splits as JSONL in data/.

    uv run python scripts/make_data.py
    uv run python scripts/make_data.py --train 50000 --preset standard

Different seeds per split, and exact-duplicate (nums, target) pairs are
removed across splits so test problems never appear in training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from countdown.generator import generate_split, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--preset", default="standard", choices=["easy", "standard"])
    ap.add_argument("--train", type=int, default=20_000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--test", type=int, default=1_000)
    ap.add_argument("--ood", type=int, default=500)
    args = ap.parse_args()

    test = generate_split(args.test, args.preset, "test", seed=1)
    val = generate_split(args.val, args.preset, "val", seed=2)
    ood = generate_split(args.ood, "ood", "ood", seed=3)
    held_out = {(tuple(sorted(p.nums)), p.target) for p in test + val + ood}

    train = [
        p
        for p in generate_split(args.train + len(held_out), args.preset, "train", seed=0)
        if (tuple(sorted(p.nums)), p.target) not in held_out
    ][: args.train]

    for name, split in [("train", train), ("val", val), ("test", test), ("ood", ood)]:
        write_jsonl(split, args.out / f"{name}.jsonl")
        print(f"{name:>5}: {len(split):>6} problems -> {args.out / f'{name}.jsonl'}")


if __name__ == "__main__":
    main()
