"""Keep only RL training problems the current policy sometimes solves.

GRPO learns from the spread of rewards within a group. Problems solved by all
k samples, or by none, give zero advantage and waste compute.

    vllm serve checkpoints/sft/merged --served-model-name policy
    export OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=x
    uv run python rl/difficulty_filter.py --model policy --problems 8000 --k 8

Output: data/rl_train.jsonl (with a pass_rate field), plus a histogram.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from countdown.client import sample_many
from countdown.generator import read_jsonl
from countdown.prompts import chat_prompt
from countdown.scoring import score_completion


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/rl_train.jsonl"))
    ap.add_argument("--problems", type=int, default=8000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-pass", type=float, default=0.01)
    ap.add_argument("--max-pass", type=float, default=0.99)
    args = ap.parse_args()

    rows = read_jsonl(args.train)[-args.problems :]  # tail: SFT used the head
    samples = asyncio.run(sample_many(args.model, [chat_prompt(r["nums"], r["target"]) for r in rows], n=args.k))

    hist: Counter[int] = Counter()
    kept = 0
    with args.out.open("w") as f:
        for r, comps in zip(rows, samples):
            passes = sum(score_completion(c, r["nums"], r["target"]).correct for c in comps)
            hist[passes] += 1
            rate = passes / args.k
            if args.min_pass <= rate <= args.max_pass:
                f.write(json.dumps({**r, "pass_rate": rate}) + "\n")
                kept += 1

    print(f"solved-k-of-{args.k} histogram:")
    for p in range(args.k + 1):
        print(f"  {p:>2}/{args.k}: {'#' * (60 * hist[p] // max(len(rows), 1))} {hist[p]}")
    print(f"kept {kept}/{len(rows)} problems -> {args.out}")


if __name__ == "__main__":
    main()
