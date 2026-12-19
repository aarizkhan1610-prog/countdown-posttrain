"""Build an SFT dataset by rejection sampling from a stronger "teacher" model.

For each training problem, sample N solutions from the teacher, keep only those
the STRICT scorer accepts, and keep at most `--keep-per-problem` of them
(shortest first, to discourage rambling).

    export OPENAI_BASE_URL=...  OPENAI_API_KEY=...
    uv run python sft/rejection_sample.py --teacher <model> --problems 4000 --n 8

Output: data/sft.jsonl with chat-format rows {"messages": [...]}.
Also prints the teacher's acceptance rate and failure-tag counts, which is
your first piece of error analysis.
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
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/sft.jsonl"))
    ap.add_argument("--problems", type=int, default=4000)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--keep-per-problem", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()

    rows = read_jsonl(args.train)[: args.problems]
    prompts = [chat_prompt(r["nums"], r["target"]) for r in rows]
    samples = asyncio.run(
        sample_many(args.teacher, prompts, n=args.n, temperature=args.temperature, max_tokens=args.max_tokens)
    )

    tags: Counter[str] = Counter()
    kept = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row, prompt, completions in zip(rows, prompts, samples):
            good = []
            for c in completions:
                res = score_completion(c, row["nums"], row["target"])
                tags[res.tag] += 1
                if res.correct:
                    good.append(c)
            for c in sorted(set(good), key=len)[: args.keep_per_problem]:
                f.write(json.dumps({"id": row["id"], "messages": prompt + [{"role": "assistant", "content": c}]}) + "\n")
                kept += 1

    total = sum(tags.values())
    print(f"teacher acceptance: {tags['correct'] / max(total, 1):.1%} of {total} samples")
    for tag, count in tags.most_common():
        print(f"  {tag:<18} {count}")
    print(f"wrote {kept} SFT examples -> {args.out}")


if __name__ == "__main__":
    main()
