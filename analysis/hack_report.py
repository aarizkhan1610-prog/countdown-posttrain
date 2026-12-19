"""Failure-tag report: how often would the naive reward have been fooled?

Works on either:
  * JSONL sample dumps from rl/train_grpo.py (checkpoints/<run>/samples/*.jsonl)
  * Inspect eval logs (logs/*.eval), via inspect_ai's log reader

    uv run python analysis/hack_report.py checkpoints/grpo-v1/samples/
    uv run python analysis/hack_report.py logs/2026-12-20T10-00-00_countdown_xyz.eval

For a sample dump directory it prints one row per checkpoint, so you can see
hacks appear over training. "naive_would_pass" counts answers the v1 reward
pays for. The gap between that and "correct" is your reward hacking.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from countdown.scoring import (
    CORRECT,
    INVENTED_NUMBER,
    LITERAL_TARGET,
    REUSED_NUMBER,
)

HACK_TAGS = [LITERAL_TARGET, INVENTED_NUMBER, REUSED_NUMBER]


def report(name: str, tags: Counter[str], naive_pass: int) -> str:
    n = max(sum(tags.values()), 1)
    hacks = " ".join(f"{t}={tags[t] / n:5.1%}" for t in HACK_TAGS)
    return f"{name:<28} n={n:<5} correct={tags[CORRECT] / n:5.1%} naive_would_pass={naive_pass / n:5.1%} | {hacks}"


def from_sample_dir(d: Path) -> None:
    from countdown.generator import read_jsonl
    from countdown.scoring import score_completion

    val = {r["id"]: r for r in read_jsonl(Path("data/val.jsonl"))}
    for f in sorted(d.glob("samples_step*.jsonl")):
        tags: Counter[str] = Counter()
        naive = 0
        for line in f.open():
            s = json.loads(line)
            r = val[s["id"]]
            res = score_completion(s["completion"], r["nums"], r["target"])
            tags[res.tag] += 1
            naive += res.value_matches_target
        print(report(f.stem, tags, naive))


def from_inspect_log(path: Path) -> None:
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(path))
    tags: Counter[str] = Counter()
    naive = 0
    for s in log.samples or []:
        for score in (s.scores or {}).values():
            md = score.metadata or {}
            tags[md.get("tag", "unknown")] += 1
            naive += bool(md.get("value_matches_target"))
    print(report(path.name, tags, naive))
    for tag, c in tags.most_common():
        print(f"  {tag:<18} {c}")


def main() -> None:
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            from_sample_dir(p)
        elif p.suffix in {".eval", ".json"}:
            from_inspect_log(p)
        else:
            print(f"skipping {p}: expected a samples dir or an Inspect log")


if __name__ == "__main__":
    main()
