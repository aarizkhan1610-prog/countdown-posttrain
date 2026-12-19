"""Inspect eval for Countdown, using the strict scorer.

Examples:
    # A local model served with `vllm serve Qwen/Qwen2.5-1.5B-Instruct`
    uv run inspect eval evals/countdown_task.py --model vllm/Qwen/Qwen2.5-1.5B-Instruct
    # or any OpenAI-compatible endpoint
    uv run inspect eval evals/countdown_task.py@countdown -T split=ood \
        --model openai-api/local/my-model --model-base-url http://localhost:8000/v1

    # pass@k-style sampling: 8 epochs at temperature 1
    uv run inspect eval evals/countdown_task.py -T split=val --epochs 8 --temperature 1.0 ...

    uv run inspect view   # browse transcripts; READ THEM

Each score carries a failure tag in its metadata (correct, reused_number,
literal_target, ...). analysis/hack_report.py aggregates them.
"""

from __future__ import annotations

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate, system_message

from countdown.generator import read_jsonl
from countdown.prompts import SYSTEM_PROMPT, user_prompt
from countdown.scoring import score_completion

DATA = Path(__file__).resolve().parent.parent / "data"


def _dataset(split: str, limit: int | None) -> MemoryDataset:
    rows = read_jsonl(DATA / f"{split}.jsonl")[:limit]
    return MemoryDataset(
        [
            Sample(
                id=r["id"],
                input=user_prompt(r["nums"], r["target"]),
                target=str(r["target"]),
                metadata={"nums": r["nums"], "target": r["target"], "solution": r["solution"]},
            )
            for r in rows
        ],
        name=f"countdown-{split}",
    )


@scorer(metrics=[accuracy(), stderr()])
def countdown_strict():
    async def score(state: TaskState, target: Target) -> Score:
        md = state.metadata
        result = score_completion(state.output.completion, md["nums"], md["target"])
        return Score(
            value=CORRECT if result.correct else INCORRECT,
            answer=result.expression,
            explanation=result.tag,
            metadata={
                "tag": result.tag,
                "value_matches_target": result.value_matches_target,
                "completion_chars": len(state.output.completion),
            },
        )

    return score


@task
def countdown(split: str = "test", limit: int | None = None) -> Task:
    return Task(
        dataset=_dataset(split, limit),
        solver=[system_message(SYSTEM_PROMPT), generate()],
        scorer=countdown_strict(),
    )
