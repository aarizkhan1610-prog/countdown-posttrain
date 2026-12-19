# countdown-posttrain

A small, end-to-end post-training project that covers the full work loop:
**define the target → build evals → curate SFT data → design an RL environment →
train with GRPO → catch reward hacking → analyse and write up.**

The task is Countdown: given numbers like `[25, 3, 7, 50]` and a target like `168`,
write an arithmetic expression that hits the target using each number at most once.
It is fully verifiable, cheap to generate, and easy to reward-hack, which is the point.

## Layout

```
src/countdown/     generator, strict scorer, rewards (v1 naive / v2 strict), prompts
scripts/           make_data.py: train / val / test / ood splits
evals/             Inspect task using the strict scorer, with failure tags
sft/               rejection_sample.py (teacher -> verified SFT data), train_sft.py (LoRA)
rl/                difficulty_filter.py, train_grpo.py (switchable reward + strict-eval callback)
analysis/          hack_report.py: correct vs "naive reward would have paid" over training
tests/             unit tests for the scorer, rewards and generator (run in CI, CPU only)
WRITEUP.md         template for your results
```

## Quickstart

```bash
uv sync --extra dev --extra eval        # CPU: data, evals, tests
uv run pytest -q
uv run python scripts/make_data.py      # writes data/*.jsonl
```

On a GPU box (one 24–48 GB card is enough for a 1.5B model with LoRA):

```bash
uv sync --extra train --extra eval
```

## The loop, phase by phase

| Phase | Do this | Command |
|---|---|---|
| 0. Data | Generate splits; note the OOD split is harder | `python scripts/make_data.py` |
| 1. Baseline | Serve the base model, run the eval, read 50 failures, tag them | `vllm serve Qwen/Qwen2.5-1.5B-Instruct` then `inspect eval evals/countdown_task.py --model vllm/...` and `inspect view` |
| 1b. pass@k | Is there signal for RL? | add `--epochs 8 --temperature 1.0` |
| 2. SFT | Rejection-sample a teacher, keep only strictly correct, LoRA SFT | `python sft/rejection_sample.py --teacher <model>` then `python sft/train_sft.py` |
| 3. Filter | Keep problems the SFT model solves sometimes, not always or never | `python rl/difficulty_filter.py --model policy` |
| 4. RL (flawed) | GRPO with the **naive** reward on purpose | `python rl/train_grpo.py --reward v1` |
| 5. Catch it | Compare training reward vs `strict_val/accuracy`; read samples | `python analysis/hack_report.py checkpoints/grpo-v1/samples/` |
| 5b. Fix it | Retrain from the same SFT checkpoint with the strict reward | `python rl/train_grpo.py --reward v2` |
| 6. Analyse | Full eval suite on every checkpoint (test, ood, plus regression evals) | `inspect eval ... -T split=ood` and `inspect eval inspect_evals/gsm8k ...` |

### What the naive reward misses

`reward_v1_naive` only checks that the answer evaluates to the target. It pays for:

- `50 * 3 + 7 * 3 - 3` (reuses numbers)
- `50 * 3 + 18` (invents a number)
- `168` (just writes the target)

The strict scorer tags each of these, so `hack_report.py` can show them appearing over training.

## Ablations worth running

- SFT data size: `--max-examples 500` vs `5000`
- RL from base vs from SFT (an "R1-Zero"-style comparison)
- KL: `--beta 0` vs `0.01` vs `0.05`
- Group size: `--num-generations 4` vs `16`
- Reward shaping: `--reward v2+format`

## Notes

- TRL argument names change between versions. If a config field is rejected, check the current
  `SFTTrainer` / `GRPOTrainer` docs and adjust; the reward functions themselves follow the
  standard `fn(completions, **kwargs)` signature.
- Prefer Tinker if you don't want to manage GPUs: the scorer and rewards in `src/countdown`
  plug into its RL recipes with little change.
- Everything in `src/countdown` is pure Python with no dependencies, and is tested in CI.
