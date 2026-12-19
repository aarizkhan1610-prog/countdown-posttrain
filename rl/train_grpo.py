"""GRPO with TRL, with a switchable reward so you can catch reward hacking.

    # Phase 4/5: train with the flawed reward first
    uv run python rl/train_grpo.py --model checkpoints/sft/merged --reward v1 --run-name grpo-v1
    # then fix it and retrain from the same SFT checkpoint
    uv run python rl/train_grpo.py --model checkpoints/sft/merged --reward v2 --run-name grpo-v2

What to watch in W&B:
  * rewards/<fn>/mean      training reward
  * kl                     drift from the reference model
  * completions/mean_length  sudden growth = rambling or padding
  * frac_reward_zero_std   groups with no learning signal
  * strict_val/accuracy    logged by StrictEvalCallback below. If training
                           reward keeps rising while this does not, the
                           model is gaming the reward. Go read samples.

TRL's argument names move between versions; check the GRPOTrainer docs if
something here is rejected.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from countdown.generator import read_jsonl
from countdown.prompts import chat_prompt
from countdown.rewards import REWARDS
from countdown.scoring import score_completion


def to_dataset(path: str, limit: int | None = None) -> Dataset:
    rows = read_jsonl(Path(path))[:limit]
    return Dataset.from_list(
        [{"prompt": chat_prompt(r["nums"], r["target"]), "nums": r["nums"], "target": r["target"]} for r in rows]
    )


class StrictEvalCallback(TrainerCallback):
    """Every `every` steps, greedy-decode a val subset and score it strictly.

    Deliberately simple (plain HF generate). It also dumps samples so you can
    read what the model is actually doing.
    """

    def __init__(self, trainer_ref: dict, val: list[dict], every: int, out_dir: Path):
        self.ref, self.val, self.every, self.out_dir = trainer_ref, val, every, out_dir

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 0 or state.global_step % self.every:
            return
        trainer = self.ref["trainer"]
        tok, model = trainer.processing_class, trainer.model
        tags: Counter[str] = Counter()
        dump = []
        model.eval()
        for r in self.val:
            ids = tok.apply_chat_template(
                chat_prompt(r["nums"], r["target"]), add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)
            out = model.generate(ids, max_new_tokens=512, do_sample=False)
            text = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
            res = score_completion(text, r["nums"], r["target"])
            tags[res.tag] += 1
            dump.append({"id": r["id"], "tag": res.tag, "completion": text})
        model.train()
        n = len(self.val)
        metrics = {"strict_val/accuracy": tags["correct"] / n}
        metrics.update({f"strict_val/tag_{t}": c / n for t, c in tags.items()})
        trainer.log(metrics)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with (self.out_dir / f"samples_step{state.global_step:06d}.jsonl").open("w") as f:
            for d in dump:
                f.write(json.dumps(d) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/sft/merged")
    ap.add_argument("--train", default="data/rl_train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--reward", default="v1", choices=list(REWARDS))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.01, help="KL coefficient; try 0 as an ablation")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--no-vllm", action="store_true")
    args = ap.parse_args()

    run_name = args.run_name or f"grpo-{args.reward}"
    out_dir = Path("checkpoints") / run_name

    config = GRPOConfig(
        output_dir=str(out_dir),
        run_name=run_name,
        learning_rate=args.lr,
        beta=args.beta,
        num_generations=args.num_generations,
        per_device_train_batch_size=args.num_generations,  # one prompt-group per device step
        gradient_accumulation_steps=4,
        max_prompt_length=256,
        max_completion_length=768,
        temperature=1.0,
        max_steps=args.max_steps,
        bf16=True,
        logging_steps=5,
        save_steps=100,
        log_completions=True,
        report_to="wandb",
        use_vllm=not args.no_vllm,
        vllm_mode="colocate",
        reward_weights=[1.0, 0.1] if "+format" in args.reward else None,
    )
    peft_config = LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM")

    ref: dict = {}
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=REWARDS[args.reward],
        args=config,
        train_dataset=to_dataset(args.train),
        peft_config=peft_config,
        callbacks=[StrictEvalCallback(ref, read_jsonl(Path(args.val))[: args.eval_n], args.eval_every, out_dir / "samples")],
    )
    ref["trainer"] = trainer
    trainer.train()
    trainer.save_model(str(out_dir / "final"))


if __name__ == "__main__":
    main()
