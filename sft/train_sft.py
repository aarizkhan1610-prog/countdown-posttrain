"""LoRA SFT with TRL.

    uv run python sft/train_sft.py --model Qwen/Qwen2.5-1.5B-Instruct --data data/sft.jsonl

Trains only on assistant tokens. Output: a LoRA adapter plus a merged model in
--out/merged, which you can serve with vLLM and evaluate with Inspect.

Ablation idea: run with --max-examples 500 and 5000 and compare evals.
TRL's argument names move between versions; check the SFTTrainer docs if
something here is rejected.
"""

from __future__ import annotations

import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data/sft.jsonl")
    ap.add_argument("--out", default="checkpoints/sft")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    args = ap.parse_args()

    ds = load_dataset("json", data_files=args.data, split="train").shuffle(seed=0)
    if args.max_examples:
        ds = ds.select(range(min(args.max_examples, len(ds))))
    ds = ds.remove_columns([c for c in ds.column_names if c != "messages"])

    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        max_length=1536,
        assistant_only_loss=True,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="wandb",
        run_name=f"sft-{args.max_examples or 'all'}",
    )
    peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, target_modules="all-linear", task_type="CAUSAL_LM")

    trainer = SFTTrainer(model=args.model, args=config, train_dataset=ds, peft_config=peft_config)
    trainer.train()
    trainer.save_model(args.out)

    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(f"{args.out}/merged")
    trainer.processing_class.save_pretrained(f"{args.out}/merged")
    print(f"saved adapter to {args.out} and merged model to {args.out}/merged")


if __name__ == "__main__":
    main()
