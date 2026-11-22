"""Supervised fine-tuning of Qwen3-8B with 4-bit QLoRA on the FinExtract train split.

Runs on a single CUDA GPU (Colab/Kaggle T4 16 GB or A100). Not run on the Mac
where the dataset was built; see README "Fine-tuning" for the exact commands.

    pip install -r requirements-train.txt
    python scripts/train_sft_qlora.py --out runs/sft-qwen3-8b

Each example becomes a chat: system prompt + user (target fiscal year +
passage) -> assistant (canonical JSON target). Loss is computed on the
assistant completion only. Qwen3's thinking mode is disabled in the template,
matching how the model is prompted at inference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.prompts import messages, target_json  # noqa: E402

END_OF_TURN = "<|im_end|>"  # Qwen chat format


def load_rows(split: str) -> list[dict]:
    return [json.loads(x) for x in open(ROOT / "data" / "processed" / f"{split}.jsonl", encoding="utf-8")]


def to_prompt_completion(rows: list[dict], tok) -> Dataset:
    prompts, completions = [], []
    for r in rows:
        prompt = tok.apply_chat_template(
            messages(r["passage"], r["fiscal_year"]),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(prompt)
        completions.append(target_json(r["target"]) + END_OF_TURN + "\n")
    return Dataset.from_dict({"prompt": prompts, "completion": completions})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", default="runs/sft-qwen3-8b")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=3072)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N train examples")
    args = ap.parse_args()

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()  # A100 yes, T4 no
    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_rows = load_rows("train")[: args.limit]
    val_rows = load_rows("val")[: 50 if args.limit else None]
    train_ds = to_prompt_completion(train_rows, tok)
    val_ds = to_prompt_completion(val_rows, tok)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        ),
        torch_dtype=compute_dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        completion_only_loss=True,
        bf16=bf16,
        fp16=not bf16,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        seed=13,
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.out)  # LoRA adapter + tokenizer
    tok.save_pretrained(args.out)
    print(f"saved adapter to {args.out}")


if __name__ == "__main__":
    main()
