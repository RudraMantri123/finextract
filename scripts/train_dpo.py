"""DPO on top of the SFT QLoRA adapter (Qwen3-8B, 4-bit base).

The SFT adapter is loaded twice: "train" (updated by DPO) and "reference"
(frozen), so the DPO reference policy is the SFT model rather than the raw
base model, without holding a second copy of the 8B weights.

    python scripts/train_dpo.py --adapter runs/sft-qwen3-8b --pairs data/dpo/pairs.jsonl \
        --out runs/dpo-qwen3-8b

GPU required; not run on the Mac where the dataset was built.
"""

from __future__ import annotations

import argparse
import json

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

END_OF_TURN = "<|im_end|>\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--pairs", default="data/dpo/pairs.jsonl")
    ap.add_argument("--out", default="runs/dpo-qwen3-8b")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=3072)
    ap.add_argument("--grad-accum", type=int, default=16)
    args = ap.parse_args()

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(x) for x in open(args.pairs, encoding="utf-8")]
    ds = Dataset.from_dict(
        {
            "prompt": [r["prompt"] for r in rows],
            "chosen": [r["chosen"].strip() + END_OF_TURN for r in rows],
            "rejected": [r["rejected"].strip() + END_OF_TURN for r in rows],
        }
    ).train_test_split(test_size=0.05, seed=13)

    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
        torch_dtype=dtype,
        device_map="auto",
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.adapter, adapter_name="train", is_trainable=True)
    model.load_adapter(args.adapter, adapter_name="reference")

    cfg = DPOConfig(
        output_dir=args.out,
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        model_adapter_name="train",
        ref_adapter_name="reference",
        bf16=bf16,
        fp16=not bf16,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        seed=13,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        processing_class=tok,
    )
    trainer.train()
    model.save_pretrained(args.out, selected_adapters=["train"])
    tok.save_pretrained(args.out)
    print(f"saved DPO adapter to {args.out}/train")


if __name__ == "__main__":
    main()
