"""Shared helpers for the GPU scripts (generation with a QLoRA adapter, scoring)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.chatfmt import example_prompt  # noqa: E402
from finextract.metrics import values_equal  # noqa: E402
from finextract.schema import ALL_FIELDS, parse_extraction  # noqa: E402


def load_rows(split: str) -> list[dict]:
    return [json.loads(x) for x in open(ROOT / "data" / "processed" / f"{split}.jsonl", encoding="utf-8")]


def load_model(base: str, adapter: str | None, *, four_bit: bool = True):
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(base)  # adapters do not change the tokenizer
    tok.padding_side = "left"  # batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qcfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        if four_bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        base, quantization_config=qcfg, torch_dtype=dtype, device_map="auto"
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def prompt_text(tok, row: dict) -> str:
    """The exact prompt Ollama renders for the baseline's think=false request (see chatfmt);
    the HF ``enable_thinking=False`` template differs by one newline and the " /no_think" tag."""
    return example_prompt(row)


@torch.no_grad()
def generate(
    model,
    tok,
    prompts: list[str],
    *,
    num_return_sequences: int = 1,
    temperature: float = 0.0,
    max_new_tokens: int = 200,
) -> list[list[str]]:
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    kwargs = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tok.pad_token_id,
        num_return_sequences=num_return_sequences,
    )
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
    else:
        kwargs.update(do_sample=False)
    out = model.generate(**enc, **kwargs)
    texts = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    k = num_return_sequences
    return [texts[i * k : (i + 1) * k] for i in range(len(prompts))]


def field_score(raw: str, gold: dict) -> tuple[float, dict | None]:
    """Fraction of the 9 fields exactly right; -1 for invalid JSON/schema."""
    try:
        pred = parse_extraction(raw).model_dump()
    except Exception:
        return -1.0, None
    return sum(values_equal(pred[f], gold[f]) for f in ALL_FIELDS) / len(ALL_FIELDS), pred
