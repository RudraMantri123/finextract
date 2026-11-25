"""Qwen3 chat formatting shared by MLX fine-tuning, DPO sampling and the Ollama export.

The local baseline prompted ``qwen3:8b`` through Ollama's ``/api/chat`` with
``think: false``. Ollama renders that request with the qwen3 Modelfile
TEMPLATE, which differs from the Hugging Face ``enable_thinking=False`` chat
template in two ways: the system block starts with an extra newline, and
" /no_think" is appended to the last user turn. :func:`render_prompt`
reproduces Ollama's rendering byte for byte (checked against the live server
with ``scripts/check_prompt_render.py``), so fine-tuning, DPO sampling and
evaluation all see exactly the prompt the evaluated model sees at inference.
"""

from __future__ import annotations

from .prompts import messages, target_json

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def render_prompt(msgs: list[dict], think: bool = False) -> str:
    """Render system/user messages the way Ollama's qwen3 TEMPLATE does (generation prompt included).

    Only the roles used by FinExtract are supported: an optional leading system
    message followed by user/assistant turns ending in a user turn.
    """
    if not msgs or msgs[-1]["role"] != "user":
        raise ValueError("last message must be a user turn")
    system = "\n".join(m["content"] for m in msgs if m["role"] == "system")
    out = []
    if system:
        out.append(f"{IM_START}system\n\n{system}{IM_END}\n")
    turns = [m for m in msgs if m["role"] != "system"]
    last_user = max(i for i, m in enumerate(turns) if m["role"] == "user")
    for i, m in enumerate(turns):
        if m["role"] == "user":
            suffix = (" /think" if think else " /no_think") if i == last_user else ""
            out.append(f"{IM_START}user\n{m['content']}{suffix}{IM_END}\n")
        elif m["role"] == "assistant":
            out.append(f"{IM_START}assistant\n{m['content']}{IM_END}\n")
        else:
            raise ValueError(f"unsupported role {m['role']!r}")
    out.append(f"{IM_START}assistant\n")
    if not think:
        out.append(EMPTY_THINK)
    return "".join(out)


def example_prompt(row: dict) -> str:
    """Inference prompt for one dataset row (system rules + target year + passage)."""
    return render_prompt(messages(row["passage"], row["fiscal_year"]))


def sft_completion(row: dict) -> str:
    """Training target: the canonical JSON answer followed by the end-of-turn token."""
    return target_json(row["target"]) + IM_END


def tokenize_pair(tok, prompt: str, completion: str) -> tuple[list[int], int]:
    """Token ids of ``prompt + completion`` and the prompt length (loss starts there).

    The prompt is tokenized on its own and the completion appended, so the
    prompt/completion boundary is exact; both pieces are plain text (special
    tokens such as ``<|im_end|>`` are recognised by the tokenizer).
    """
    p = tok.encode(prompt, add_special_tokens=False)
    c = tok.encode(completion, add_special_tokens=False)
    return p + c, len(p)
