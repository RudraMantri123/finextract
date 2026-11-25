"""Check that chatfmt.render_prompt reproduces Ollama's qwen3 prompt rendering.

For a few train examples, the same request is sent twice to a running Ollama:
once through /api/chat with think=false (how the baseline prompted qwen3), once
through /api/generate with raw=true and the prompt string built by
``render_prompt``. Identical prompt token counts and identical greedy outputs
mean the strings are the same.

    python scripts/check_prompt_render.py --model qwen3:8b --n 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finextract.chatfmt import example_prompt  # noqa: E402
from finextract.prompts import messages  # noqa: E402
from finextract.run_ollama import OLLAMA, load_split  # noqa: E402
from finextract.schema import ollama_json_schema  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    opts = {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 512}
    fmt = ollama_json_schema()
    ok = True
    flush = {"model": args.model, "prompt": "<|im_start|>user\nhi<|im_end|>\n", "raw": True}
    flush |= {"stream": False, "options": {**opts, "num_predict": 1}}

    def generate(prompt: str) -> dict:
        requests.post(f"{OLLAMA}/api/generate", json=flush, timeout=600)
        body = {"model": args.model, "prompt": prompt, "raw": True, "stream": False, "format": fmt}
        body |= {"options": opts, "logprobs": True}
        return requests.post(f"{OLLAMA}/api/generate", json=body, timeout=600).json()

    for row in load_split("train")[: args.n]:
        requests.post(f"{OLLAMA}/api/generate", json=flush, timeout=600)
        chat = requests.post(
            f"{OLLAMA}/api/chat",
            json={
                "model": args.model,
                "messages": messages(row["passage"], row["fiscal_year"]),
                "stream": False,
                "think": False,
                "format": fmt,
                "options": opts,
                "logprobs": True,
            },
            timeout=600,
        ).json()
        prompt = example_prompt(row)
        raw = generate(prompt)
        alt = generate(prompt.replace("system\n\n", "system\n", 1))
        lp_chat, lp_raw, lp_alt = (r["logprobs"][0]["logprob"] for r in (chat, raw, alt))
        same = (
            chat["prompt_eval_count"] == raw["prompt_eval_count"]
            and chat["message"]["content"] == raw["response"]
            and lp_chat == lp_raw
        )
        ok &= same
        print(
            json.dumps(
                {
                    "id": row["id"],
                    "chat_prompt_tokens": chat["prompt_eval_count"],
                    "raw_prompt_tokens": raw["prompt_eval_count"],
                    "same_output": chat["message"]["content"] == raw["response"],
                    "first_logprob_chat": lp_chat,
                    "first_logprob_render": lp_raw,
                    "first_logprob_hf_style_control": lp_alt,
                }
            )
        )
    print("MATCH" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
