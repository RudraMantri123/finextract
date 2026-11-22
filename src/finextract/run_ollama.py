"""Run a local Ollama model over a FinExtract split and save per-example outputs.

    python -m finextract.run_ollama --model llama3.2:latest --n 250
    python -m finextract.run_ollama --model qwen3:8b --n 50 --temperature 0.7 --seed 1 --tag t07-s1

Per example: one chat call with the JSON schema as Ollama ``format``
(constrained decoding), Pydantic validation, and ONE re-prompt carrying the
validation error if the first answer is invalid; if that also fails the
example is recorded as invalid (scored as all-null) and the run continues.
Results are appended to ``results/runs/<tag>.jsonl`` (resumable).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import threading
import time
from pathlib import Path

import requests
from pydantic import ValidationError

from .prompts import messages, retry_message
from .schema import ollama_json_schema, parse_extraction

ROOT = Path(__file__).resolve().parents[2]
OLLAMA = "http://localhost:11434"
SUBSET_SEED = 7


def load_split(name: str) -> list[dict]:
    path = ROOT / "data" / "processed" / f"{name}.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def eval_subset(split: str, n: int, seed: int = SUBSET_SEED) -> list[dict]:
    """Deterministic subset, stratified by variant, sorted by id.

    The first 50 of the n=250 subset are the fixed temperature-study subset
    (the subset is built so any prefix keeps the variant mix roughly even).
    """
    rows = sorted(load_split(split), key=lambda r: r["id"])
    rng = random.Random(seed)
    by_var: dict[str, list[dict]] = {}
    for r in rows:
        by_var.setdefault(r["variant"], []).append(r)
    for v in by_var.values():
        rng.shuffle(v)
    total = len(rows)
    quota = {k: max(1, round(n * len(v) / total)) for k, v in by_var.items()}
    pools = {k: v[: quota[k]] for k, v in by_var.items()}
    # interleave so every prefix is roughly stratified
    out: list[dict] = []
    while any(pools.values()) and len(out) < n:
        for k in sorted(pools):
            if pools[k] and len(out) < n:
                out.append(pools[k].pop(0))
    return out


class MemSampler(threading.Thread):
    """Peak resident memory (RSS, KB) summed over ollama processes."""

    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_kb = 0
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                out = subprocess.run(
                    ["ps", "-axo", "rss=,comm="], capture_output=True, text=True, timeout=5
                ).stdout
                kb = sum(
                    int(ln.split()[0])
                    for ln in out.splitlines()
                    if "ollama" in ln.lower() and ln.split()[0].isdigit()
                )
                self.peak_kb = max(self.peak_kb, kb)
            except Exception:
                pass
            self._halt.wait(self.interval)

    def stop(self) -> None:
        self._halt.set()


def chat(model: str, msgs: list[dict], options: dict, fmt, think: bool | None) -> dict:
    body = {"model": model, "messages": msgs, "stream": True, "options": options, "keep_alive": "30m"}
    if fmt is not None:
        body["format"] = fmt
    if think is not None:
        body["think"] = think
    t0 = time.perf_counter()
    ttft = None
    content = []
    final: dict = {}
    with requests.post(f"{OLLAMA}/api/chat", json=body, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            piece = chunk.get("message", {}).get("content", "")
            if piece and ttft is None:
                ttft = time.perf_counter() - t0
            content.append(piece)
            if chunk.get("done"):
                final = chunk
    return {
        "content": "".join(content),
        "ttft_s": ttft,
        "wall_s": time.perf_counter() - t0,
        "eval_count": final.get("eval_count"),
        "eval_duration_ns": final.get("eval_duration"),
        "prompt_eval_count": final.get("prompt_eval_count"),
        "prompt_eval_duration_ns": final.get("prompt_eval_duration"),
        "load_duration_ns": final.get("load_duration"),
    }


def extract_one(model: str, ex: dict, options: dict, fmt, think) -> dict:
    msgs = messages(ex["passage"], ex["fiscal_year"])
    first = chat(model, msgs, options, fmt, think)
    attempts = [first]
    pred, err = None, None
    try:
        pred = parse_extraction(first["content"]).model_dump()
    except (ValidationError, ValueError) as exc:
        err = str(exc)
    valid_first = pred is not None
    if pred is None:  # one re-prompt with the validation error
        msgs2 = msgs + [{"role": "assistant", "content": first["content"]}, retry_message(err)]
        second = chat(model, msgs2, options, fmt, think)
        attempts.append(second)
        try:
            pred = parse_extraction(second["content"]).model_dump()
            err = None
        except (ValidationError, ValueError) as exc:
            err = str(exc)
    timing = dict(first)
    timing.pop("content")
    timing["wall_s"] = sum(a["wall_s"] for a in attempts)
    return {
        "id": ex["id"],
        "variant": ex["variant"],
        "raw": [a["content"] for a in attempts],
        "valid_first": valid_first,
        "valid_final": pred is not None,
        "error": err,
        "pred": pred,
        "gold": ex["target"],
        "timing": timing,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--format", choices=["schema", "json", "none"], default="schema")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)

    tag = args.tag or args.model.replace(":", "_").replace("/", "_")
    out = ROOT / "results" / "runs" / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open()}
    fmt = {"schema": ollama_json_schema(), "json": "json", "none": None}[args.format]
    think = False if "qwen3" in args.model else None  # no hidden reasoning tokens
    options = {
        "temperature": args.temperature,
        "seed": args.seed,
        "num_ctx": args.num_ctx,
        "num_predict": 512,
    }
    examples = [e for e in eval_subset(args.split, args.n) if e["id"] not in done]

    # unload other models so memory numbers and timings are for this model alone
    for m in requests.get(f"{OLLAMA}/api/ps", timeout=10).json().get("models", []):
        if m.get("model") != args.model:
            requests.post(f"{OLLAMA}/api/generate", json={"model": m["model"], "keep_alive": 0}, timeout=60)
    # warm-up so model load time is not charged to the first example
    chat(args.model, [{"role": "user", "content": "Say OK."}], {**options, "num_predict": 4}, None, think)
    sampler = MemSampler()
    sampler.start()
    t0 = time.time()
    with out.open("a", encoding="utf-8") as fh:
        for i, ex in enumerate(examples, 1):
            rec = extract_one(args.model, ex, options, fmt, think)
            rec.update(model=args.model, temperature=args.temperature, seed=args.seed, format=args.format)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"[{tag}] {i}/{len(examples)} {time.time() - t0:.0f}s", flush=True)
    sampler.stop()
    ps = requests.get(f"{OLLAMA}/api/ps", timeout=10).json()
    meta = {
        "tag": tag,
        "model": args.model,
        "n": args.n,
        "temperature": args.temperature,
        "seed": args.seed,
        "format": args.format,
        "num_ctx": args.num_ctx,
        "peak_ollama_rss_mb": round(sampler.peak_kb / 1024, 1),
        "api_ps": [
            m for m in ps.get("models", []) if m.get("name") == args.model or m.get("model") == args.model
        ],
        "wall_clock_s": round(time.time() - t0, 1),
    }
    meta_path = out.with_suffix(".meta.json")
    if meta_path.exists() and not examples:
        return
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
