"""Export an MLX model (+ optional LoRA adapter) to Ollama through llama.cpp's GGUF path.

    python scripts/export_ollama.py --name finextract-qwen3-8b-ctrl   # base, no adapter (control)
    python scripts/export_ollama.py --name finextract-qwen3-8b-sft --adapter runs/mlx-sft/best
    python scripts/export_ollama.py --name finextract-qwen3-8b-dpo --adapter runs/mlx-dpo/best

Every variant goes through exactly the same steps, so the only difference
between the Ollama models is the adapter:

1. load the 4-bit MLX base (+ adapter), fuse LoRA into the weights and
   dequantize to bf16 (``mlx_lm`` fuse semantics; the control uses the same
   code with no adapter) -> Hugging Face-layout safetensors;
2. ``convert_hf_to_gguf.py --outtype bf16`` (llama.cpp, checked out at the
   commit of the installed ``llama-quantize``);
3. ``llama-quantize ... Q4_K_M`` (the quantisation of the ``qwen3:8b`` baseline);
4. ``ollama create`` with a Modelfile whose TEMPLATE and PARAMETERs are copied
   verbatim from ``ollama show qwen3:8b --modelfile``, so prompt rendering
   (incl. think=false handling) and default options match the baseline.

The Ollama model name must contain "qwen3" so ``run_ollama.py`` sends think=false.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".tools"
CONVERT = TOOLS / "llama.cpp" / "convert_hf_to_gguf.py"
CONVERT_PY = TOOLS / "venv-gguf" / "bin" / "python"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)


def modelfile_parts(text: str) -> tuple[str, list[str]]:
    """TEMPLATE block and PARAMETER lines of an ``ollama show --modelfile`` dump."""
    m = re.search(r'^TEMPLATE """(.*?)"""', text, re.S | re.M)
    if not m:
        raise ValueError("no TEMPLATE in modelfile")
    params = [ln.strip() for ln in text.splitlines() if ln.startswith("PARAMETER ")]
    return m.group(1), params


def build_modelfile(gguf: Path, template: str, params: list[str]) -> str:
    if '"""' in template:
        raise ValueError("template contains a triple quote")
    lines = [f"FROM {gguf}", f'TEMPLATE """{template}"""', *params]
    return "\n".join(lines) + "\n"


def fuse_dequantize(model_path: str, adapter: str | None, out: Path) -> None:
    from mlx.utils import tree_unflatten
    from mlx_lm.utils import dequantize_model, load, save

    model, tok, config = load(model_path, adapter_path=adapter, return_config=True)
    fused = [(n, m.fuse(dequantize=True)) for n, m in model.named_modules() if hasattr(m, "fuse")]
    if adapter and not fused:
        raise RuntimeError("adapter given but no LoRA layers were fused")
    if fused:
        model.update_modules(tree_unflatten(fused))
    model = dequantize_model(model)
    config.pop("quantization", None)
    config.pop("quantization_config", None)
    save(out, model_path, model, tok, config, donate_model=False)
    # The tokenizer is unchanged by fine-tuning. mlx-lm re-serialises it with transformers 5, whose
    # tokenizer_config.json (extra_special_tokens as a list) the converter's transformers 4.57 cannot
    # read, so the base checkpoint's original tokenizer files are copied over the re-serialised ones.
    for name in TOKENIZER_FILES:
        src = Path(model_path) / name
        if src.exists():
            shutil.copy(src, out / name)


def run(cmd: list[str], log) -> None:
    log.write("$ " + " ".join(map(str, cmd)) + "\n")
    log.flush()
    subprocess.run([str(c) for c in cmd], check=True, stdout=log, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Ollama model name (must contain 'qwen3')")
    ap.add_argument("--model", default=str(ROOT / "runs" / "models" / "Qwen3-8B-4bit"))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--template-from", default="qwen3:8b")
    ap.add_argument("--keep-intermediate", action="store_true", help="keep bf16 safetensors and GGUF")
    args = ap.parse_args()
    if "qwen3" not in args.name:
        raise SystemExit("name must contain 'qwen3' (run_ollama.py keys think=false on it)")

    work = ROOT / "runs" / "export" / args.name
    work.mkdir(parents=True, exist_ok=True)
    hf_dir, bf16, q = work / "hf-bf16", work / "model-bf16.gguf", work / f"model-{args.quant}.gguf"
    log = (work / "export.log").open("a", encoding="utf-8")
    times = {}

    t = time.time()
    if not (hf_dir / "config.json").exists():
        fuse_dequantize(args.model, args.adapter, hf_dir)
    times["fuse_dequantize_s"] = round(time.time() - t, 1)

    t = time.time()
    if not bf16.exists() and not q.exists():
        run([CONVERT_PY, CONVERT, hf_dir, "--outfile", bf16, "--outtype", "bf16"], log)
    times["convert_s"] = round(time.time() - t, 1)

    t = time.time()
    if not q.exists():
        run([shutil.which("llama-quantize"), bf16, q, args.quant], log)
    times["quantize_s"] = round(time.time() - t, 1)

    shown = subprocess.run(
        ["ollama", "show", args.template_from, "--modelfile"], check=True, capture_output=True, text=True
    ).stdout
    template, params = modelfile_parts(shown)
    mf = work / "Modelfile"
    mf.write_text(build_modelfile(q, template, params), encoding="utf-8")
    t = time.time()
    run(["ollama", "create", args.name, "-f", mf], log)
    times["ollama_create_s"] = round(time.time() - t, 1)

    if not args.keep_intermediate:
        shutil.rmtree(hf_dir, ignore_errors=True)
        bf16.unlink(missing_ok=True)
    info = {
        "name": args.name,
        "adapter": args.adapter,
        "base": args.model,
        "quant": args.quant,
        "gguf": str(q),
        "gguf_bytes": q.stat().st_size,
        "template_from": args.template_from,
        "parameters": params,
        **times,
    }
    (work / "export.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    sys.exit(main())
