"""Convert saved PEFT LoRA adapter (./outputs/qwen3_4b_lora) into standalone ./outputs/adapter.gguf.

Uses official llama.cpp `convert_lora_to_gguf.py` so the resulting `adapter.gguf` can be dynamically
mounted onto Qwen3-4B-Q4_K_M.gguf in jelSI (`--lora adapter.gguf`) without merging weights.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLAMA_CONVERT_URL = (
    "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_lora_to_gguf.py"
)


def _ensure_converter_script(target: Path) -> Path:
    if target.exists() and target.stat().st_size > 2000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading official llama.cpp convert_lora_to_gguf.py -> {target}")
    req = urllib.request.Request(LLAMA_CONVERT_URL, headers={"User-Agent": "jelSI/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        target.write_bytes(resp.read())
    return target


def main() -> None:
    p = argparse.ArgumentParser(description="Convert PEFT Qwen3-4B LoRA adapter to GGUF")
    p.add_argument("--adapter-dir", default=str(ROOT / "outputs" / "qwen3_4b_lora"))
    p.add_argument("--outfile", default=str(ROOT / "outputs" / "adapter.gguf"))
    p.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"])
    p.add_argument("--base-model", default="Qwen/Qwen3-4B", help="HF base model ID or local path for vocab/config")
    p.add_argument("--llama-cpp-dir", default="", help="Optional existing local llama.cpp checkout")
    args = p.parse_args()

    adapter_dir = Path(args.adapter_dir)
    outfile = Path(args.outfile)
    if not (adapter_dir / "adapter_config.json").exists():
        sys.exit(
            f"[ERROR] No PEFT adapter found at {adapter_dir} (missing adapter_config.json).\n"
            "Run train_qwen3_lora.py first on a CUDA GPU machine."
        )

    if args.llama_cpp_dir:
        converter = Path(args.llama_cpp_dir) / "convert_lora_to_gguf.py"
    else:
        converter = _ensure_converter_script(ROOT / "vendor" / "convert_lora_to_gguf.py")

    outfile.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(converter),
        str(adapter_dir),
        "--outfile",
        str(outfile),
        "--outtype",
        args.outtype,
        "--base-model-id",
        args.base_model,
    ]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        sys.exit(res.returncode)
    print(f"[OK] Standalone GGUF LoRA saved to: {outfile} ({outfile.stat().st_size / (1024 * 1024):.1f} MB)")
    print(
        "To mount dynamically in jelSI without merging:\n"
        f"  Copy {outfile} -> C:\\Users\\<you>\\AppData\\Local\\jelSI\\data\\adapters\\qwen3_4b_grounded.gguf\n"
        "  Then select it in jelSI -> Models & Lab -> Active LoRA Adapter."
    )


if __name__ == "__main__":
    main()
