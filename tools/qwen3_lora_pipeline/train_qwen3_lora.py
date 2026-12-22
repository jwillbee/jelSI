"""QLoRA Fine-Tuning Script for Qwen3-4B using Unsloth (grounded extraction + abstention).

Configuration:
  - Base Model:     unsloth/Qwen3-4B-unsloth-bnb-4bit
  - QLoRA:          r=16, lora_alpha=16, adamw_8bit, max_seq_length=2048
  - Loss Masking:   train_on_responses_only masked to "<|im_start|>assistant\\n"
  - Output Adapter: ./outputs/qwen3_4b_lora (PEFT format, ready for convert_adapter_to_gguf.py)

Hardware Requirement:
  - NVIDIA CUDA GPU (>= 8 GB VRAM, e.g., RTX 3060/4060 or free Google Colab T4).
  - Unsloth + bitsandbytes 4-bit quantization require CUDA and cannot run on AMD integrated Vulkan GPUs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _preflight_check() -> None:
    try:
        import torch
    except ImportError:
        sys.exit(
            "[ERROR] PyTorch is not installed in this Python environment.\n"
            "On an NVIDIA CUDA machine (or Google Colab T4), install dependencies with:\n"
            "  pip install unsloth trl datasets peft bitsandbytes accelerate"
        )
    if not torch.cuda.is_available():
        sys.exit(
            "[ERROR] No NVIDIA CUDA GPU detected (torch.cuda.is_available() == False).\n"
            "Unsloth 4-bit QLoRA (bitsandbytes + adamw_8bit) requires an NVIDIA CUDA GPU.\n"
            "Tip: Upload this folder (data/train.jsonl, data/val.jsonl, train_qwen3_lora.py, "
            "convert_adapter_to_gguf.py) to a free Google Colab T4 GPU runtime, run training (~10-15 min), "
            "convert to adapter.gguf, and copy adapter.gguf into C:\\Users\\<you>\\AppData\\Local\\jelSI\\data\\adapters\\."
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QLoRA fine-tuning for Qwen3-4B with Unsloth")
    p.add_argument("--model", default="unsloth/Qwen3-4B-unsloth-bnb-4bit")
    p.add_argument("--train-file", default=str(ROOT / "data" / "train.jsonl"))
    p.add_argument("--val-file", default=str(ROOT / "data" / "val.jsonl"))
    p.add_argument("--output-dir", default=str(ROOT / "outputs" / "qwen3_4b_lora"))
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _preflight_check()

    import unsloth  # noqa: F401 — must be imported before trl/transformers/peft on T4
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    train_path = Path(args.train_file)
    val_path = Path(args.val_file)
    out_dir = Path(args.output_dir)
    if not train_path.exists():
        sys.exit(f"[ERROR] Training dataset not found: {train_path} (run generate_dataset.py first)")

    print(f"[1/5] Loading 4-bit Qwen3-4B base model: {args.model}")
    use_bf16 = torch.cuda.is_bf16_supported()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        load_in_4bit=True,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")

    print("[2/5] Attaching QLoRA adapters (r=16, lora_alpha=16)")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
    )

    print(f"[3/5] Loading dataset: {train_path.name} / {val_path.name}")
    data_files = {"train": str(train_path)}
    if val_path.exists():
        data_files["validation"] = str(val_path)
    ds = load_dataset("json", data_files=data_files)

    def _format_chat(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    ds = ds.map(_format_chat, batched=True, remove_columns=["messages"])

    print("[4/5] Configuring SFTTrainer with response-only loss masking (<|im_start|>assistant\\n)")
    import inspect
    use_bf16 = torch.cuda.is_bf16_supported()
    sft_cfg_params = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs = dict(
        output_dir=str(out_dir / "_checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=10,
        eval_strategy="epoch" if "validation" in ds else "no",
        save_strategy="epoch",
        seed=args.seed,
        report_to="none",
        dataset_text_field="text",
        packing=False,
    )
    if "max_length" in sft_cfg_params:
        sft_kwargs["max_length"] = args.max_seq_length
    elif "max_seq_length" in sft_cfg_params:
        sft_kwargs["max_seq_length"] = args.max_seq_length
    sft_kwargs = {k: v for k, v in sft_kwargs.items() if k in sft_cfg_params}

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    tok_kw = {"processing_class": tokenizer} if "processing_class" in trainer_params else {"tokenizer": tokenizer}
    trainer = SFTTrainer(
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        args=SFTConfig(**sft_kwargs),
        **tok_kw,
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    print("[5/5] Training QLoRA adapter...")
    stats = trainer.train()
    print(f"Training complete: train_loss={stats.training_loss:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"[OK] Saved PEFT LoRA adapter to: {out_dir}")


if __name__ == "__main__":
    main()
