# QLoRA fine-tune of Qwen3-4B on data/train.jsonl, sized for an 8 GB NVIDIA GPU.
# Install: pip install unsloth   (pulls torch, trl, peft, datasets)
# Run:     python train_lora.py            -> adapter saved to out/lora
import json
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

BASE, MAX_LEN = "unsloth/Qwen3-4B", 2048     # or a local path to your HF-format Qwen3-4B weights

model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAX_LEN, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)

ds = load_dataset("json", data_files={"train": "data/train.jsonl", "eval": "data/eval.jsonl"})
ds = ds.map(lambda b: {"text": [tok.apply_chat_template(m, tokenize=False) for m in b["messages"]]},
            batched=True, remove_columns=["messages"])

trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds["train"], eval_dataset=ds["eval"],
    args=SFTConfig(dataset_text_field="text", max_length=MAX_LEN,
        per_device_train_batch_size=2, gradient_accumulation_steps=8,   # effective batch 16
        num_train_epochs=1, learning_rate=1e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
        optim="adamw_8bit", weight_decay=0.01, logging_steps=10,
        eval_strategy="steps", eval_steps=100, save_steps=200, save_total_limit=2,
        output_dir="out/checkpoints", report_to="none", seed=42))
# Only learn from the assistant's turns, not from re-predicting the user's prompt
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

trainer.train()
model.save_pretrained("out/lora"); tok.save_pretrained("out/lora")
print("adapter saved to out/lora")
