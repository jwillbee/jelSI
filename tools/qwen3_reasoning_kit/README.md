# Qwen3-4B reasoning fine-tune kit (llama.cpp, 8 GB NVIDIA)

## What's in here
- `data/gsm8k/`: GSM8K, 7,473 grade-school math word problems with step-by-step solutions (MIT license, OpenAI; see `data/gsm8k/LICENSE`)
- `data/seed_reasoning.jsonl`: 16 handwritten examples covering logic, reading comprehension, instruction following, log triage, and saying "I don't know". Edit them in `data/make_seed.py`.
- `data/corrections.jsonl`: your logged fixes (empty to start)
- `data/train.jsonl` / `data/eval.jsonl`: the built training set, already in Qwen3 chat format (`<think>` reasoning, then the answer)

## Run it
```
pip install unsloth
python train_lora.py        # ~1 epoch over ~7.5k examples; roughly 1-2 h on an 8 GB card
python export_gguf.py       # set LLAMA_CPP path at the top first
llama-cli -m out/qwen3-4b-reasoning-Q4_K_M.gguf --jinja --temp 0.6 --top-p 0.95 --top-k 20 -cnv
```
Those sampling values are Qwen's recommended settings for thinking mode.

## Fixing what it gets wrong
```
python add_correction.py    # paste the prompt, the right reasoning, the right answer
python build_dataset.py     # corrections are weighted 5x
python train_lora.py && python export_gguf.py
```
After about 20 corrections, retraining gives a noticeable difference. A single correction won't do much.

## Knobs
- `build_dataset.py`: `GSM_LIMIT=2000` for a quick test run; `SEED_REPEAT` and `CORR_REPEAT` set the weights.
- `train_lora.py`: if you run out of VRAM, set `per_device_train_batch_size=1` and `gradient_accumulation_steps=16`, or `MAX_LEN=1024`.
- Watch `eval_loss` in the log. If it starts rising while the training loss keeps falling, the model is overfitting, so stop or lower the learning rate.
