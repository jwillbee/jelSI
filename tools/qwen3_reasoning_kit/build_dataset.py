# Builds data/train.jsonl and data/eval.jsonl in Qwen3 chat format (<think> reasoning + final answer).
# Sources: GSM8K (MIT, OpenAI), handwritten seed set, and your logged corrections.
# Run again after adding corrections:  python build_dataset.py
import json, random, re, pathlib

D = pathlib.Path(__file__).parent / "data"
SEED_REPEAT, CORR_REPEAT, GSM_LIMIT, EVAL_N = 4, 5, None, 200   # GSM_LIMIT=None uses all 7,473
random.seed(42)

rows = {}
for split in ("train", "test"):
    rows[split] = []
    for line in (D / f"gsm8k/{split}.jsonl").read_text().splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        body, final = r["answer"].split("####")
        body = re.sub(r"<<[^>]*>>", "", body).strip()          # drop GSM8K calculator annotations
        rows[split].append({"messages": [
            {"role": "user", "content": r["question"]},
            {"role": "assistant", "content": f"<think>\n{body}\n</think>\n\nThe answer is {final.strip()}."}]})

train = rows["train"][:GSM_LIMIT]
evals = random.sample(rows["test"], EVAL_N)
seed = [json.loads(l) for l in (D / "seed_reasoning.jsonl").read_text().splitlines() if l.strip()]
corr = [json.loads(l) for l in (D / "corrections.jsonl").read_text().splitlines() if l.strip()]

train += seed * SEED_REPEAT + corr * CORR_REPEAT
random.shuffle(train)
(D / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in train))
(D / "eval.jsonl").write_text("".join(json.dumps(x) + "\n" for x in evals))
print(f"train: {len(train)}  (gsm8k {len(train) - len(seed)*SEED_REPEAT - len(corr)*CORR_REPEAT}, "
      f"seed {len(seed)}x{SEED_REPEAT}, corrections {len(corr)}x{CORR_REPEAT})  eval: {len(evals)}")
