# Log a prompt the model got wrong, with the answer you want, into data/corrections.jsonl.
# Usage (interactive):  python add_correction.py
# Usage (one-liner):    python add_correction.py --prompt "..." --reasoning "..." --answer "..."
# Then: python build_dataset.py && python train_lora.py && python export_gguf.py
import argparse, json, pathlib

p = argparse.ArgumentParser()
p.add_argument("--prompt"); p.add_argument("--reasoning", default=""); p.add_argument("--answer")
a = p.parse_args()
read = lambda label: input(f"{label} (end with a line containing only END):\n") + "\n" + "\n".join(iter(input, "END"))
prompt = a.prompt or read("Prompt").strip()
reasoning = a.reasoning if a.prompt else read("Correct reasoning steps (blank ok)").strip()
answer = a.answer or read("Correct final answer").strip()

f = pathlib.Path(__file__).parent / "data/corrections.jsonl"
with f.open("a") as out:
    out.write(json.dumps({"messages": [{"role": "user", "content": prompt},
        {"role": "assistant", "content": f"<think>\n{reasoning}\n</think>\n\n{answer}"}]}) + "\n")
print(f"saved. {sum(1 for _ in f.open())} corrections logged.")
