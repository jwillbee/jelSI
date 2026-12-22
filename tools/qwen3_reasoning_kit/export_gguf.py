# Merge the LoRA into Qwen3-4B and convert to a quantized GGUF for llama.cpp.
# Needs a llama.cpp checkout that's been built (for convert_hf_to_gguf.py and llama-quantize).
# Run: python export_gguf.py   -> out/qwen3-4b-reasoning-Q4_K_M.gguf
import subprocess, sys, pathlib
from unsloth import FastLanguageModel

LLAMA_CPP = pathlib.Path("~/llama.cpp").expanduser()     # change to your llama.cpp folder
QUANT = "Q4_K_M"                                          # Q5_K_M or Q8_0 for better quality, bigger file

model, tok = FastLanguageModel.from_pretrained("out/lora", max_seq_length=2048, load_in_4bit=True)
model.save_pretrained_merged("out/merged", tok, save_method="merged_16bit")

f16, final = "out/qwen3-4b-reasoning-f16.gguf", f"out/qwen3-4b-reasoning-{QUANT}.gguf"
subprocess.run([sys.executable, LLAMA_CPP / "convert_hf_to_gguf.py", "out/merged", "--outfile", f16, "--outtype", "f16"], check=True)
quantize = next(p for p in [LLAMA_CPP / "build/bin/llama-quantize", LLAMA_CPP / "llama-quantize",
                            LLAMA_CPP / "build/bin/Release/llama-quantize.exe"] if p.exists())
subprocess.run([quantize, f16, final, QUANT], check=True)
print(f"done: {final}")
