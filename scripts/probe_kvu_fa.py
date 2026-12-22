"""A/B probe: impact of removing redundant -kvu (--kv-unified) on Vulkan FlashAttention."""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "runtime" / "llama-cpp" / "llama-server.exe"
MODEL = ROOT / "models" / "Qwen3-4B-Q4_K_M.gguf"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

para = (
    "Section {i}: In local-first inference architectures, memory bandwidth during autoregressive token decode "
    "is dominated by reading model weights and the Key-Value (KV) attention cache on every generated token. "
    "KIVI demonstrated asymmetric Key vs Value quantization trade-offs. Anchor ID: KIVI-ANCHOR-{i:03d}.\n\n"
)
doc = "".join(para.format(i=i) for i in range(1, 22))
prompt = (
    doc[: len(doc) // 2]
    + "CRITICAL FACT: The calibration constant for Vulkan KIVI testing is 7391-OMEGA.\n\n"
    + doc[len(doc) // 2 :]
    + "Question: What is the exact calibration constant mentioned above? Reply in 1 sentence.\n/no_think"
)

configs = [
    ("WITH_kvu_q8", "q8_0", "q8_0", True),
    ("NO_kvu_q8_FA_ON", "q8_0", "q8_0", False),
    ("NO_kvu_kivi_FA_ON", "q8_0", "q4_0", False),
    ("NO_kvu_f16_FA_ON", "f16", "f16", False),
]

out = {}
for name, kv_k, kv_v, use_kvu in configs:
    cmd = [
        str(BIN), "-m", str(MODEL), "--host", "127.0.0.1", "--port", "55131",
        "-c", "4096", "-ngl", "99", "-np", "1", "--offline",
        "--batch-size", "1024", "--ubatch-size", "512", "-fa", "on",
        "--cache-type-k", kv_k, "--cache-type-v", kv_v,
    ]
    if use_kvu:
        cmd.append("-kvu")
    p = subprocess.Popen(cmd, cwd=str(BIN.parent), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    err_lines: list[str] = []
    for _ in range(50):
        try:
            if OPENER.open("http://127.0.0.1:55131/health", timeout=1).status == 200:
                break
        except Exception:
            time.sleep(0.3)
    body = json.dumps({
        "messages": [
            {"role": "system", "content": "You are jelLM. Answer strictly from the document."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 60,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:55131/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8"))
    p.terminate()
    try:
        err_text = (p.stderr.read() or b"").decode("utf-8", errors="ignore")
        p.wait(timeout=4)
    except Exception:
        p.kill()
        err_text = ""
    fa_disabled = "Flash Attention over K/V rows not supported" in err_text
    tm = d.get("timings", {})
    ans = d["choices"][0]["message"].get("content", "")
    rec = {
        "fa_enabled": not fa_disabled,
        "prompt_tokens": int(tm.get("prompt_n", 0) or 0),
        "prompt_per_sec": round(float(tm.get("prompt_per_second", 0.0)), 1),
        "prompt_ms": round(float(tm.get("prompt_ms", 0.0)), 1),
        "decode_tps": round(float(tm.get("predicted_per_second", 0.0)), 2),
        "needle": "7391-OMEGA" in ans,
    }
    out[name] = rec
    print(
        f"{name:20s} | FA={'ON ' if rec['fa_enabled'] else 'OFF'} | "
        f"prefill {rec['prompt_per_sec']:6.1f} t/s ({rec['prompt_ms']:7.1f} ms) | "
        f"decode {rec['decode_tps']:5.2f} t/s | needle={'PASS' if rec['needle'] else 'FAIL'}"
    )

(ROOT / "data" / "probe_kvu_fa.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
