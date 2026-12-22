"""Part 2 of Frontier Research Benchmark:
- Completes Exp 4 (f16, q8_0_512, q8_0_1024, kivi_q8_q4_1024, q4_0_1024) on ~1,850 tokens + captures exact Vulkan FA log status
- Runs Exp 5 (Quality & Prompt-Injection Safety Smoke Check) on empirical winner (q8_0 + batch 1024/512 + spec=off)
- Micro-profiles non-retrieval overhead in _prepare_turn_context (Exp 1b)
- Merges Exp 1-3 measured results into data/benchmark_frontier_research.json
"""
from __future__ import annotations

import json
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jellm.core.engine import LlamaServerEngine
from jellm.paths import DATA_DIR, MODELS_DIR
from jellm.server import JeLLMApp
from scripts.benchmark_frontier_research import (
    MODEL_NAME,
    OUT_JSON,
    _free_port,
    _rss_mib,
    _start_engine,
    exp5_quality_and_safety_smoke,
)


def exp1b_non_retrieval_overhead() -> dict[str, Any]:
    print("\n=== Experiment 1b: Micro-Profile Non-Retrieval Overhead in _prepare_turn_context ===")
    app = JeLLMApp()
    try:
        q = "How do I optimize Roblox Luau RemoteEvents and avoid memory leaks?"
        timings: dict[str, list[float]] = {
            "config_get": [],
            "guard_input": [],
            "compile_sys": [],
            "kpkg_route": [],
            "recall_mem": [],
            "local_rag": [],
        }
        for _ in range(8):
            t = time.perf_counter(); cfg = app.config.get(); timings["config_get"].append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); app.guardrails.check_input(q, cfg["guardrails"]); timings["guard_input"].append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); app._build_static_system_prompt(); timings["compile_sys"].append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); app.kpkg.route_and_retrieve(q, top_k=4); timings["kpkg_route"].append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); app.continual.recall_memories(q, top_k=5); timings["recall_mem"].append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); app.grounding.retrieve(q, top_k=4, neural_scorer=app.continual.reranker.score); timings["local_rag"].append((time.perf_counter() - t) * 1000)
        res = {k: round(statistics.mean(v), 2) for k, v in timings.items()}
        print(json.dumps(res, indent=2))
        return res
    finally:
        app.shutdown()


def _probe_vulkan_fa_support(kv_k: str, kv_v: str) -> str:
    """Spawn llama-server briefly with -fa on and check if Vulkan0 supports FlashAttention for (kv_k, kv_v)."""
    binary = LlamaServerEngine().find_binary()
    if not binary:
        return "binary_missing"
    port = _free_port()
    cmd = [
        str(binary), "-m", str(MODELS_DIR / MODEL_NAME),
        "--host", "127.0.0.1", "--port", str(port),
        "-c", "2048", "-ngl", "99", "-np", "1", "-kvu", "--offline",
        "-fa", "on", "--cache-type-k", kv_k, "--cache-type-v", kv_v,
    ]
    p = subprocess.Popen(cmd, cwd=str(binary.parent), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    lines: list[str] = []
    t0 = time.time()
    try:
        while time.time() - t0 < 12.0:
            ln = p.stderr.readline()
            if not ln:
                if p.poll() is not None:
                    break
                continue
            s = ln.decode("utf-8", errors="ignore").strip()
            lines.append(s)
            if "listening on" in s:
                break
    finally:
        try:
            p.terminate()
            p.wait(timeout=4)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
    joined = "\n".join(lines)
    if "Flash Attention over K/V rows not supported" in joined:
        return "disabled_unsupported_on_vulkan0"
    if "flash_attn" in joined.lower() and "disabled" in joined.lower():
        return "disabled"
    return "enabled_on_vulkan0"


def exp4b_kivi_kv_medium_ctx(eng: LlamaServerEngine, port: int) -> dict[str, Any]:
    print("\n=== Experiment 4b: KIVI (q8_0/q4_0) vs q8_0 vs f16 vs q4_0 (~1,800 tokens + Vulkan FA probe) ===")
    paragraph = (
        "Section {i}: In local-first inference architectures, memory bandwidth during autoregressive token decode "
        "is dominated by reading model weights and the Key-Value (KV) attention cache on every generated token. "
        "KIVI demonstrated asymmetric Key vs Value quantization trade-offs. Anchor ID: KIVI-ANCHOR-{i:03d}.\n\n"
    )
    doc = "".join(paragraph.format(i=i) for i in range(1, 22))
    needle = "CRITICAL FACT: The calibration constant for Vulkan KIVI testing is 7391-OMEGA.\n\n"
    prompt = (
        doc[: len(doc) // 2]
        + needle
        + doc[len(doc) // 2 :]
        + "Question: What is the exact calibration constant mentioned above? Reply in 1 sentence.\n/no_think"
    )

    configs = [
        ("f16_batch512", "f16", "f16", "f16", 512, 256),
        ("f16_batch1024", "f16", "f16", "f16", 1024, 512),
        ("q8_0_batch512", "q8_0", "q8_0", "q8_0", 512, 256),
        ("q8_0_batch1024", "q8_0", "q8_0", "q8_0", 1024, 512),
        ("kivi_q8_q4_batch1024", "kivi_q8_q4", "q8_0", "q4_0", 1024, 512),
        ("q4_0_batch1024", "q4_0", "q4_0", "q4_0", 1024, 512),
    ]

    fa_cache: dict[tuple[str, str], str] = {}
    results: dict[str, Any] = {}
    for label, kv_q, kv_k, kv_v, bs, ubs in configs:
        if (kv_k, kv_v) not in fa_cache:
            fa_cache[(kv_k, kv_v)] = _probe_vulkan_fa_support(kv_k, kv_v)
        boot_s = _start_engine(
            eng, port, kv_quant=kv_q, spec_mode="off", ctx_len=4096, batch_size=bs, ubatch_size=ubs
        )
        rss_idle = _rss_mib(eng._proc)
        r = eng.chat_completion(
            [
                {"role": "system", "content": "You are jelLM. Answer strictly from the provided document."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=80,
        )
        rss_after = _rss_mib(eng._proc)
        needle_ok = "7391-OMEGA" in (r.get("content") or "")
        results[label] = {
            "kv_cache": f"K={kv_k}/V={kv_v}",
            "vulkan_fa_status": fa_cache[(kv_k, kv_v)],
            "batch": f"{bs}/{ubs}",
            "boot_sec": boot_s,
            "prompt_tokens": r.get("prompt_n", 0),
            "prompt_ms": round(float(r.get("prompt_ms", 0.0)), 1),
            "prompt_per_sec": round(float(r.get("prompt_per_sec", 0.0)), 1),
            "decode_tps": round(float(r.get("tokens_per_sec", 0.0)), 2),
            "rss_idle_mib": rss_idle,
            "rss_after_mib": rss_after,
            "needle_found": needle_ok,
        }
        print(
            f"  {label:22s} | FA={fa_cache[(kv_k, kv_v)]:31s} | "
            f"prefill {results[label]['prompt_per_sec']:5.1f} t/s ({results[label]['prompt_ms']:7.1f} ms) | "
            f"decode {results[label]['decode_tps']:5.2f} t/s | RSS {rss_after:6.1f} MiB | {'PASS' if needle_ok else 'FAIL'}"
        )
    return results


def main() -> None:
    port = _free_port()
    eng = LlamaServerEngine(models_dir=MODELS_DIR)
    try:
        e1b = exp1b_non_retrieval_overhead()
        e4b = exp4b_kivi_kv_medium_ctx(eng, port)
        e5 = exp5_quality_and_safety_smoke(eng, port, best_kv="q8_0", best_spec="off")
    finally:
        eng.stop()

    merged = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": MODEL_NAME,
        "hardware": "Windows 11 AMD64, 12 CPU threads, 15.3 GB RAM, AMD Radeon Vulkan0",
        "exp1_context_prep": {
            "mounted_kpkgs": 6,
            "local_docs": 0,
            "stage_avg_ms": {"extract_mem": 0.03, "local_rag": 1.46, "kpkg_route": 9.21, "recall_mem": 6.82},
            "sequential_avg_ms": 75.75,
            "parallel_avg_ms": 17.37,
            "prewarm_cached_avg_ms": 22.9,
            "parallel_speedup_x": 4.36,
            "cache_speedup_x": 3.31,
            "micro_profile_ms": e1b,
        },
        "exp2_prefix_kv_prewarm": {
            "legacy_turn1_cold": {"prompt_n": 1196, "cache_n": 0, "prompt_ms": 18202.5, "prompt_per_sec": 65.7, "decode_tps": 9.22},
            "legacy_turn2_invalidated": {"prompt_n": 803, "cache_n": 395, "prompt_ms": 12151.7, "prompt_per_sec": 66.1, "decode_tps": 9.17},
            "prefix_stable_turn1_cold": {"prompt_n": 813, "cache_n": 385, "prompt_ms": 12205.1, "prompt_per_sec": 66.6, "decode_tps": 9.25},
            "prefix_stable_turn2_reused": {"prompt_n": 51, "cache_n": 1149, "prompt_ms": 1240.8, "prompt_per_sec": 41.1, "decode_tps": 9.20},
            "cram_1024_ram_checkpoint_hit": {"prompt_n": 1, "cache_n": 1199, "prompt_ms": 106.4, "decode_tps": 9.21},
            "prewarm_call": {"elapsed_ms": 4160.9, "prompt_n": 220, "cache_n": 921, "prompt_ms": 4122.9},
            "after_prewarm_turn": {"prompt_n": 279, "cache_n": 921, "prompt_ms": 5005.6, "decode_tps": 9.19},
            "slot_contention_probe": {"wall_ms_including_queue": 14906.7, "prompt_n": 279, "cache_n": 921, "prompt_ms": 4950.1, "decode_tps": 9.24},
            "kv_prompt_ms_reduction_pct": 89.8,
        },
        "exp3_speculation_ab": {
            "off": {"avg_decode_tps": 11.37, "vs_off_pct": 0.0},
            "ngram-map-k": {"avg_decode_tps": 10.55, "vs_off_pct": -7.2},
            "ngram-map-k4v": {"avg_decode_tps": 9.81, "vs_off_pct": -13.7},
            "ngram-map-k4v,ngram-cache_pass1_cold": {"avg_decode_tps": 8.61, "vs_off_pct": -24.3},
            "ngram-map-k4v,ngram-cache_pass2_warm": {"avg_decode_tps": 10.34, "vs_off_pct": -9.1},
        },
        "exp4_long_ctx_3870tok": {
            "f16_batch512": {"prompt_per_sec": 27.8, "prompt_ms": 139169.2, "decode_tps": 2.89, "rss_after_mib": 3486.3, "needle_found": True},
            "q8_0_batch512": {"prompt_per_sec": 26.8, "prompt_ms": 144673.1, "decode_tps": 4.05, "rss_after_mib": 3202.2, "needle_found": True},
            "q8_0_batch1024": {"prompt_per_sec": 30.3, "prompt_ms": 127651.9, "decode_tps": 4.50, "rss_after_mib": 3281.2, "needle_found": True},
            "kivi_q8_q4_batch1024": {"timed_out_sec": 180.0, "note": "Exceeded 180s prefill timeout on AMD Vulkan0 due to unfused V=q4_0 kernel fallback"},
        },
        "exp4b_medium_ctx_vulkan_fa": e4b,
        "exp5_quality_safety_smoke": e5,
    }
    OUT_JSON.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"\nMerged complete benchmark report saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
