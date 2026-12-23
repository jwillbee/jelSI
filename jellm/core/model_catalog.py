"""Scalable GGUF Model Catalog (8GB Compact -> 16GB Standard -> 32GB/64GB+ Workstation)
+ Local & External Storage Model Manager.
"""
from __future__ import annotations

import threading
import urllib.request
from pathlib import Path
from typing import Any

from ..paths import MODELS_DIR
from .resources import estimate_model_fit, probe_hardware

CURATED_MODELS: list[dict[str, Any]] = [
    {
        "id": "qwen3-0.6b-q4_k_m",
        "name": "Qwen 3 0.6B (Q4_K_M — Qwen3 Speculative Draft Accelerator)",
        "filename": "Qwen3-0.6B-Q4_K_M.gguf",
        "params": "0.6B",
        "quant": "Q4_K_M",
        "size_gb": 0.40,
        "tier": "Draft Model (Speculative)",
        "description": "Tiny 400MB Qwen3 draft accelerator that pairs automatically with Qwen3-4B/8B/14B for 1.4x–2.0x lossless tok/s speedup.",
        "url": "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
    },
    {
        "id": "qwen2.5-0.5b-instruct-q4_k_m",
        "name": "Qwen 2.5 0.5B Instruct (Q4_K_M — Draft / Ultra-Lite)",
        "filename": "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        "params": "0.5B",
        "quant": "Q4_K_M",
        "size_gb": 0.40,
        "tier": "Draft Model (Speculative)",
        "description": "Tiny 400MB model ideal as a Speculative Decoding draft model to accelerate 3B–7B Qwen models up to 1.8x.",
        "url": "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "nomic-embed-text-v1.5-q4_k_m",
        "name": "Nomic Embed Text v1.5 (Q4_K_M — Dense Embeddings)",
        "filename": "nomic-embed-text-v1.5.Q4_K_M.gguf",
        "params": "137M",
        "quant": "Q4_K_M",
        "size_gb": 0.08,
        "tier": "Embedding Model",
        "description": "80MB dense semantic embedding GGUF for high-recall grounding across large technical PDFs.",
        "url": "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf",
    },
    {
        "id": "bitnet-b1.58-2b-4t-i2_s",
        "name": "Microsoft BitNet b1.58 2B-4T (1.58-Bit Ternary — Ultra-CPU)",
        "filename": "BitNet-b1.58-2B-4T-i2_s.gguf",
        "params": "2B (1.58-bit)",
        "quant": "i2_s",
        "size_gb": 1.11,
        "reasoning_native": False,
        "tier": "Next-Wave Ternary CPU (8GB+)",
        "description": "Microsoft Research's native 1.58-bit ternary LLM ({-1, 0, +1} weights, trained on 4T tokens) for ultra-low-energy CPU inference.",
        "url": "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf",
    },
    {
        "id": "qwen3-1.7b-q4_k_m",
        "name": "Qwen 3 1.7B Hybrid Fast (Q4_K_M — Thermal-Cool Everyday)",
        "filename": "Qwen3-1.7B-Q4_K_M.gguf",
        "params": "1.7B",
        "quant": "Q4_K_M",
        "size_gb": 1.11,
        "reasoning_native": True,
        "tier": "Fast Tier (8GB+, Cool Laptop)",
        "description": "Blazing-fast 25-40 tok/s hybrid model with zero laptop thermal throttling — ideal fast tier paired with Qwen3-4B/8B.",
        "url": "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
    },
    {
        "id": "qwen2.5-1.5b-instruct-q4_k_m",
        "name": "Qwen 2.5 1.5B Instruct (Q4_K_M)",
        "filename": "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        "params": "1.5B",
        "quant": "Q4_K_M",
        "size_gb": 1.05,
        "tier": "Compact (8GB+)",
        "description": "Ultra-fast CPU inference (~45+ tok/s). Ideal for 8GB minimum hardware or heavy multitasking.",
        "url": "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "qwen3-4b-q4_k_m",
        "name": "Qwen 3 4B Hybrid Reasoning (Q4_K_M — Frontier Compact)",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "params": "4B",
        "quant": "Q4_K_M",
        "size_gb": 2.33,
        "reasoning_native": True,
        "tier": "Frontier Compact (16GB)",
        "description": "Next-gen Qwen3 4B with native <think> reasoning & QK-Norm. Major coding, logic, and .kpkg RAG leap over Qwen2.5-3B in just 2.33 GB.",
        "url": "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
    },
    {
        "id": "phi-4-mini-reasoning-q4_k_m",
        "name": "Phi-4 Mini Reasoning 3.8B (Q4_K_M — MIT)",
        "filename": "Phi-4-mini-reasoning-Q4_K_M.gguf",
        "params": "3.8B",
        "quant": "Q4_K_M",
        "size_gb": 2.32,
        "reasoning_native": True,
        "tier": "Frontier Reasoning (8–16GB)",
        "description": "Microsoft's synthetic-textbook reasoning specialist (MIT license, 128K context). Punches far above 3.8B on step-by-step math and logic.",
        "url": "https://huggingface.co/unsloth/Phi-4-mini-reasoning-GGUF/resolve/main/Phi-4-mini-reasoning-Q4_K_M.gguf",
    },
    {
        "id": "gemma-3-4b-it-q4_k_m",
        "name": "Gemma 3 4B Instruct (Q4_K_M)",
        "filename": "gemma-3-4b-it-Q4_K_M.gguf",
        "params": "4B",
        "quant": "Q4_K_M",
        "size_gb": 2.32,
        "reasoning_native": False,
        "tier": "Frontier Compact (16GB)",
        "description": "Google's 4B instruction model with QK-Norm and crisp adherence to grounded documents and structured formatting.",
        "url": "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf",
    },
    {
        "id": "qwen3-8b-iq4_xs",
        "name": "Qwen 3 8B Hybrid Reasoning (IQ4_XS — 16GB Dense Sweet Spot)",
        "filename": "Qwen3-8B-IQ4_XS.gguf",
        "params": "8B",
        "quant": "IQ4_XS",
        "size_gb": 4.42,
        "reasoning_native": True,
        "tier": "Frontier Standard (16GB)",
        "description": "2x the parameters of Qwen3-4B in just 4.4 GB (importance-matrix 4-bit). Fits comfortably inside 16GB laptops with KIVI KV cache.",
        "url": "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-IQ4_XS.gguf",
    },
    {
        "id": "qwen3-8b-q4_k_m",
        "name": "Qwen 3 8B Hybrid Reasoning (Q4_K_M — Best 16GB)",
        "filename": "Qwen3-8B-Q4_K_M.gguf",
        "params": "8B",
        "quant": "Q4_K_M",
        "size_gb": 4.68,
        "reasoning_native": True,
        "tier": "Frontier Sweet Spot (16GB)",
        "description": "Flagship compact 8B with toggleable <think> mode. Best balance of high neural aptitude, coding, and .kpkg synthesis on 16GB RAM.",
        "url": "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
    },
    {
        "id": "deepseek-r1-distill-qwen-7b-q4_k_m",
        "name": "DeepSeek-R1 Distill Qwen 7B (Q4_K_M)",
        "filename": "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        "params": "7B",
        "quant": "Q4_K_M",
        "size_gb": 4.36,
        "reasoning_native": True,
        "tier": "Deep Reasoning (16GB+)",
        "description": "Distilled from DeepSeek-R1 for explicit chain-of-thought math, algorithmic debugging, and logical deduction.",
        "url": "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
    },
    {
        "id": "phi-4-14b-q4_k_m",
        "name": "Phi-4 14B Dense Reasoning (Q4_K_M — MIT)",
        "filename": "phi-4-Q4_K_M.gguf",
        "params": "14B",
        "quant": "Q4_K_M",
        "size_gb": 8.28,
        "reasoning_native": False,
        "tier": "Workstation Reasoning (16–24GB)",
        "description": "Microsoft's full 14B synthetic-data powerhouse. Exceptional STEM, coding, and analytical rigor.",
        "url": "https://huggingface.co/unsloth/phi-4-GGUF/resolve/main/phi-4-Q4_K_M.gguf",
    },
    {
        "id": "qwen3-30b-a3b-iq3_xxs",
        "name": "Qwen 3 30B-A3B Sparse MoE (3B Active — Hybrid GPU/RAM)",
        "filename": "Qwen3-30B-A3B-IQ3_XXS.gguf",
        "params": "30B (3B active)",
        "quant": "IQ3_XXS",
        "size_gb": 12.1,
        "reasoning_native": True,
        "tier": "Sparse MoE Frontier (16–24GB)",
        "description": "30B total knowledge with only 3B active parameters per token! Auto-enables llama.cpp Hybrid MoE Expert Caching.",
        "url": "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-IQ3_XXS.gguf",
    },
    {
        "id": "qwen2.5-3b-instruct-q4_k_m",
        "name": "Qwen 2.5 3B Instruct (Q4_K_M — Legacy Starter)",
        "filename": "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        "params": "3B",
        "quant": "Q4_K_M",
        "size_gb": 1.84,
        "tier": "Starter (8–16GB)",
        "description": "Fast lightweight 3B starter model. Upgrade to Qwen 3 4B, Phi-4 Mini Reasoning, or Qwen 3 8B for higher aptitude.",
        "url": "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "phi-3.5-mini-instruct-q4_k_m",
        "name": "Phi-3.5 Mini Instruct 3.8B (Q4_K_M)",
        "filename": "Phi-3.5-mini-instruct-Q4_K_M.gguf",
        "params": "3.8B",
        "quant": "Q4_K_M",
        "size_gb": 2.39,
        "tier": "Reasoning (16GB)",
        "description": "Microsoft's compact reasoning specialist with strong logic, math, and structured summarization.",
        "url": "https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/resolve/main/Phi-3.5-mini-instruct-Q4_K_M.gguf",
    },
    {
        "id": "llama-3.2-3b-instruct-q4_k_m",
        "name": "Llama 3.2 3B Instruct (Q4_K_M)",
        "filename": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "params": "3B",
        "quant": "Q4_K_M",
        "size_gb": 2.02,
        "tier": "Conversational (16GB)",
        "description": "Meta's compact multilingual & conversational model tuned for edge and laptop hardware.",
        "url": "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "qwen2.5-7b-instruct-q4_k_m",
        "name": "Qwen 2.5 7B Instruct (Q4_K_M)",
        "filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "params": "7B",
        "quant": "Q4_K_M",
        "size_gb": 4.68,
        "tier": "High Capability (16GB+)",
        "description": "Flagship 7B class intelligence. Best when 6GB+ RAM is free or GPU/Vulkan offload is enabled.",
        "url": "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "mistral-7b-instruct-v0.3-q4_k_m",
        "name": "Mistral 7B Instruct v0.3 (Q4_K_M)",
        "filename": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "params": "7B",
        "quant": "Q4_K_M",
        "size_gb": 4.37,
        "tier": "High Capability (16GB+)",
        "description": "Versatile 7B general-purpose model with strong creative writing and tool-calling behavior.",
        "url": "https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
    },
    {
        "id": "qwen2.5-vl-3b-instruct-q4_k_m",
        "name": "Qwen 2.5 VL 3B Vision (Q4_K_M — Local Multimodal)",
        "filename": "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-Qwen2.5-VL-3B-Instruct-F16.gguf",
        "mmproj_url": "https://huggingface.co/unsloth/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-F16.gguf",
        "params": "3B (Vision)",
        "quant": "Q4_K_M",
        "size_gb": 2.45,
        "vision": True,
        "specialties": ["vision", "general"],
        "tier": "Local Vision (8–16GB)",
        "description": "Compact multimodal Vision-Language model (+ auto-paired mmproj projector): inspect screenshots, PDFs, diagrams & visually self-critique charts locally.",
        "url": "https://huggingface.co/unsloth/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "qwen2.5-coder-7b-instruct-q4_k_m",
        "name": "Qwen 2.5 Coder 7B Instruct (Q4_K_M — Code Specialist)",
        "filename": "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        "params": "7B",
        "quant": "Q4_K_M",
        "size_gb": 4.68,
        "specialties": ["code", "reasoning"],
        "tier": "Code Specialist (16GB / Mesh)",
        "description": "Dedicated coding & debugging specialist — ideal as a Code node in heterogeneous jelMesh setups.",
        "url": "https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "qwen2.5-14b-instruct-q4_k_m",
        "name": "Qwen 2.5 14B Instruct (Q4_K_M)",
        "filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "params": "14B",
        "quant": "Q4_K_M",
        "size_gb": 8.99,
        "tier": "Scale-Up (24-32GB)",
        "description": "Workstation-class 14B reasoning & coding model. Unlock by scaling RAM limit to 24-32GB.",
        "url": "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "qwen2.5-32b-instruct-q4_k_m",
        "name": "Qwen 2.5 32B Instruct (Q4_K_M)",
        "filename": "Qwen2.5-32B-Instruct-Q4_K_M.gguf",
        "params": "32B",
        "quant": "Q4_K_M",
        "size_gb": 19.85,
        "tier": "Pro Scale (48-64GB)",
        "description": "Near-frontier 32B local intelligence for upgraded 48-64GB RAM workstations.",
        "url": "https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/resolve/main/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
    },
    {
        "id": "qwen3-30b-a3b-q4_k_m",
        "name": "Qwen 3 30B-A3B MoE (Q4_K_M — 32GB / 2×16GB Hive Frontier)",
        "filename": "Qwen3-30B-A3B-Q4_K_M.gguf",
        "params": "30B (3B active MoE)",
        "quant": "Q4_K_M",
        "size_gb": 18.5,
        "reasoning_native": True,
        "tier": "Workstation / 2×16GB Hive (32GB)",
        "description": "Full-quality 4-bit 30B Mixture-of-Experts (only 3B active per token). Runs at near-4B speed on 32GB rigs or two 16GB jelMesh nodes pooled via RPC.",
        "url": "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
    },
    {
        "id": "qwen3-235b-a22b-iq2_xxs",
        "name": "Qwen 3 235B-A22B Frontier MoE (IQ2_XXS — Multi-Node Hive)",
        "filename": "Qwen3-235B-A22B-IQ2_XXS.gguf",
        "params": "235B (22B active MoE)",
        "quant": "IQ2_XXS",
        "size_gb": 72.0,
        "reasoning_native": True,
        "tier": "Hive Frontier (96–128GB+ / 6–8 Nodes)",
        "description": "Flagship 235B Mixture-of-Experts (22B active per token) unlocked automatically across enterprise rigs or 6–8 node jelMesh RPC hives.",
        "url": "https://huggingface.co/unsloth/Qwen3-235B-A22B-GGUF/resolve/main/Qwen3-235B-A22B-IQ2_XXS.gguf",
    },
    {
        "id": "llama-3.3-70b-instruct-iq4_xs",
        "name": "Llama 3.3 70B Instruct (IQ4_XS)",
        "filename": "Llama-3.3-70B-Instruct-IQ4_XS.gguf",
        "params": "70B",
        "quant": "IQ4_XS",
        "size_gb": 38.2,
        "tier": "Enterprise Scale (64GB+)",
        "description": "Frontier-class 70B model for high-memory workstations (64GB+ RAM) or external NVMe storage.",
        "url": "https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/resolve/main/Llama-3.3-70B-Instruct-IQ4_XS.gguf",
    },
]


class ModelManager:
    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._downloads: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    def resolve_model_path(self, filename: str, extra_dirs: list[dict[str, Any]] | None = None) -> Path | None:
        safe = Path(filename).name
        local_candidate = self.models_dir / safe
        if local_candidate.exists():
            return local_candidate
        for ext in (extra_dirs or []):
            cand = Path(ext["models_dir"]) / safe
            if cand.exists():
                return cand
        return None

    def list_local_gguf(
        self,
        context_len: int = 4096,
        hardware: dict[str, Any] | None = None,
        extra_dirs: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        hw = hardware or probe_hardware()
        items: list[dict[str, Any]] = []
        seen: set[str] = set()

        for path in sorted(self.models_dir.glob("*.gguf")):
            size_gb = round(path.stat().st_size / 1024**3, 2)
            fit = estimate_model_fit(size_gb, context_len, hw)
            seen.add(path.name)
            items.append(
                {
                    "filename": path.name,
                    "path": str(path),
                    "size_gb": size_gb,
                    "storage_location": "internal",
                    "storage_label": "Internal Storage",
                    "latency_warning": "",
                    "fit": fit,
                }
            )

        for ext in (extra_dirs or []):
            mdir = Path(ext["models_dir"])
            if not mdir.exists():
                continue
            for path in sorted(mdir.glob("*.gguf")):
                if path.name in seen:
                    continue
                size_gb = round(path.stat().st_size / 1024**3, 2)
                fit = estimate_model_fit(size_gb, context_len, hw)
                seen.add(path.name)
                items.append(
                    {
                        "filename": path.name,
                        "path": str(path),
                        "size_gb": size_gb,
                        "storage_location": ext.get("kind", "physical"),
                        "storage_label": f"External: {ext.get('name', mdir)}",
                        "latency_warning": ext.get("latency_warning", ""),
                        "fit": fit,
                    }
                )
        return items

    def list_catalog(
        self,
        context_len: int = 4096,
        hardware: dict[str, Any] | None = None,
        extra_dirs: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        hw = hardware or probe_hardware()
        installed = {m["filename"] for m in self.list_local_gguf(context_len, hw, extra_dirs)}
        out: list[dict[str, Any]] = []
        with self._lock:
            dl_snapshot = {k: dict(v) for k, v in self._downloads.items()}
        for item in CURATED_MODELS:
            entry = dict(item)
            entry["installed"] = item["filename"] in installed
            mm_fn = str(item.get("mmproj_filename") or "").strip()
            if mm_fn:
                entry["mmproj_installed"] = mm_fn in installed
            entry["fit"] = estimate_model_fit(item["size_gb"], context_len, hw)
            entry["download"] = dl_snapshot.get(item["id"])
            out.append(entry)
        return out

    def start_download(
        self,
        model_id: str,
        internet_enabled: bool,
        storage_budget_gb: float = 100.0,
        target_dir: Path | None = None,
        hardware: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not internet_enabled:
            raise PermissionError("Internet Access must be enabled in Settings to download new models.")
        entry = next((m for m in CURATED_MODELS if m["id"] == model_id), None)
        if not entry:
            raise ValueError(f"Unknown model id: {model_id}")

        hw = hardware or probe_hardware()
        if hw["jellm_total_gb"] + entry["size_gb"] > storage_budget_gb:
            raise ValueError(
                f"Downloading {entry['filename']} ({entry['size_gb']} GB) would exceed your "
                f"{storage_budget_gb} GB storage limit. Increase your storage limit or connect external storage."
            )

        dest_dir = target_dir or self.models_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            existing = self._downloads.get(model_id)
            if existing and existing.get("status") == "downloading":
                return dict(existing)
            state = {
                "model_id": model_id,
                "filename": entry["filename"],
                "target_dir": str(dest_dir),
                "status": "downloading",
                "progress_pct": 0.0,
                "downloaded_mb": 0.0,
                "total_mb": round(entry["size_gb"] * 1024, 1),
                "error": "",
            }
            self._downloads[model_id] = state

        thread = threading.Thread(target=self._download_worker, args=(entry, dest_dir), daemon=True)
        thread.start()
        return dict(state)

    def _download_worker(self, entry: dict[str, Any], dest_dir: Path) -> None:
        model_id = entry["id"]
        files_to_fetch: list[tuple[str, Path]] = [(entry["url"], dest_dir / entry["filename"])]
        if entry.get("mmproj_url") and entry.get("mmproj_filename"):
            mm_dest = dest_dir / str(entry["mmproj_filename"])
            if not mm_dest.exists():
                files_to_fetch.append((str(entry["mmproj_url"]), mm_dest))
        tmp_files: list[Path] = []
        try:
            n_files = len(files_to_fetch)
            for idx, (url, dest) in enumerate(files_to_fetch):
                tmp = dest.with_suffix(".gguf.part")
                tmp_files.append(tmp)
                req = urllib.request.Request(url, headers={"User-Agent": "jelSI-ModelManager/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    total = int(resp.headers.get("Content-Length") or 0)
                    downloaded = 0
                    # Weight primary GGUF as 85% and companion mmproj as 15% when fetching a VLM pair
                    base_pct = 0.0 if idx == 0 else 85.0
                    span_pct = 100.0 if n_files == 1 else (85.0 if idx == 0 else 15.0)
                    with open(tmp, "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)
                            with self._lock:
                                self._downloads[model_id]["downloaded_mb"] = round(downloaded / 1024**2, 1)
                                if total > 0:
                                    self._downloads[model_id]["total_mb"] = round(total / 1024**2, 1)
                                    self._downloads[model_id]["progress_pct"] = round(
                                        base_pct + (downloaded / total) * span_pct, 1
                                    )
                if dest.exists():
                    dest.unlink()
                tmp.replace(dest)
            with self._lock:
                self._downloads[model_id]["status"] = "completed"
                self._downloads[model_id]["progress_pct"] = 100.0
        except Exception as exc:
            for tmp in tmp_files:
                tmp.unlink(missing_ok=True)
            with self._lock:
                self._downloads[model_id]["status"] = "error"
                self._downloads[model_id]["error"] = str(exc)

    def delete_model(self, filename: str, extra_dirs: list[dict[str, Any]] | None = None) -> bool:
        target = self.resolve_model_path(filename, extra_dirs=extra_dirs)
        if target and target.exists() and target.suffix == ".gguf":
            target.unlink()
            return True
        return False
