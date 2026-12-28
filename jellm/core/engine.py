"""Unified Local LLM Inference Engine for jelSI.

Manages:
1. Native llama.cpp (`llama-server`) with memory-mapped GGUF weights, quantized KV cache,
   auto thread sizing, Vulkan/Metal/CUDA optional offload with safe CPU fallback, and LoRA adapters.
2. Built-in zero-dependency trainable MicroTransformerLM fallback.
"""
from __future__ import annotations

import collections
import json
import logging
import platform
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

from ..paths import ADAPTERS_DIR, DATA_DIR, MODELS_DIR, RUNTIME_DIR
from .resources import probe_hardware, recommend_adaptive_context_length
from .vision import find_mmproj_for_model

_ENGINE_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")
# Dedicated loopback opener bypassing system/corporate HTTP_PROXY & HTTPS_PROXY
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def detect_model_tokenizer_family(filename: str) -> str:
    """Identify the GGUF tokenizer family so speculative draft models NEVER pair with incompatible tokenizers."""
    n = (filename or "").lower()
    if "qwen3" in n or "qwen-3" in n:
        return "qwen3"
    if "qwen2.5" in n or "qwen-2.5" in n or "qwen2" in n:
        return "qwen2.5"
    if "llama-3" in n or "llama3" in n:
        return "llama3"
    if "gemma-3" in n or "gemma3" in n:
        return "gemma3"
    if "gemma-2" in n or "gemma2" in n:
        return "gemma2"
    if "phi-4" in n or "phi4" in n:
        return "phi4"
    if "mistral" in n:
        return "mistral"
    if "deepseek" in n:
        return "deepseek"
    return "unknown"


def is_lora_compatible_with_model(model_filename: str, lora_filename: str) -> tuple[bool, str]:
    """Check filename-level architecture/size compatibility between a base GGUF and a LoRA adapter GGUF."""
    m = (model_filename or "").lower()
    l = (lora_filename or "").lower()
    if not m or not l:
        return True, ""
    size_pat = re.compile(r"(?<![0-9.])(0\.5|0\.6|1\.5|1\.7|2|3\.8|3|4|7|8|9|12|14|24|27|30|32|70|72|235)b(?![a-z0-9])")
    m_sizes = set(size_pat.findall(m))
    l_sizes = set(size_pat.findall(l))
    if m_sizes and l_sizes and m_sizes.isdisjoint(l_sizes):
        return False, f"LoRA '{lora_filename}' ({'/'.join(sorted(l_sizes))}B) does not match base model '{model_filename}' ({'/'.join(sorted(m_sizes))}B)."
    families = ("qwen3", "qwen2.5", "qwen2", "llama-3", "llama3", "phi-4", "phi4", "phi-3", "gemma-3", "gemma3", "deepseek", "mistral", "mixtral")
    m_fams = {f.replace("-", "") for f in families if f in m or f.replace("-", "") in m}
    l_fams = {f.replace("-", "") for f in families if f in l or f.replace("-", "") in l}
    if m_fams and l_fams and m_fams.isdisjoint(l_fams):
        return False, f"LoRA '{lora_filename}' family mismatch with base model '{model_filename}'."
    return True, ""


def resolve_compatible_draft_model(
    main_model_path: Path | None,
    search_dirs: list[Path],
    *,
    configured_draft: str = "auto",
    available_ram_gb: float | None = None,
) -> Path | None:
    """Safely resolve a tokenizer-compatible speculative draft GGUF with automatic RAM-headroom guarding."""
    if not main_model_path or not main_model_path.exists():
        return None
    cfg = (configured_draft or "auto").strip()
    if cfg.lower() in ("none", "off", "false", "0"):
        return None

    main_fam = detect_model_tokenizer_family(main_model_path.name)
    if main_fam == "unknown":
        return None

    # Tight 8 GB RAM guard: skip draft model if RAM headroom after main model is < 1.5 GB
    try:
        main_gb = main_model_path.stat().st_size / (1024 ** 3)
        avail_gb = float(available_ram_gb) if available_ram_gb is not None else float(probe_hardware().get("ram_total_gb", 16.0))
        if avail_gb < (main_gb + 1.5):
            return None
    except Exception:
        pass

    def _is_valid_draft(cand: Path) -> bool:
        if not cand.exists() or not cand.is_file():
            return False
        try:
            if cand.resolve() == main_model_path.resolve():
                return False
            # Draft model must be smaller than the main model and < 1.6 GB
            sz_gb = cand.stat().st_size / (1024 ** 3)
            if sz_gb > 1.6 or sz_gb >= (main_model_path.stat().st_size / (1024 ** 3)):
                return False
        except Exception:
            return False
        dn = cand.name.lower()
        if "embed" in dn or "mmproj" in dn:
            return False
        return detect_model_tokenizer_family(cand.name) == main_fam

    # 1. Explicit draft filename configured -> verify tokenizer match before allowing!
    if cfg.lower() not in ("", "auto"):
        for d in search_dirs:
            cand = Path(d) / cfg
            if _is_valid_draft(cand):
                return cand
        return None

    # 2. Auto mode: discover any installed tiny (< 1.6 GB) same-tokenizer draft GGUF (e.g. Qwen3-0.6B-Q4_K_M.gguf)
    matches: list[Path] = []
    for d in search_dirs:
        dp = Path(d)
        if not dp.exists():
            continue
        for cand in sorted(dp.glob("*.gguf")):
            if _is_valid_draft(cand):
                matches.append(cand)
    if not matches:
        return None
    # Prefer smallest valid draft model (fastest drafting speed, lowest RAM footprint)
    matches.sort(key=lambda p: p.stat().st_size)
    return matches[0]


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("jellm")
    if not logger.handlers:
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(DATA_DIR / "jellm.log", encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            logger.addHandler(fh)
            logger.setLevel(logging.INFO)
        except Exception:
            pass
    return logger


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        raw_c = m.get("content", "")
        if isinstance(raw_c, list):
            parts: list[dict[str, Any]] = []
            for item in raw_c:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append({"type": "text", "text": _ENGINE_CTRL_RE.sub("", str(item.get("text", "")))})
                elif isinstance(item, dict):
                    parts.append(dict(item))
            cleaned.append({"role": str(m.get("role", "user")), "content": parts})
        else:
            content = _ENGINE_CTRL_RE.sub("", str(raw_c))
            cleaned.append({"role": str(m.get("role", "user")), "content": content})
    return cleaned


def _format_http_error(exc: urllib.error.HTTPError) -> str:
    detail = ""
    try:
        raw = exc.read().decode("utf-8", errors="ignore").strip()
        if raw:
            try:
                obj = json.loads(raw)
                err = obj.get("error")
                if isinstance(err, dict):
                    detail = str(err.get("message") or err)
                elif err:
                    detail = str(err)
                else:
                    detail = raw[:300]
            except Exception:
                detail = raw[:300]
    except Exception:
        pass
    msg = f"HTTP {exc.code} ({exc.reason})" + (f": {detail}" if detail else "")
    _get_logger().error("llama-server request failed: %s", msg)
    return msg


class LlamaServerEngine:
    def __init__(self, runtime_dir: Path = RUNTIME_DIR, models_dir: Path = MODELS_DIR) -> None:
        self.runtime_dir = runtime_dir
        self.models_dir = models_dir
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int = 8421
        self._active_model: str = ""
        self._active_lora: str = ""
        self._active_draft: str = ""
        self._active_mmproj: str = ""
        self._active_rpc: list[str] = []
        self._rpc_proc: subprocess.Popen[bytes] | None = None
        self._rpc_host: str = ""
        self._rpc_port: int = 0
        self._flash_attn: bool = True
        self._embeddings_enabled: bool = False
        self._gpu_layers_active: int = 0
        self._kv_quant_active: str = ""
        self._spec_active: str = ""
        self._busy_generations: int = 0
        self._prewarm_lock = threading.Lock()
        self._last_prewarm_sig: str = ""
        self._accel_plan: dict[str, Any] = {"mode": "idle", "backend": "CPU", "device": "CPU"}
        self._gpu_probe_cache: list[dict[str, Any]] | None = None
        self._embed_cache: dict[str, list[float]] = {}
        self._last_error: str = ""
        self._started_at: float = 0.0

    def detect_gpu_devices_detailed(self) -> list[dict[str, Any]]:
        """Hardware-agnostic probe across CUDA, Apple Metal, ROCm/HIP, Vulkan, and SYCL."""
        if self._gpu_probe_cache is not None:
            return [dict(d) for d in self._gpu_probe_cache]
        binary = self.find_binary()
        if not binary:
            self._gpu_probe_cache = []
            return []
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            out = subprocess.check_output(
                [str(binary), "--list-devices"],
                cwd=str(binary.parent),
                stderr=subprocess.STDOUT,
                timeout=8,
                creationflags=creation_flags,
            ).decode("utf-8", errors="ignore")
            parsed: list[dict[str, Any]] = []
            for raw_ln in out.splitlines():
                ln = raw_ln.strip()
                m_dev = re.match(r"^([A-Za-z]+\d+):\s*(.+)$", ln)
                if not m_dev:
                    continue
                dev_id, desc = m_dev.group(1), m_dev.group(2)
                low = dev_id.lower()
                if low.startswith("cuda"):
                    backend = "CUDA"
                elif low.startswith("mtl") or low.startswith("metal"):
                    backend = "Apple Metal"
                elif low.startswith("rocm") or low.startswith("hip"):
                    backend = "ROCm"
                elif low.startswith("vulkan"):
                    backend = "Vulkan"
                elif low.startswith("sycl"):
                    backend = "SYCL"
                else:
                    continue
                total_mib, free_mib = 0, 0
                m_mem = re.search(r"\((\d+)\s*MiB,\s*(\d+)\s*MiB\s*free\)", desc)
                if m_mem:
                    total_mib = int(m_mem.group(1))
                    free_mib = int(m_mem.group(2))
                name = re.sub(r"\s*\(\d+\s*MiB.*?\)\s*$", "", desc).strip()
                parsed.append({
                    "id": dev_id,
                    "backend": backend,
                    "name": name or dev_id,
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                })
            # Rank discrete/high-VRAM GPUs first (CUDA/Metal/ROCm preferred when tied)
            priority = {"CUDA": 4, "Apple Metal": 4, "ROCm": 3, "Vulkan": 2, "SYCL": 2}
            parsed.sort(key=lambda d: (d["free_mib"] > 0, priority.get(d["backend"], 1), d["free_mib"]), reverse=True)
            self._gpu_probe_cache = parsed
            return [dict(d) for d in parsed]
        except Exception:
            self._gpu_probe_cache = []
            return []

    def detect_gpu_devices(self) -> list[str]:
        return [
            f"{d['id']}: {d['name']} ({d['free_mib']} MiB free)" if d["free_mib"] else f"{d['id']}: {d['name']}"
            for d in self.detect_gpu_devices_detailed()
        ]

    def compute_optimal_offload_plan(
        self,
        model_path: Path,
        context_length: int,
        kv_quant: str,
        requested_gpu_layers: int,
    ) -> dict[str, Any]:
        """Hardware-agnostic VRAM-aware offload planner (works across CUDA, Metal, ROCm, Vulkan, SYCL & CPU)."""
        devs = self.detect_gpu_devices_detailed()
        model_mib = max(128.0, model_path.stat().st_size / (1024.0 * 1024.0)) if model_path.exists() else 2048.0
        kv_factor = 0.5 if "q8" in kv_quant else (0.28 if "q4" in kv_quant else 1.0)
        kv_mib = (context_length / 4096.0) * 320.0 * kv_factor
        required_mib = model_mib * 1.18 + kv_mib

        if requested_gpu_layers == 0 or not devs:
            return {
                "mode": "cpu_only",
                "backend": "CPU",
                "device": "CPU (AVX2/NEON)",
                "free_mib": 0,
                "required_mib": round(required_mib),
                "attempts": [0],
            }

        best = devs[0]
        if requested_gpu_layers > 0:
            return {
                "mode": "manual_gpu",
                "backend": best["backend"],
                "device": best["name"],
                "free_mib": best["free_mib"],
                "required_mib": round(required_mib),
                "attempts": [requested_gpu_layers, 0],
            }

        free_mib = best["free_mib"]
        # Apple Metal unified memory or devices without explicit free MiB report
        if free_mib == 0 and best["backend"] == "Apple Metal":
            return {
                "mode": "full_gpu",
                "backend": best["backend"],
                "device": best["name"],
                "free_mib": best["total_mib"],
                "required_mib": round(required_mib),
                "attempts": [99, 0],
            }
        if free_mib >= required_mib * 1.12:
            return {
                "mode": "full_gpu",
                "backend": best["backend"],
                "device": best["name"],
                "free_mib": free_mib,
                "required_mib": round(required_mib),
                "attempts": [99, 0],
            }
        if free_mib >= required_mib * 0.35:
            ratio = min(0.95, free_mib / max(1.0, required_mib * 1.12))
            partial = max(4, min(32, int(round(36 * ratio))))
            return {
                "mode": "hybrid_gpu_cpu",
                "backend": best["backend"],
                "device": best["name"],
                "free_mib": free_mib,
                "required_mib": round(required_mib),
                "attempts": [partial, 0],
            }
        return {
            "mode": "cpu_vram_guard",
            "backend": "CPU",
            "device": f"CPU (GPU {best['name']} has {free_mib} MiB free < {round(required_mib * 0.35)} MiB min)",
            "free_mib": free_mib,
            "required_mib": round(required_mib),
            "attempts": [0],
        }

    @staticmethod
    def _pick_available_port(preferred: int) -> int:
        for cand in (preferred, 0):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", cand))
                    return int(s.getsockname()[1])
                except OSError:
                    continue
        return preferred

    def find_binary(self) -> Path | None:
        exe = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
        if not self.runtime_dir.exists():
            return None
        for path in self.runtime_dir.rglob(exe):
            if path.is_file():
                return path
        return None

    def find_rpc_binary(self) -> Path | None:
        names = ("ggml-rpc-server.exe", "rpc-server.exe") if platform.system() == "Windows" else ("ggml-rpc-server", "rpc-server")
        if not self.runtime_dir.exists():
            return None
        for exe in names:
            for path in self.runtime_dir.rglob(exe):
                if path.is_file():
                    return path
        return None

    def rpc_worker_status(self) -> dict[str, Any]:
        with self._lock:
            rpc_bin = self.find_rpc_binary()
            running = self._rpc_proc is not None and self._rpc_proc.poll() is None
            endpoint = f"{self._rpc_host}:{self._rpc_port}" if (running and self._rpc_host and self._rpc_port) else ""
            return {
                "binary_installed": rpc_bin is not None,
                "binary_path": str(rpc_bin) if rpc_bin else "",
                "running": running,
                "host": self._rpc_host if running else "",
                "port": self._rpc_port if running else 0,
                "endpoint": endpoint,
            }

    def start_rpc_worker(self, host: str = "0.0.0.0", port: int = 50052, advertise_host: str = "") -> dict[str, Any]:
        """Start managed local ggml-rpc-server so trusted jelMesh leaders can pool this node's GPU/RAM."""
        with self._lock:
            rpc_bin = self.find_rpc_binary()
            if not rpc_bin:
                raise FileNotFoundError("ggml-rpc-server binary not found in runtime/llama-cpp.")
            if self._rpc_proc is not None and self._rpc_proc.poll() is None:
                return self.rpc_worker_status()
            bind_port = self._pick_available_port(int(port or 50052))
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if platform.system() == "Windows" else 0
            cmd = [str(rpc_bin), "-H", str(host or "0.0.0.0"), "-p", str(bind_port)]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                cwd=str(rpc_bin.parent),
                creationflags=creation_flags,
            )
            time.sleep(0.45)
            if proc.poll() is not None:
                err = ""
                try:
                    err = (proc.stderr.read() or b"").decode("utf-8", errors="ignore").strip()[-240:] if proc.stderr else ""
                except Exception:
                    pass
                raise RuntimeError(f"ggml-rpc-server exited immediately: {err or 'unknown error'}")
            self._rpc_proc = proc
            self._rpc_host = (advertise_host or host or "127.0.0.1").strip()
            self._rpc_port = bind_port
            return self.rpc_worker_status()

    def stop_rpc_worker(self) -> dict[str, Any]:
        with self._lock:
            proc = self._rpc_proc
            self._rpc_proc = None
            self._rpc_host = ""
            self._rpc_port = 0
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=4)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            return self.rpc_worker_status()

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def vision_enabled(self) -> bool:
        return bool(self.is_running() and self._active_mmproj)

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            binary = self.find_binary()
            return {
                "runtime_installed": binary is not None,
                "binary_path": str(binary) if binary else "",
                "running": running,
                "healthy": self._ping_health() if running else False,
                "active_model": self._active_model if running else "",
                "active_context_length": getattr(self, "_active_ctx", 0) if running else 0,
                "active_lora": self._active_lora if running else "",
                "active_draft": self._active_draft if running else "",
                "vision_enabled": bool(self._active_mmproj) if running else False,
                "active_mmproj": self._active_mmproj if running else "",
                "rpc_endpoints": list(self._active_rpc) if running else [],
                "rpc_worker": self.rpc_worker_status(),
                "flash_attn": self._flash_attn if running else False,
                "gpu_layers_active": self._gpu_layers_active if running else 0,
                "accelerator": dict(self._accel_plan),
                "gpu_devices": self.detect_gpu_devices(),
                "embeddings_enabled": self._embeddings_enabled if running else False,
                "port": self._port,
                "uptime_sec": round(time.time() - self._started_at, 1) if running and self._started_at else 0.0,
                "last_error": self._last_error,
            }

    def _ping_health(self) -> bool:
        try:
            with _LOCAL_OPENER.open(f"http://127.0.0.1:{self._port}/health", timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._active_model = ""
            self._active_lora = ""
            self._launch_signature = None
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def ensure_started(
        self,
        model_filename: str,
        hw_cfg: dict[str, Any],
        port: int = 8421,
        lora_filename: str = "",
        resolved_model_path: Path | None = None,
        draft_model_path: Path | None = None,
        enable_embeddings: bool = False,
        rpc_endpoints: list[str] | None = None,
    ) -> bool:
        want_fa = bool(hw_cfg.get("flash_attn", True))
        want_kv = str(hw_cfg.get("kv_cache_quant", "kivi_q8_q4")).strip().lower()
        want_spec = str(hw_cfg.get("speculative_ngram", "auto")).strip().lower()
        # Pre-validate LoRA compatibility with the selected base model so switching models (e.g. 4B -> 8B)
        # never crashes llama-server with a tensor shape mismatch.
        eff_lora_filename = str(lora_filename or "").strip()
        if eff_lora_filename:
            compat_ok, compat_reason = is_lora_compatible_with_model(model_filename, eff_lora_filename)
            if not compat_ok:
                _get_logger().warning("Auto-skipping incompatible LoRA: %s", compat_reason)
                eff_lora_filename = ""
        # Normalize effective draft BEFORE comparing launch signature so LoRA-disabled draft never causes per-turn restarts!
        eff_draft_name = (
            ""
            if eff_lora_filename
            else (draft_model_path.name if (draft_model_path and draft_model_path.exists()) else "")
        )
        want_rpc = tuple(str(ep).strip() for ep in (rpc_endpoints or []) if str(ep).strip())
        desired_sig = (
            model_filename,
            eff_lora_filename,
            eff_draft_name,
            want_rpc,
            want_fa,
            want_kv,
            want_spec,
            bool(enable_embeddings),
            int(port),
        )
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and getattr(self, "_launch_signature", None) == desired_sig
                and self._ping_health()
            ):
                return True

            self.stop()
            binary = self.find_binary()
            if not binary:
                self._last_error = "llama-server binary not found in runtime/llama-cpp."
                return False

            model_path = resolved_model_path if (resolved_model_path and resolved_model_path.exists()) else (self.models_dir / Path(model_filename).name)
            if not model_path.exists():
                available = sorted(self.models_dir.glob("*.gguf"))
                if not available:
                    self._last_error = f"GGUF model not found: {model_filename}"
                    return False
                model_path = available[0]
                model_filename = model_path.name

            hw = probe_hardware(hw_cfg)
            threads = int(hw_cfg.get("threads") or 0) or hw["recommended_threads"]
            req_ctx = int(hw_cfg.get("context_length", 8192))
            req_gpu_layers = int(hw_cfg.get("gpu_layers", -1))
            kv_quant = str(hw_cfg.get("kv_cache_quant", "kivi_q8_q4")).strip().lower()
            model_sz_gb = round(model_path.stat().st_size / (1024**3), 2) if model_path.exists() else 2.5
            ctx = recommend_adaptive_context_length(
                model_sz_gb,
                float(hw.get("ram_budget_gb", 16.0)),
                kv_quant=kv_quant,
                model_name=model_filename,
                rpc_node_count=len(want_rpc),
                configured_ctx=req_ctx,
                adaptive=bool(hw_cfg.get("adaptive_context", True)),
            )
            # MIT HAN Lab / Stanford KIVI Asymmetric KV Quantization: Keys at q8_0, Values at q4_0 (-25% KV bandwidth)
            if kv_quant in ("kivi", "kivi_q8_q4", "q8_q4"):
                kv_k, kv_v = "q8_0", "q4_0"
                kv_plan_tag = "q8_0"
            elif kv_quant in ("f16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl"):
                kv_k, kv_v = kv_quant, kv_quant
                kv_plan_tag = kv_quant
            else:
                kv_k, kv_v = "q8_0", "q4_0"
                kv_plan_tag = "q8_0"

            bind_port = self._pick_available_port(port)

            plan = self.compute_optimal_offload_plan(model_path, ctx, kv_plan_tag, req_gpu_layers)
            ngl_attempts = list(plan["attempts"])
            req_spec_ngram = str(hw_cfg.get("speculative_ngram", "auto")).strip().lower()
            use_persist_cache = bool(hw_cfg.get("persistent_ngram_cache", True))
            keep_tokens = max(0, min(ctx // 4, int(hw_cfg.get("streaming_keep_tokens", 128))))

            kv_slots_dir = DATA_DIR / "kv_slots"
            kv_slots_dir.mkdir(parents=True, exist_ok=True)
            ngram_cache_file = DATA_DIR / "ngram_cache.bin"
            is_moe_model = any(tok in model_filename.lower() for tok in ("a3b", "a22b", "moe", "mixtral", "30b-a"))

            # Sweep any orphaned llama-server processes left behind by a force-closed/crashed jelSI session
            # so they cannot hold GPU VRAM or ports and block startup.
            if self._proc is None:
                try:
                    import psutil
                    bin_low = str(binary.resolve()).lower()
                    for proc in psutil.process_iter(["pid", "name", "exe"]):
                        try:
                            pname = str(proc.info.get("name") or "").lower()
                            pexe = str(proc.info.get("exe") or "").lower()
                            if "llama-server" in pname and (
                                pexe == bin_low or "jelsi" in pexe or "jellm" in pexe
                            ):
                                _get_logger().warning("Cleaning up orphaned llama-server pid=%s (%s)", proc.pid, pexe)
                                proc.terminate()
                                try:
                                    proc.wait(timeout=2.0)
                                except Exception:
                                    proc.kill()
                        except Exception:
                            continue
                except Exception:
                    pass

            creation_flags = 0
            if platform.system() == "Windows":
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

            # Disable speculative draft model whenever a LoRA adapter is active — LoRA-adapted weights diverge
            # from the base draft model, causing high rejection rates & 2-4x slower Vulkan generation.
            eff_draft = None if eff_lora_filename else draft_model_path
            attempt_pairs: list[tuple[Path | None, str]] = []
            if eff_lora_filename:
                attempt_pairs.append((None, eff_lora_filename))
                attempt_pairs.append((None, ""))  # Runtime fallback if LoRA tensor shapes mismatch base GGUF
            elif eff_draft and eff_draft.exists() and eff_draft.resolve() != model_path.resolve():
                attempt_pairs.append((eff_draft, ""))
                attempt_pairs.append((None, ""))
            else:
                attempt_pairs.append((None, ""))

            # Try GPU first (with LoRA/draft, then without incompatible LoRA/draft) before ever falling back to CPU!
            for attempt_ngl in ngl_attempts:
                for cur_draft_path, cur_lora_name in attempt_pairs:
                    cur_want_draft = cur_draft_path.name if cur_draft_path else ""
                    if req_spec_ngram == "auto":
                        if cur_draft_path and cur_draft_path.exists():
                            spec_ngram = "none"
                        elif attempt_ngl > 0:
                            # Empirically benchmarked on Vulkan GPU: draftless n-gram verification overhead
                            # reduces net decode speed by 7-24% on mixed coding/RAG/JSON workloads vs spec=off.
                            # Default to clean 'none' on GPU (11.37 tok/s vs 10.55 tok/s); users can still opt in
                            # for copy-heavy refactoring or use trained EAGLE-3/MTP draft heads.
                            spec_ngram = "none"
                        else:
                            spec_ngram = "ngram-simple,ngram-cache" if use_persist_cache else "ngram-simple"
                    else:
                        spec_ngram = req_spec_ngram
                    # Larger batch/ubatch on GPU cuts Vulkan/CUDA/Metal kernel launch overhead during prefill
                    req_bs = int(hw_cfg.get("batch_size") or 0)
                    req_ubs = int(hw_cfg.get("ubatch_size") or 0)
                    batch_sz = str(req_bs) if req_bs > 0 else ("1024" if attempt_ngl > 0 else "512")
                    ubatch_sz = str(req_ubs) if req_ubs > 0 else ("512" if attempt_ngl > 0 else "256")
                    slots = max(1, min(4, int(hw_cfg.get("server_slots", 1) or 1)))
                    cmd = [
                        str(binary),
                        "-m",
                        str(model_path),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(bind_port),
                        "-c",
                        str(ctx * slots),
                        "-t",
                        str(threads),
                        "-ngl",
                        str(attempt_ngl),
                        "-np",
                        str(slots),
                        "--offline",
                        "--batch-size",
                        batch_sz,
                        "--ubatch-size",
                        ubatch_sz,
                        "--cache-prompt",
                        "--cache-reuse",
                        "256",
                        "-cram",
                        "1024",
                        "--slot-save-path",
                        str(kv_slots_dir),
                        "--reasoning-budget",
                        str(int(hw_cfg.get("reasoning_budget", 420))),
                        "--reasoning-budget-message",
                        "Done thinking.",
                        "--cache-type-k",
                        kv_k,
                        "--cache-type-v",
                        kv_v,
                    ]
                    if keep_tokens > 0:
                        cmd.extend(["--keep", str(keep_tokens)])
                    if want_fa:
                        cmd.extend(["-fa", "on"])
                    if not hw_cfg.get("use_mmap", True):
                        cmd.append("--no-mmap")
                    if enable_embeddings:
                        cmd.append("--embeddings")

                    # Sparse MoE Hybrid GPU Expert Caching (e.g. Qwen3-30B-A3B on 16GB laptops)
                    if is_moe_model and attempt_ngl > 0:
                        free_vram = int(plan.get("free_vram_mib", 0) or 0)
                        moe_cache_mib = max(512, min(4096, int(free_vram * 0.45))) if free_vram >= 2048 else 512
                        cmd.extend(["--moe-cache-mib", str(moe_cache_mib), "--moe-cache-cpu-share", "0.35"])

                    if cur_lora_name:
                        lora_path = ADAPTERS_DIR / Path(cur_lora_name).name
                        if lora_path.exists():
                            cmd.extend(["--lora", str(lora_path)])

                    mmproj_path = find_mmproj_for_model(model_path)
                    if mmproj_path and mmproj_path.exists():
                        cmd.extend(["--mmproj", str(mmproj_path)])

                    if want_rpc:
                        cmd.extend(["--rpc", ",".join(want_rpc)])

                    if cur_draft_path and cur_draft_path.exists() and cur_draft_path.resolve() != model_path.resolve():
                        dn = cur_draft_path.name.lower()
                        if "eagle" in dn:
                            cmd.extend(["--spec-type", "draft-eagle3", "-md", str(cur_draft_path)])
                        elif "dflash2" in dn:
                            cmd.extend(["--spec-type", "draft-dflash2", "-md", str(cur_draft_path)])
                        elif "dflash" in dn:
                            cmd.extend(["--spec-type", "draft-dflash", "-md", str(cur_draft_path)])
                        elif "dspark" in dn:
                            cmd.extend(["--spec-type", "draft-dspark", "-md", str(cur_draft_path)])
                        elif "mtp" in dn:
                            cmd.extend(["--spec-type", "draft-mtp", "-md", str(cur_draft_path)])
                        else:
                            cmd.extend([
                                "-md",
                                str(cur_draft_path),
                                "--spec-draft-n-max",
                                "8",
                                "--spec-draft-p-min",
                                "0.6",
                                "--spec-draft-type-k",
                                kv_k,
                                "--spec-draft-type-v",
                                kv_v,
                            ])
                        if attempt_ngl > 0:
                            cmd.extend(["--spec-draft-ngl", str(attempt_ngl)])
                    elif spec_ngram and spec_ngram not in ("none", "off"):
                        valid_parts = [
                            p.strip()
                            for p in spec_ngram.split(",")
                            if p.strip() in ("ngram-map-k", "ngram-map-k4v", "ngram-simple", "ngram-mod", "ngram-cache")
                        ]
                        if valid_parts:
                            cmd.extend(["--spec-type", ",".join(valid_parts)])
                            if "ngram-mod" in valid_parts:
                                cmd.extend(["--spec-ngram-mod-n-max", "16"])
                            if "ngram-cache" in valid_parts:
                                cmd.extend(["--lookup-cache-dynamic", str(ngram_cache_file)])

                    self._port = bind_port
                    self._last_error = ""
                    log_tail: collections.deque[str] = collections.deque(maxlen=60)
                    try:
                        # On Windows, run llama-server at BELOW_NORMAL_PRIORITY_CLASS so CPU-bound LLM decode
                        # never starves jelSI/jelSOAR HTTP workers or the UI under concurrent SOC load.
                        _win_prio = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000) if platform.system() == "Windows" else 0
                        self._proc = subprocess.Popen(
                            cmd,
                            cwd=str(binary.parent),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            creationflags=creation_flags | _win_prio,
                        )
                        # Continuously drain stdout/stderr so Windows' 4KB OS pipe buffer NEVER deadlocks llama-server!
                        def _drain_pipe(pipe, buf: collections.deque[str]) -> None:
                            try:
                                for raw_ln in pipe:
                                    buf.append(raw_ln.decode("utf-8", errors="ignore").rstrip())
                            except Exception:
                                pass
                            finally:
                                try:
                                    pipe.close()
                                except Exception:
                                    pass

                        threading.Thread(
                            target=_drain_pipe,
                            args=(self._proc.stdout, log_tail),
                            name="jellm-llama-drain",
                            daemon=True,
                        ).start()
                    except Exception as exc:
                        self._last_error = f"Failed to launch llama-server: {exc}"
                        continue

                    deadline = time.time() + 45.0
                    failed_early = False
                    while time.time() < deadline:
                        if self._proc.poll() is not None:
                            time.sleep(0.1)
                            out = "\n".join(list(log_tail)[-20:])[-800:]
                            self._last_error = f"llama-server exited early (ngl={attempt_ngl}, code {self._proc.returncode}): {out}"
                            _get_logger().warning("%s", self._last_error)
                            self._proc = None
                            failed_early = True
                            break
                        if self._ping_health():
                            self._active_model = model_filename
                            self._active_lora = cur_lora_name
                            self._active_draft = cur_want_draft
                            self._active_mmproj = mmproj_path.name if (mmproj_path and mmproj_path.exists()) else ""
                            self._active_rpc = list(want_rpc)
                            self._flash_attn = want_fa
                            self._kv_quant_active = want_kv
                            self._spec_active = want_spec
                            self._gpu_layers_active = attempt_ngl
                            self._accel_plan = {
                                **plan,
                                "active_ngl": attempt_ngl,
                                "mode": "cpu_fallback" if (attempt_ngl == 0 and plan["mode"] not in ("cpu_only", "cpu_vram_guard")) else plan["mode"],
                                "speculative_ngram": spec_ngram,
                                "kv_cache": f"K={kv_k}/V={kv_v}",
                                "streaming_keep": keep_tokens,
                            }
                            self._embeddings_enabled = bool(enable_embeddings)
                            self._active_ctx = ctx
                            self._launch_signature = desired_sig
                            self._embed_cache.clear()
                            self._started_at = time.time()
                            _get_logger().info(
                                "Started llama-server model=%s draft=%s port=%d accel=%s(%s) ngl=%d spec=%s ctx=%d threads=%d",
                                model_filename, cur_want_draft or "none", bind_port, plan["backend"], plan["mode"], attempt_ngl, spec_ngram, ctx, threads,
                            )
                            return True
                        time.sleep(0.3)

                    if not failed_early:
                        self._last_error = f"Timed out waiting for llama-server (ngl={attempt_ngl})."
                        self.stop()
                    if cur_lora_name:
                        _get_logger().warning(
                            "LoRA adapter %s failed at ngl=%d (%s); retrying without LoRA.",
                            cur_lora_name,
                            attempt_ngl,
                            self._last_error[:200],
                        )
                    if cur_draft_path is not None:
                        _get_logger().warning(
                            "Speculative draft model %s failed at ngl=%d (%s); retrying without draft model.",
                            cur_draft_path.name,
                            attempt_ngl,
                            self._last_error[:200],
                        )

            return False

    def embed_text(self, text: str):
        """Return an L2-normalized dense embedding from llama-server /v1/embeddings when enabled."""
        if not (self._embeddings_enabled and self.is_running()):
            return None
        key = text[:256]
        if key in self._embed_cache:
            import numpy as np
            return np.array(self._embed_cache[key], dtype=np.float32)
        try:
            import numpy as np
            payload = json.dumps({"input": text[:1024]}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{self._port}/v1/embeddings",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _LOCAL_OPENER.open(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            vec = np.array(data["data"][0]["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec /= norm
            if len(self._embed_cache) < 512:
                self._embed_cache[key] = vec.tolist()
            return vec
        except Exception:
            return None

    @staticmethod
    def recommended_sampling(model_filename: str, deep_think: bool = False) -> dict[str, Any]:
        """Return empirically verified model-family sampling params (presence_penalty=0 preserves code/math tokens)."""
        ml = (model_filename or "").lower()
        if "qwen3" in ml or "qwen-3" in ml:
            if deep_think:
                return {"temperature": 0.55, "top_p": 0.92, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}
            return {"temperature": 0.45, "top_p": 0.85, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}
        if "phi-4" in ml or "reasoning" in ml or "r1" in ml:
            return {"temperature": 0.55, "top_p": 0.92, "top_k": 40, "min_p": 0.0, "presence_penalty": 0.0}
        return {"temperature": 0.55, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "presence_penalty": 0.0}

    def prewarm_prefix(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """UC Berkeley Radix-style speculative KV prefix pre-warming (non-blocking, skips if engine busy)."""
        if not self.is_running() or self._busy_generations > 0:
            return {"prewarmed": False, "reason": "engine_busy_or_stopped"}
        cleaned = _clean_messages(messages)
        if not cleaned:
            return {"prewarmed": False, "reason": "empty"}
        sig = str(hash(tuple((m["role"], m["content"]) for m in cleaned)))
        if sig == self._last_prewarm_sig:
            return {"prewarmed": True, "cached_skip": True}
        if not self._prewarm_lock.acquire(blocking=False):
            return {"prewarmed": False, "reason": "prewarm_in_flight"}
        try:
            if self._busy_generations > 0:
                return {"prewarmed": False, "reason": "engine_busy"}
            t0 = time.time()
            # max_tokens=1 + cache_prompt=True forces KV prefill of the exact prompt prefix into llama-server's slot cache
            payload = json.dumps({
                "messages": cleaned,
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
                "cache_prompt": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{self._port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _LOCAL_OPENER.open(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self._last_prewarm_sig = sig
            timings = data.get("timings", {})
            return {
                "prewarmed": True,
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
                "prompt_n": int(timings.get("prompt_n", 0) or 0),
                "cache_n": int(timings.get("cache_n", 0) or 0),
                "prompt_ms": round(float(timings.get("prompt_ms", 0.0) or 0.0), 1),
            }
        except Exception as exc:
            return {"prewarmed": False, "error": str(exc)}
        finally:
            self._prewarm_lock.release()

    @staticmethod
    def detect_moe_model(model_filename: str) -> bool:
        """Detect Mixture-of-Experts GGUF models eligible for Hot-Pool/Cold-Vault expert caching."""
        low = (model_filename or "").lower()
        return any(tok in low for tok in ("a3b", "a22b", "mixtral", "8x7b", "8x22b", "moe", "deepseek-v2", "deepseek-v3", "qwen3-30b", "llama-4-scout", "gpt-oss"))

    def hot_swap_lora_scales(self, adapter_scales: dict[int | str, float]) -> dict[str, Any]:
        """Hot-flip pre-loaded LoRA adapter scales (0.0 .. 1.0) in <50ms via llama-server /lora-adapters."""
        if not self.is_running():
            return {"swapped": False, "reason": "engine_not_running"}
        t0 = time.perf_counter()
        items = [{"id": int(k) if str(k).isdigit() else 0, "scale": max(0.0, min(2.0, float(v)))} for k, v in adapter_scales.items()]
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{self._port}/lora-adapters",
                data=json.dumps(items).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _LOCAL_OPENER.open(req, timeout=4.0) as resp:
                ok = resp.status == 200
            return {"swapped": ok, "adapters": items, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as exc:
            return {"swapped": False, "error": str(exc), "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.65,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        response_format: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": _clean_messages(messages),
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
            "cache_prompt": True,
            "repeat_penalty": 1.12,
            "repeat_last_n": 64,
        }
        if top_k is not None:
            body["top_k"] = int(top_k)
        if min_p is not None:
            body["min_p"] = float(min_p)
        eff_pp = float(presence_penalty) if presence_penalty is not None else 0.0
        if self._active_lora:
            eff_pp = max(eff_pp, 0.22)
        if eff_pp > 0.0 or presence_penalty is not None:
            body["presence_penalty"] = eff_pp
        if response_format is not None:
            body["response_format"] = response_format
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # Scale socket timeout cleanly for 8-12 tok/s integrated GPUs on large generations
        eff_timeout = float(timeout) if timeout is not None else max(240.0, min(600.0, float(max_tokens) * 0.28 + 90.0))
        self._busy_generations += 1
        try:
            with _LOCAL_OPENER.open(req, timeout=eff_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(_format_http_error(exc)) from exc
        finally:
            self._busy_generations = max(0, self._busy_generations - 1)
        choice0 = data["choices"][0] if data.get("choices") else {}
        msg_obj = choice0.get("message", {})
        finish_reason = str(choice0.get("finish_reason") or "stop")
        content = msg_obj.get("content") or ""
        reasoning = (msg_obj.get("reasoning_content") or "").strip()
        if reasoning:
            content = f"<think>\n{reasoning}\n</think>\n\n{content}".strip()
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        return {
            "content": content,
            "finish_reason": finish_reason,
            "usage": usage,
            "tokens_per_sec": round(float(timings.get("predicted_per_second", 0.0)), 2),
            "prompt_per_sec": round(float(timings.get("prompt_per_second", 0.0)), 2),
            "prompt_ms": round(float(timings.get("prompt_ms", 0.0)), 1),
            "predicted_ms": round(float(timings.get("predicted_ms", 0.0)), 1),
            "prompt_n": int(timings.get("prompt_n", 0) or 0),
            "cache_n": int(timings.get("cache_n", 0) or 0),
            "model": self._active_model,
        }

    def chat_completion_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.65,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        body: dict[str, Any] = {
            "messages": _clean_messages(messages),
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": True,
            "cache_prompt": True,
            "repeat_penalty": 1.12,
            "repeat_last_n": 64,
        }
        if top_k is not None:
            body["top_k"] = int(top_k)
        if min_p is not None:
            body["min_p"] = float(min_p)
        eff_pp = float(presence_penalty) if presence_penalty is not None else 0.0
        if self._active_lora:
            eff_pp = max(eff_pp, 0.22)
        if eff_pp > 0.0 or presence_penalty is not None:
            body["presence_penalty"] = eff_pp
        if response_format is not None:
            body["response_format"] = response_format
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self._busy_generations += 1
        try:
            try:
                resp_ctx = _LOCAL_OPENER.open(req, timeout=180)
            except urllib.error.HTTPError as exc:
                raise RuntimeError(_format_http_error(exc)) from exc
            in_reasoning = False
            tail_buf = ""
            with resp_ctx as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(chunk_str)
                        delta_obj = obj["choices"][0].get("delta", {})
                        r_delta = delta_obj.get("reasoning_content") or ""
                        c_delta = delta_obj.get("content") or ""
                        if r_delta:
                            if not in_reasoning:
                                in_reasoning = True
                                yield "<think>\n"
                            tail_buf = (tail_buf + r_delta)[-200:]
                            if re.search(r"\b(\w{2,})(?:\s+\1){5,}\b", tail_buf, re.IGNORECASE):
                                _get_logger().warning("Repetition loop detected in reasoning stream; closing cleanly.")
                                break
                            yield r_delta
                        if c_delta:
                            if in_reasoning:
                                in_reasoning = False
                                tail_buf = ""
                                yield "\n</think>\n\n"
                            tail_buf = (tail_buf + c_delta)[-200:]
                            if re.search(r"\b(\w{2,})(?:\s+\1){5,}\b", tail_buf, re.IGNORECASE):
                                _get_logger().warning("Repetition loop detected in content stream; terminating cleanly.")
                                break
                            yield c_delta
                    except Exception:
                        continue
            if in_reasoning:
                yield "\n</think>\n"
        finally:
            self._busy_generations = max(0, self._busy_generations - 1)
