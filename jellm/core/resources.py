"""Cross-platform hardware telemetry, scalable limits, and dynamic model RAM-fit estimation for jelSI.

Storage rules:
- Local Storage Limit upper ceiling is ALWAYS the detected internal free space (+ space already used by jelSI).
- Default target is 16 GB RAM / 100 GB storage (recommended floor 8 GB RAM / 50 GB storage when local space permits;
  if the host currently has less than 50 GB local free space, the local floor adapts downward so the slider remains adjustable).
- Connected external storage (physical or cloud) maintains its own independent allocation limits when enabled.
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT

MIN_RAM_LIMIT_GB = 8.0
DEFAULT_RAM_LIMIT_GB = 16.0
MIN_STORAGE_LIMIT_GB = 50.0
DEFAULT_STORAGE_LIMIT_GB = 100.0
ADAPTIVE_LOW_DISK_FLOOR_GB = 5.0


def _get_memory_bytes() -> tuple[int, int]:
    """Return (total_bytes, available_bytes) across Windows, macOS, and Linux."""
    sys_name = platform.system()
    if sys_name == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return int(mem.ullTotalPhys), int(mem.ullAvailPhys)
    elif sys_name == "Linux":
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1]) * 1024
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            if total:
                return total, avail
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
            vm = subprocess.check_output(["vm_stat"]).decode("utf-8", errors="ignore")
            page_size = 4096
            free_pages = 0
            for line in vm.splitlines():
                if "page size of" in line:
                    try:
                        page_size = int(line.split("page size of")[1].split()[0])
                    except Exception:
                        pass
                if any(k in line for k in ("Pages free:", "Pages inactive:", "Pages speculative:")):
                    val = line.split(":")[1].strip().rstrip(".")
                    free_pages += int(val)
            return total, min(total, free_pages * page_size)
        except Exception:
            pass
    return 16 * 1024**3, 8 * 1024**3


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _detect_accelerators() -> list[str]:
    accel: list[str] = []
    sys_name = platform.system()
    if sys_name == "Darwin" and ("arm" in platform.machine().lower() or "aarch64" in platform.machine().lower()):
        accel.append("Apple Metal")
    if shutil.which("nvidia-smi"):
        accel.append("CUDA")
    if sys_name == "Windows" and Path(r"C:\Windows\System32\vulkan-1.dll").exists():
        accel.append("Vulkan")
    elif sys_name == "Linux" and (
        Path("/usr/lib/libvulkan.so.1").exists() or Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists()
    ):
        accel.append("Vulkan")
    if not accel:
        accel.append("CPU (AVX2/NEON)")
    return accel


def validate_hardware_limits(
    requested_ram_gb: float,
    requested_storage_gb: float,
    host_ram_total_gb: float,
    local_storage_ceiling_gb: float,
) -> dict[str, Any]:
    """Validate & clamp user-adjusted RAM and local storage limits against real hardware ceilings.

    - RAM: min 8 GB (or physical RAM if smaller), default 16 GB; scales up to physical RAM.
    - Local Storage: upper limit is strictly the detected local free space (+ space already used by jelSI).
      Minimum is 50 GB when local free space permits, or adapts down to 5 GB when local free space is < 50 GB
      so the user is never locked out of adjusting local storage.
    """
    warnings: list[str] = []

    ram_ceiling = round(max(MIN_RAM_LIMIT_GB, host_ram_total_gb), 1)
    storage_ceiling = round(max(ADAPTIVE_LOW_DISK_FLOOR_GB, local_storage_ceiling_gb), 1)
    effective_storage_min = MIN_STORAGE_LIMIT_GB if storage_ceiling >= MIN_STORAGE_LIMIT_GB else ADAPTIVE_LOW_DISK_FLOOR_GB

    ram = float(requested_ram_gb)
    if ram < MIN_RAM_LIMIT_GB:
        warnings.append(f"RAM limit raised to minimum supported floor ({MIN_RAM_LIMIT_GB:.0f} GB).")
        ram = MIN_RAM_LIMIT_GB
    if ram > ram_ceiling:
        warnings.append(
            f"Requested RAM limit ({ram:.1f} GB) exceeds detected physical RAM ({host_ram_total_gb:.1f} GB); "
            f"clamped to {ram_ceiling:.1f} GB."
        )
        ram = ram_ceiling

    storage = float(requested_storage_gb)
    if storage < effective_storage_min:
        warnings.append(f"Local storage limit raised to minimum floor ({effective_storage_min:.0f} GB).")
        storage = effective_storage_min
    if storage > storage_ceiling:
        warnings.append(
            f"Requested local storage ({storage:.1f} GB) exceeds detected local free space "
            f"({storage_ceiling:.1f} GB); clamped to {storage_ceiling:.1f} GB. Use External Storage sliders to expand further."
        )
        storage = storage_ceiling

    return {
        "ram_limit_gb": round(ram, 1),
        "storage_limit_gb": round(storage, 1),
        "ram_min_gb": MIN_RAM_LIMIT_GB,
        "ram_default_gb": DEFAULT_RAM_LIMIT_GB,
        "ram_max_allowed_gb": ram_ceiling,
        "storage_min_gb": effective_storage_min,
        "storage_recommended_min_gb": MIN_STORAGE_LIMIT_GB,
        "storage_default_gb": DEFAULT_STORAGE_LIMIT_GB,
        "storage_max_allowed_gb": storage_ceiling,
        "can_scale_ram_up": host_ram_total_gb > DEFAULT_RAM_LIMIT_GB,
        "can_scale_storage_up": storage_ceiling > DEFAULT_STORAGE_LIMIT_GB,
        "warnings": warnings,
    }


def _classify_scale_tier(ram_limit_gb: float) -> dict[str, Any]:
    if ram_limit_gb < 12.0:
        return {"tier": "Compact (8-12 GB)", "recommended_params": "1.5B-4B Q4", "recommended_ctx": 8192}
    if ram_limit_gb <= 20.0:
        return {"tier": "Standard (16 GB)", "recommended_params": "3B-8B Q4 / 30B-A3B MoE", "recommended_ctx": 16384}
    if ram_limit_gb <= 40.0:
        return {"tier": "Workstation (24-32 GB)", "recommended_params": "14B Q4 / 30B-A3B Q4 MoE", "recommended_ctx": 32768}
    if ram_limit_gb <= 80.0:
        return {"tier": "Pro Scale (48-64 GB)", "recommended_params": "32B Q4 / 70B IQ3", "recommended_ctx": 32768}
    return {"tier": "Hive Frontier (96+ GB)", "recommended_params": "70B Q4 / 235B-A22B MoE", "recommended_ctx": 32768}


HIVE_SCALING_TIERS: list[dict[str, Any]] = [
    {
        "tier_id": "minimal_8gb",
        "label": "Tier 1 · Minimal Edge (8–12 GB)",
        "min_ram_gb": 6.0,
        "recommended_hot_pool_mb": 128,
        "recommended_kv_quant": "kivi_q8_q4",
        "dense_models": ["qwen3-1.7b-q4_k_m", "qwen3-4b-q4_k_m", "phi-4-mini-reasoning-q4_k_m"],
        "moe_models": [],
    },
    {
        "tier_id": "standard_16gb",
        "label": "Tier 2 · Standard Laptop (16 GB)",
        "min_ram_gb": 12.0,
        "recommended_hot_pool_mb": 256,
        "recommended_kv_quant": "kivi_q8_q4",
        "dense_models": ["qwen3-4b-q4_k_m", "qwen3-8b-iq4_xs", "qwen3-8b-q4_k_m"],
        "moe_models": ["qwen3-30b-a3b-iq3_xxs"],
    },
    {
        "tier_id": "workstation_32gb",
        "label": "Tier 3 · Workstation / 2×16 GB Hive (24–32 GB)",
        "min_ram_gb": 22.0,
        "recommended_hot_pool_mb": 512,
        "recommended_kv_quant": "kivi_q8_q4",
        "dense_models": ["phi-4-14b-q4_k_m", "qwen2.5-14b-instruct-q4_k_m"],
        "moe_models": ["qwen3-30b-a3b-q4_k_m"],
    },
    {
        "tier_id": "pro_64gb",
        "label": "Tier 4 · Pro Rig / 4×16 GB Hive (48–64 GB)",
        "min_ram_gb": 44.0,
        "recommended_hot_pool_mb": 768,
        "recommended_kv_quant": "q8_0",
        "dense_models": ["qwen2.5-32b-instruct-q4_k_m", "llama-3.3-70b-instruct-iq4_xs"],
        "moe_models": ["qwen3-30b-a3b-q4_k_m"],
    },
    {
        "tier_id": "hive_frontier_128gb",
        "label": "Tier 5 · Enterprise / 6–8 Node Hive (96–128 GB+)",
        "min_ram_gb": 88.0,
        "recommended_hot_pool_mb": 1024,
        "recommended_kv_quant": "q8_0",
        "dense_models": ["llama-3.3-70b-instruct-iq4_xs"],
        "moe_models": ["qwen3-235b-a22b-iq2_xxs"],
    },
]


def compute_hive_scaling_ladder(
    local_ram_gb: float,
    rpc_peer_ram_gbs: list[float] | None = None,
) -> dict[str, Any]:
    """Compute unified local + jelMesh RPC hive capacity, unlocked dense/MoE tiers, and next-tier hint."""
    local_gb = max(4.0, float(local_ram_gb or 8.0))
    peers = [max(0.0, float(x)) for x in (rpc_peer_ram_gbs or []) if float(x) > 0]
    # Assume ~75% of each connected RPC worker's RAM is safely poolable for distributed tensor offload
    pooled_peer_gb = round(sum(p * 0.75 for p in peers), 1)
    effective_gb = round(local_gb + pooled_peer_gb, 1)

    active_tier = HIVE_SCALING_TIERS[0]
    next_tier: dict[str, Any] | None = None
    unlocked: list[dict[str, Any]] = []
    for t in HIVE_SCALING_TIERS:
        if effective_gb >= float(t["min_ram_gb"]):
            active_tier = t
            unlocked.append(t)
        elif next_tier is None:
            next_tier = t

    next_hint = ""
    if next_tier is not None:
        deficit = round(max(0.0, float(next_tier["min_ram_gb"]) - effective_gb), 1)
        nodes_16 = max(1, int((deficit + 11.9) // 12.0))
        next_hint = (
            f"Add ~{deficit} GB pooled RAM (e.g., {nodes_16} additional 16 GB jelMesh peer"
            f"{'s' if nodes_16 != 1 else ''}) to unlock {next_tier['label']} "
            f"({', '.join(next_tier['moe_models'] or next_tier['dense_models'])})."
        )

    return {
        "local_ram_gb": round(local_gb, 1),
        "rpc_peer_count": len(peers),
        "pooled_peer_ram_gb": pooled_peer_gb,
        "effective_hive_ram_gb": effective_gb,
        "active_tier": active_tier,
        "unlocked_tier_ids": [t["tier_id"] for t in unlocked],
        "unlocked_dense_models": list(dict.fromkeys(m for t in unlocked for m in t["dense_models"])),
        "unlocked_moe_models": list(dict.fromkeys(m for t in unlocked for m in t["moe_models"])),
        "next_tier": next_tier,
        "next_tier_hint": next_hint,
        "all_tiers": HIVE_SCALING_TIERS,
    }


def recommend_adaptive_context_length(
    model_size_gb: float,
    ram_budget_gb: float,
    *,
    kv_quant: str = "kivi_q8_q4",
    model_name: str = "",
    rpc_node_count: int = 0,
    configured_ctx: int = 8192,
    adaptive: bool = True,
) -> int:
    """Pick the largest safe context window (up to 16K-32K) supported by model + hardware + KV-cache compression."""
    base_ctx = max(1024, int(configured_ctx or 8192))
    if not adaptive:
        return base_ctx

    ml = (model_name or "").lower()
    if any(k in ml for k in ("qwen2.5", "qwen3", "qwen-3", "llama-3.1", "llama-3.2", "llama-3.3", "gemma-2", "gemma-3", "mistral", "phi-4", "deepseek")):
        native_cap = 32768
    elif any(k in ml for k in ("llama-2", "phi-2")):
        native_cap = 4096
    else:
        native_cap = 16384

    # KV cache GiB per 4096 tokens (KIVI q8/q4 or q8_0/q4_0 cuts KV footprint by ~55-65% vs f16)
    kv_q = (kv_quant or "kivi_q8_q4").lower()
    quant_mult = 1.0 if kv_q == "f16" else (0.38 if "q4" in kv_q or "kivi" in kv_q else 0.52)
    kv_per_4k_gb = max(0.08, (0.18 + max(0.5, float(model_size_gb)) * 0.065) * quant_mult)

    pooled_ram_gb = float(ram_budget_gb) + (max(0, int(rpc_node_count)) * 6.0)
    headroom_gb = pooled_ram_gb - (float(model_size_gb) * 1.14 + 1.35)
    if headroom_gb <= 0.45:
        return min(base_ctx, 4096)

    max_affordable_4k_blocks = headroom_gb / kv_per_4k_gb
    max_affordable_tokens = int(max_affordable_4k_blocks * 4096)

    chosen = 4096
    for tier in (32768, 24576, 16384, 12288, 8192, 4096):
        if tier <= native_cap and tier <= max_affordable_tokens:
            chosen = tier
            break

    # Honor explicit user configured_ctx if they intentionally set it higher (within native_cap) and memory permits
    if base_ctx > chosen and base_ctx <= max_affordable_tokens:
        return min(native_cap, base_ctx)
    return chosen


def probe_hardware(
    hardware_cfg: dict[str, Any] | None = None,
    external_storage_free_gb: float = 0.0,
    external_storage_total_gb: float = 0.0,
    external_storage_used_gb: float = 0.0,
    external_storage_allocated_gb: float = 0.0,
) -> dict[str, Any]:
    total_ram, avail_ram = _get_memory_bytes()
    disk = shutil.disk_usage(str(PROJECT_ROOT))
    cpu_count = os.cpu_count() or 4
    recommended_threads = max(2, min(cpu_count - 2, 10)) if cpu_count > 4 else max(1, cpu_count - 1)

    models_bytes = _dir_size_bytes(MODELS_DIR)
    data_bytes = _dir_size_bytes(DATA_DIR)
    local_used_gb = (models_bytes + data_bytes) / 1024**3
    jellm_used_gb = local_used_gb + external_storage_used_gb

    ram_total_gb = round(total_ram / 1024**3, 2)
    ram_avail_gb = round(avail_ram / 1024**3, 2)
    disk_total_gb = round(disk.total / 1024**3, 1)
    disk_free_gb = round(disk.free / 1024**3, 1)

    # Local ceiling is strictly the detected local free space (+ space jelSI already occupies locally)
    local_storage_ceiling_gb = round(max(ADAPTIVE_LOW_DISK_FLOOR_GB, disk_free_gb + local_used_gb), 1)
    local_storage_min_gb = (
        MIN_STORAGE_LIMIT_GB if local_storage_ceiling_gb >= MIN_STORAGE_LIMIT_GB else ADAPTIVE_LOW_DISK_FLOOR_GB
    )

    cfg = hardware_cfg or {}
    req_ram = float(cfg.get("ram_limit_gb", cfg.get("ram_budget_gb", DEFAULT_RAM_LIMIT_GB)))
    req_storage = float(cfg.get("storage_limit_gb", cfg.get("storage_budget_gb", DEFAULT_STORAGE_LIMIT_GB)))

    effective_ram_cap = round(min(max(MIN_RAM_LIMIT_GB, req_ram), max(MIN_RAM_LIMIT_GB, ram_total_gb)), 1)
    effective_local_storage_cap = round(min(max(local_storage_min_gb, req_storage), local_storage_ceiling_gb), 1)
    combined_storage_budget_gb = round(effective_local_storage_cap + external_storage_allocated_gb, 1)
    scale_profile = _classify_scale_tier(effective_ram_cap)

    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_cores": cpu_count,
        "recommended_threads": recommended_threads,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "ram_limit_gb": req_ram,
        "ram_budget_gb": effective_ram_cap,
        "ram_min_gb": MIN_RAM_LIMIT_GB,
        "ram_default_gb": DEFAULT_RAM_LIMIT_GB,
        "ram_max_allowed_gb": round(max(MIN_RAM_LIMIT_GB, ram_total_gb), 1),
        "disk_total_gb": disk_total_gb,
        "disk_free_gb": disk_free_gb,
        "external_storage_total_gb": round(external_storage_total_gb, 1),
        "external_storage_free_gb": round(external_storage_free_gb, 1),
        "external_storage_allocated_gb": round(external_storage_allocated_gb, 1),
        "storage_limit_gb": effective_local_storage_cap,
        "storage_budget_gb": combined_storage_budget_gb,
        "local_storage_budget_gb": effective_local_storage_cap,
        "storage_min_gb": local_storage_min_gb,
        "storage_recommended_min_gb": MIN_STORAGE_LIMIT_GB,
        "storage_default_gb": DEFAULT_STORAGE_LIMIT_GB,
        "storage_max_allowed_gb": local_storage_ceiling_gb,
        "local_below_recommended_min": local_storage_ceiling_gb < MIN_STORAGE_LIMIT_GB,
        "can_scale_ram_up": ram_total_gb > DEFAULT_RAM_LIMIT_GB,
        "can_scale_storage_up": local_storage_ceiling_gb > DEFAULT_STORAGE_LIMIT_GB,
        "scale_profile": scale_profile,
        "jellm_models_gb": round(models_bytes / 1024**3, 2),
        "jellm_data_mb": round(data_bytes / 1024**2, 2),
        "jellm_local_used_gb": round(local_used_gb, 2),
        "jellm_total_gb": round(jellm_used_gb, 2),
        "storage_budget_pct": round(min(100.0, (jellm_used_gb / max(1.0, combined_storage_budget_gb)) * 100.0), 1),
        "accelerators": _detect_accelerators(),
    }


def estimate_model_fit(size_gb: float, context_len: int = 4096, hardware: dict[str, Any] | None = None) -> dict[str, Any]:
    """Estimate RAM requirement for a GGUF file + KV cache and classify fit against user's scaled limit."""
    hw = hardware or probe_hardware()
    kv_overhead = (context_len / 4096.0) * (0.28 + size_gb * 0.08)
    est_ram_gb = round(size_gb * 1.12 + kv_overhead + 0.45, 2)

    ram_limit = float(hw.get("ram_budget_gb", hw.get("ram_limit_gb", DEFAULT_RAM_LIMIT_GB)))
    usable_envelope = ram_limit * 0.72
    avail = float(hw.get("ram_available_gb", usable_envelope))

    if est_ram_gb <= min(avail * 0.8, usable_envelope * 0.75):
        status = "optimal"
        label = "Optimal Fit"
    elif est_ram_gb <= min(avail * 0.98, usable_envelope):
        status = "good"
        label = "Good Fit"
    elif est_ram_gb <= ram_limit * 0.85:
        status = "tight"
        label = "Tight (close heavy apps)"
    else:
        status = "exceeds"
        label = f"Exceeds {ram_limit:.0f}GB RAM Limit"

    return {
        "estimated_ram_gb": est_ram_gb,
        "status": status,
        "label": label,
    }
