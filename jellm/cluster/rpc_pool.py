"""jelMesh Distributed Hardware Model Advisor, RPC Tensor Pooling & Specialist Routing.

Enables jelSI meshes across locally owned machines (and authorized WAN peers) to:
  1. Aggregate total pooled online RAM/VRAM across connected nodes and recommend the
     **best-fit model tier** (while letting users pick any lower/faster tier).
  2. Immediately recommend safe lower-tier fallback models if one or more nodes drop
     offline mid-project (or let the user pause until dropped nodes reconnect).
  3. Build `llama.cpp` distributed RPC tensor-splitting arguments (`--rpc host:port,...`)
     when multiple trusted LAN machines run `rpc-server` so 2x16GB machines can pool 32GB
     and run a 14B-32B local model together.
  4. Classify each node's loaded model specialties (`code`, `reasoning`, `vision`, `general`)
     so the Leader routes each subtask to the best-matched specialist node.
"""
from __future__ import annotations

import re
from typing import Any

# Ordered from highest capability tier down to ultra-compact emergency fallback
MESH_MODEL_TIERS: list[dict[str, Any]] = [
    {
        "tier_id": "tier_32b_mesh",
        "label": "Frontier Mesh 32B (Q4_K_M — RPC Pooled)",
        "model_id": "qwen2.5-32b-instruct-q4_k_m",
        "filename": "Qwen2.5-32B-Instruct-Q4_K_M.gguf",
        "params": "32B",
        "min_pooled_ram_gb": 28.0,
        "recommended_ram_gb": 36.0,
        "requires_rpc_pool_below_single_ram_gb": 28.0,
        "speed_hint": "Deepest reasoning & coding (pooled multi-machine RAM)",
        "specialties": ["reasoning", "code", "writing", "general"],
    },
    {
        "tier_id": "tier_14b_mesh",
        "label": "Workstation Mesh 14B (Phi-4 / Qwen3-14B Q4_K_M)",
        "model_id": "phi-4-14b-q4_k_m",
        "filename": "phi-4-Q4_K_M.gguf",
        "params": "14B",
        "min_pooled_ram_gb": 16.5,
        "recommended_ram_gb": 22.0,
        "requires_rpc_pool_below_single_ram_gb": 16.5,
        "speed_hint": "Strong technical synthesis & architecture (ideal for 2x16GB mesh)",
        "specialties": ["reasoning", "code", "writing", "general"],
    },
    {
        "tier_id": "tier_8b_sweet",
        "label": "Flagship Compact 8B (Qwen3-8B Q4_K_M)",
        "model_id": "qwen3-8b-q4_k_m",
        "filename": "Qwen3-8B-Q4_K_M.gguf",
        "params": "8B",
        "min_pooled_ram_gb": 11.5,
        "recommended_ram_gb": 14.5,
        "requires_rpc_pool_below_single_ram_gb": 11.5,
        "speed_hint": "High intelligence + fast speed on 16GB machine or small mesh",
        "specialties": ["reasoning", "code", "writing", "general"],
    },
    {
        "tier_id": "tier_4b_balanced",
        "label": "Frontier Compact 4B (Qwen3-4B Q4_K_M)",
        "model_id": "qwen3-4b-q4_k_m",
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "params": "4B",
        "min_pooled_ram_gb": 6.5,
        "recommended_ram_gb": 8.0,
        "requires_rpc_pool_below_single_ram_gb": 0.0,
        "speed_hint": "Fast, smooth & frugal — safe default on 8-16GB single node",
        "specialties": ["reasoning", "code", "general"],
    },
    {
        "tier_id": "tier_1_7b_fast",
        "label": "Ultra-Fast 1.7B (Qwen3-1.7B Q4_K_M)",
        "model_id": "qwen3-1.7b-q4_k_m",
        "filename": "Qwen3-1.7B-Q4_K_M.gguf",
        "params": "1.7B",
        "min_pooled_ram_gb": 3.5,
        "recommended_ram_gb": 4.5,
        "requires_rpc_pool_below_single_ram_gb": 0.0,
        "speed_hint": "Zero-lag emergency / battery-saver tier",
        "specialties": ["general"],
    },
]


def classify_model_specialties(model_name: str) -> list[str]:
    """Infer specialist strengths of a node's active GGUF model for heterogeneous mesh routing."""
    low = str(model_name or "").lower()
    specs: list[str] = ["general"]
    if any(k in low for k in ("coder", "codellama", "starcoder", "deepseek-coder", "qwen2.5-coder")):
        specs.append("code")
    if any(k in low for k in ("vl", "vision", "llava", "pixtral", "smolvlm")):
        specs.append("vision")
    if any(k in low for k in ("r1", "reason", "phi-4", "qwen3", "14b", "32b", "8b")):
        specs.append("reasoning")
    if any(k in low for k in ("qwen3", "gemma-3", "phi-4", "14b", "32b", "8b")):
        specs.append("writing")
    if any(k in low for k in ("qwen3-4b", "qwen3-8b", "qwen2.5-3b", "phi-4", "deepseek")):
        if "code" not in specs:
            specs.append("code")
    return list(dict.fromkeys(specs))


def classify_subtask_specialty(title: str, instructions: str = "") -> str:
    """Identify the primary specialist role needed for a mesh subtask."""
    low = f"{title} {instructions}".lower()
    if any(k in low for k in ("screenshot", "image", "visual", "diagram inspect", "ocr", "photo", "look at")):
        return "vision"
    if any(k in low for k in ("code", "script", "python", "javascript", "html", "ui", "encrypt", "decrypt", "implement", "algorithm", "function", "test", "debug", "app")):
        return "code"
    if any(k in low for k in ("prove", "verify", "benchmark", "math", "logic", "trade-off", "architecture", "security", "audit", "evaluate")):
        return "reasoning"
    if any(k in low for k in ("whitepaper", "executive", "report", "marketing", "summary", "document", "slide", "draft")):
        return "writing"
    return "general"


def summarize_mesh_hardware(participants: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate total online hardware across all participating mesh nodes."""
    online_nodes = [p for p in (participants or []) if p.get("available", True) is not False]
    total_ram_gb = 0.0
    max_single_ram_gb = 0.0
    total_vram_gb = 0.0
    total_cores = 0
    rpc_endpoints: list[str] = []
    installed_models: set[str] = set()

    for p in online_nodes:
        prof = p.get("compute_profile") or p
        ram = float(prof.get("ram_budget_gb") or prof.get("ram_total_gb") or p.get("ram_budget_gb") or 8.0)
        vram = float(prof.get("gpu_vram_gb") or p.get("gpu_vram_gb") or 0.0)
        cores = int(prof.get("cpu_cores") or p.get("cpu_cores") or 4)
        total_ram_gb += ram
        max_single_ram_gb = max(max_single_ram_gb, ram)
        total_vram_gb += vram
        total_cores += cores
        if prof.get("rpc_endpoint"):
            rpc_endpoints.append(str(prof["rpc_endpoint"]))
        elif p.get("rpc_endpoint"):
            rpc_endpoints.append(str(p["rpc_endpoint"]))
        am = str(prof.get("active_model") or p.get("active_model") or "").strip()
        if am:
            installed_models.add(am)
        for m in (p.get("installed_models") or prof.get("installed_models") or []):
            if str(m).strip():
                installed_models.add(str(m).strip())

    return {
        "online_node_count": len(online_nodes),
        "total_pooled_ram_gb": round(total_ram_gb, 1),
        "max_single_node_ram_gb": round(max_single_ram_gb, 1),
        "total_pooled_vram_gb": round(total_vram_gb, 1),
        "total_cpu_cores": total_cores,
        "rpc_endpoints": rpc_endpoints,
        "rpc_pooling_available": len(online_nodes) >= 2 and len(rpc_endpoints) >= 1,
        "installed_models": sorted(installed_models),
    }


def recommend_mesh_models(
    participants: list[dict[str, Any]],
    *,
    local_installed_models: list[str] | None = None,
    prefer_model: str = "",
) -> dict[str, Any]:
    """Recommend the best model tier for the total online mesh hardware AND list all eligible lower tiers.

    Allows users to select any lower/faster tier while warning if a tier requires RPC pooling
    or downloading a larger GGUF.
    """
    hw = summarize_mesh_hardware(participants)
    pooled_ram = hw["total_pooled_ram_gb"]
    single_ram = hw["max_single_node_ram_gb"]
    rpc_ready = hw["rpc_pooling_available"]

    known_installed = set(hw["installed_models"])
    for m in (local_installed_models or []):
        if str(m).strip():
            known_installed.add(str(m).strip())
    known_low = {m.lower() for m in known_installed}

    options: list[dict[str, Any]] = []
    best_opt: dict[str, Any] | None = None

    for tier in MESH_MODEL_TIERS:
        needs_rpc = single_ram < float(tier["requires_rpc_pool_below_single_ram_gb"])
        fits_single = single_ram >= float(tier["min_pooled_ram_gb"])
        fits_pooled = pooled_ram >= float(tier["min_pooled_ram_gb"]) and (not needs_rpc or hw["online_node_count"] >= 2)
        if not fits_single and not fits_pooled:
            continue
        is_installed = tier["filename"].lower() in known_low
        opt = {
            **tier,
            "installed": is_installed,
            "fits_single_node": fits_single,
            "needs_rpc_pool": needs_rpc and not fits_single,
            "rpc_ready": rpc_ready,
            "is_best_fit": False,
        }
        options.append(opt)

    if not options:
        fallback = dict(MESH_MODEL_TIERS[-1])
        fallback.update({"installed": fallback["filename"].lower() in known_low, "fits_single_node": True, "needs_rpc_pool": False, "rpc_ready": rpc_ready, "is_best_fit": True})
        options.append(fallback)

    # Best fit: highest tier that fits (preferring non-RPC-blocked tier when RPC isn't active yet)
    for opt in options:
        if not opt["needs_rpc_pool"] or opt["rpc_ready"]:
            best_opt = opt
            break
    if best_opt is None:
        best_opt = options[0]
    best_opt["is_best_fit"] = True

    selected = best_opt
    if prefer_model:
        pl = prefer_model.strip().lower()
        for opt in options:
            if pl in (opt["tier_id"].lower(), opt["model_id"].lower(), opt["filename"].lower()):
                selected = opt
                break

    return {
        "hardware": hw,
        "best_model": best_opt,
        "selected_model": selected,
        "options": options,
    }


def recommend_fallback_after_node_drop(
    surviving_participants: list[dict[str, Any]],
    dropped_nodes: list[dict[str, Any]],
    *,
    previous_model: str = "",
    local_installed_models: list[str] | None = None,
) -> dict[str, Any]:
    """Compute safe lower-tier fallback models when one or more mesh nodes drop offline mid-project."""
    rec = recommend_mesh_models(surviving_participants, local_installed_models=local_installed_models)
    # Default fallback should NEVER bog down surviving hardware: prefer an installed safe tier if available
    installed_safe = [o for o in rec["options"] if o["installed"] and not o["needs_rpc_pool"]]
    default_fallback = installed_safe[0] if installed_safe else rec["best_model"]
    dropped_names = [str(d.get("node_name") or d.get("node_id") or "Node") for d in dropped_nodes]

    return {
        "dropped_nodes": dropped_nodes,
        "dropped_names": dropped_names,
        "surviving_hardware": rec["hardware"],
        "previous_model": previous_model,
        "default_fallback_model": default_fallback,
        "recommended_options": rec["options"],
        "message": (
            f"Connection lost to {', '.join(dropped_names)}. "
            f"Remaining online hardware: {rec['hardware']['online_node_count']} node(s), "
            f"{rec['hardware']['total_pooled_ram_gb']} GB RAM. "
            f"Recommended model to continue smoothly: {default_fallback['label']}."
        ),
    }


def build_rpc_endpoint_list(participants: list[dict[str, Any]], self_node_id: str) -> list[str]:
    """Extract reachable `host:port` llama.cpp rpc-server endpoints from trusted online LAN peers."""
    eps: list[str] = []
    for p in participants:
        if p.get("node_id") == self_node_id or p.get("available", True) is False:
            continue
        prof = p.get("compute_profile") or p
        ep = str(prof.get("rpc_endpoint") or p.get("rpc_endpoint") or "").strip()
        if ep and re.fullmatch(r"[a-zA-Z0-9.\-\[\]:]+:\d{2,5}", ep):
            eps.append(ep)
    return eps[:8]
