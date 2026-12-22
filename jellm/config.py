"""Persistent configuration store for jelSI (jel Synaptic Intelligence)."""
from __future__ import annotations

import copy
import json
import socket
import threading
from pathlib import Path
from typing import Any

from .paths import CONFIG_PATH, ensure_directories

def _default_node_name() -> str:
    try:
        host = socket.gethostname().split(".")[0].strip()
        if host and host.lower() not in ("localhost", "unknown"):
            return host[:48]
    except Exception:
        pass
    return "jelSI-Local-Node"


CONFIG_SCHEMA_VERSION = 2

DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": CONFIG_SCHEMA_VERSION,
    "app": {
        "name": "jelSI",
        "edition": "core",  # core | soar | vibe | research (extensible via Edition manifests)
        "host": "127.0.0.1",
        "port": 8420,
        "llama_port": 8421,
        "theme": "dark",
        "color_scheme": "emerald_synaptic",
        "custom_colors": {},
        "saved_palettes": [],
        "ui_mode": "simple",  # simple (beginner-friendly) | advanced (full power-user controls)
        "developer_mode": False,  # Explicit opt-in to unlock Dev Studio (self-diagnostics, self-patching, self-rebuild)
        "code_workspace_dir": "",  # Optional writable jelSI source folder for packaged self-code updates
    },
    "api": {
        "require_auth_on_loopback": False,  # Set True for hardened headless/embedded server deployments
    },
    "hardware": {
        "ram_limit_gb": 16.0,       # Default 16GB, min 8GB, scalable upward if hardware allows
        "storage_limit_gb": 100.0,  # Default 100GB, min 50GB, scalable upward if hardware/external storage allows
        "ram_budget_gb": 16.0,      # Kept synced with ram_limit_gb for backward compatibility
        "storage_budget_gb": 100.0, # Kept synced with storage_limit_gb for backward compatibility
        "context_length": 8192,
        "adaptive_context": True,   # Auto-scale context up to 16K-32K when RAM/VRAM + KIVI KV-quant allow
        "threads": 0,  # 0 = auto (physical/logical - 2, capped cleanly)
        "gpu_layers": -1,  # -1 = auto Vulkan/Metal/CUDA offload with transparent CPU fallback; 0 = CPU only
        "kv_cache_quant": "kivi_q8_q4",  # kivi_q8_q4 (MIT/Stanford asymmetric K=q8_0, V=q4_0) | q8_0 | q4_0 | f16
        "flash_attn": True,         # Flash Attention for lower KV RAM & faster prefill
        "draft_model": "auto",      # auto = auto-pair compatible 0.5B-0.6B draft GGUF when RAM allows | none | filename
        "use_mmap": True,
        "max_tokens": 1536,
        "temperature": 0.65,
        "top_p": 0.9,
        "deep_think_default": False,
        "adaptive_think_gating": True,   # Use /no_think on simple turns, full <think> on math/code/logic (2-3x faster)
        "low_ram_prompt_budget": True,   # Strip old <think> & cap bloated history/context on 8-16GB RAM hosts
        "reasoning_budget": 420,
        "speculative_ngram": "auto",  # auto | none | ngram-map-k | ngram-map-k4v | ngram-simple | ngram-mod
        "persistent_ngram_cache": True,  # Online self-speculative dynamic lookup cache (0 MB VRAM)
        "streaming_keep_tokens": 128,    # MIT HAN Lab StreamingLLM attention sink pinning (--keep)
        "predictive_prewarm_enabled": True,  # UC Berkeley Radix-style typing prefix pre-warming
        "server_slots": 1,               # 1 = laptop default (min RAM); 2 = isolate tool/sandbox slot on 24GB+ hosts
    },
    "model": {
        "assistant_name": "jelSI",
        "active_backend": "llama_cpp",  # llama_cpp | micro_llm | external
        "active_gguf": "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        "active_lora": "",
        "active_external_id": "",
        "system_prompt": (
            "You are jelSI (jel Synaptic Intelligence), a highly capable, hardware-efficient local AI assistant "
            "running privately on the user's machine. Follow every explicit user requirement thoroughly, match "
            "the requested depth and format accurately, and strictly respect all user guardrails and grounded "
            "reference documents."
        ),
    },
    "internet": {
        "enabled": False,  # Strictly offline by default
        "auto_search": False,
        "instructions": (
            "Only use the internet when needed for up-to-date facts or URLs requested by the user. "
            "Cite sources clearly and never upload private local documents to external sites."
        ),
        "allowed_domains": [],  # Empty = all non-blocked domains allowed when internet enabled
        "blocked_domains": ["localhost", "127.0.0.1", "169.254.169.254"],
        "max_results": 5,
        "max_page_chars": 12000,
        "brave_api_key": "",       # Optional Brave Search API key (2,000 free queries/mo)
        "tavily_api_key": "",      # Optional Tavily AI Search API key
        "searxng_url": "",         # Optional self-hosted SearXNG JSON endpoint (e.g. http://localhost:8080)
        "js_scrape_enabled": True, # Use bundled QtWebEngine headless fallback for JS-only SPA pages
        "deep_research_hops": 2,   # 1 = fast single-hop; 2 = follow top authoritative links & chunk-rerank
        "web_cache_ttl_min": 20,   # Short-TTL SQLite web cache for instant follow-up turns
    },
    "agent": {
        "enabled": True,               # Multi-step local tool-calling agent loop (zero cost when idle/simple)
        "max_steps": 15,               # Iterative Plan-Execute-Inspect-Verify budget (with stall guard)
        "workspace_dir": "",           # Optional approved local folder for workspace_list/read/search/patch/test
        "allow_workspace_write": False,# Explicit opt-in before jelSI can modify files in workspace_dir
        "allow_workspace_commands": False, # Explicit opt-in before jelSI can run allowlisted test/dev commands
        "data_sandbox_enabled": True,  # Upgraded offline Python sandbox for CSV/JSON/file/code verification
    },
    "mcp": {
        "enabled": True,
        "servers": [],                 # List of {id, name, transport ('stdio'|'http'), command, args, url, enabled}
    },
    "guardrails": {
        "enabled": True,
        "strict_mode": False,
        "redact_pii_input": True,
        "redact_pii_output": False,
        "block_prompt_injection": True,
        "blocked_topics": [],
        "blocked_keywords": [],
        "blocked_regex": [],
        "custom_rules": [
            "Always follow the user's explicit restrictions and privacy boundaries.",
            "Never claim to have accessed the internet when offline mode is active.",
            "Cite grounded local documents when answering from the Knowledge Base.",
        ],
        "cluster_privacy_filter": True,
    },
    "learning": {
        "grounding_enabled": True,
        "grounding_top_k": 4,
        "gguf_embeddings_enabled": False,
        "adaptive_memory_enabled": True,
        "auto_extract_memory": True,
        "auto_compact_context": True,
        "compact_threshold_pct": 80,
        "neural_reranker_enabled": True,
        "continual_learning_rate": 0.02,
        "smart_routing_enabled": True,
        "code_self_repair_enabled": True,
        "math_sandbox_enabled": True,
        "self_consistency_enabled": True,
        "auto_specialist_switch": False,
    },
    "cluster": {
        "node_name": _default_node_name(),
        "availability_schedule": "When Desktop Active",
        "listen_lan": False,
        "allow_peer_queries": False,
        "allow_knowledge_share": False,
        "require_signed_requests": True,
        "rpc_endpoint": "",
        "rpc_port": 50052,
        "use_mesh_rpc_pool": False,
        "shareable_tags": ["public", "shared"],
    },
}


def _migrate_legacy_branding(data: dict[str, Any]) -> bool:
    changed = False
    if data.get("app", {}).get("name") in ("jeLLM", "jelLM"):
        data["app"]["name"] = "jelSI"
        changed = True
    if data.get("cluster", {}).get("node_name") in ("jeLLM-Local-Node", "jelLM-Local-Node"):
        data["cluster"]["node_name"] = "jelSI-Local-Node"
        changed = True
    sp = data.get("model", {}).get("system_prompt", "")
    if "jel Super Intelligence" in sp:
        data["model"]["system_prompt"] = sp.replace("jel Super Intelligence", "jel Synaptic Intelligence")
        sp = data["model"]["system_prompt"]
        changed = True
    if "You are jelLM (the jel Language Model)" in sp:
        data["model"]["system_prompt"] = sp.replace("You are jelLM (the jel Language Model)", "You are jelSI (jel Synaptic Intelligence)")
        changed = True
    elif "You are jeLLM" in sp:
        data["model"]["system_prompt"] = sp.replace("You are jeLLM", "You are jelSI (jel Synaptic Intelligence)")
        changed = True
    elif "You are jelLM" in sp:
        data["model"]["system_prompt"] = sp.replace("You are jelLM", "You are jelSI (jel Synaptic Intelligence)")
        changed = True
    if data.get("model", {}).get("assistant_name") in ("", None, "jeLLM", "jelLM"):
        data.setdefault("model", {})["assistant_name"] = "jelSI"
        changed = True
    # Upgrade legacy agent.max_steps=4 default to 15 for reliable multi-step tool/self-code loops
    agent_sec = data.get("agent")
    if isinstance(agent_sec, dict):
        if isinstance(agent_sec.get("max_steps"), int) and agent_sec["max_steps"] <= 4:
            agent_sec["max_steps"] = 15
            changed = True
        code_ws = str(data.get("app", {}).get("code_workspace_dir", "") or "").strip()
        if code_ws and not str(agent_sec.get("workspace_dir", "") or "").strip():
            agent_sec["workspace_dir"] = code_ws
            changed = True
    return changed


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def migrate_config(data: dict[str, Any]) -> bool:
    """Idempotent versioned config migration pipeline (v0/v1 -> CONFIG_SCHEMA_VERSION)."""
    changed = _migrate_legacy_branding(data)
    cur_ver = int(data.get("schema_version") or 0)

    if cur_ver < 2:
        # v2: ensure edition selector & structured defaults exist cleanly
        app_sec = data.setdefault("app", {})
        if not str(app_sec.get("edition") or "").strip():
            app_sec["edition"] = "core"
            changed = True
        data["schema_version"] = CONFIG_SCHEMA_VERSION
        changed = True
    return changed


class ConfigStore:
    def __init__(self, path: Path = CONFIG_PATH) -> None:
        ensure_directories()
        self.path = path
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                merged = _deep_merge(DEFAULT_CONFIG, raw)
                if migrate_config(merged):
                    self._save_unlocked(merged)
                return merged
            except Exception:
                pass
        data = copy.deepcopy(DEFAULT_CONFIG)
        self._save_unlocked(data)
        return data

    def _save_unlocked(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def section(self, name: str) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data.get(name, {}))

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._data = _deep_merge(self._data, patch)
            self._save_unlocked(self._data)
            return copy.deepcopy(self._data)

    def set_section(self, name: str, values: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self._data.get(name, {})
            if isinstance(current, dict):
                self._data[name] = _deep_merge(current, values)
            else:
                self._data[name] = copy.deepcopy(values)
            self._save_unlocked(self._data)
            return copy.deepcopy(self._data[name])
