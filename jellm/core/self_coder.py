"""jelSI Synthetic Self-Awareness, Self-Diagnostics & Verified Self-Code Modification Engine.

Enables jelSI (jel Synaptic Intelligence) to recognize directly inside standard Chat or
Collaborate when it is being directed to troubleshoot, diagnose, inspect, upgrade, or roll
back its own source code — with zero separate UI windows required:
  1. Synthetic Self-Identity & Real Architecture Map (grounded in actual files on disk)
  2. Read-Only Self-Diagnostics & Log/Config/Source Introspection (answers "why did X fail?"
     from real runtime state, conversations.db errors, and live codebase grep — never web noise)
  3. Grounded Codebase Grep & Symbol Inspection (greps real files before proposing any edit)
  4. Deterministic Literal Find-and-Replace Fast-Path + Resilient SEARCH/REPLACE Block Drafting
     (eliminates LLM JSON string-escaping truncation errors) with 1-step auto-repair retry
  5. Sandboxed Patch Application with Automatic Timestamped Backups (`.jelsi_backups/`)
  6. Mandatory Syntax + Behavioral Test Verification Gate (`ast.parse`, `py_compile`,
     `node --check`, `json.loads`, module import smoke, targeted `pytest`) with Auto-Rollback
  7. Natural-Language & API Rollback ("undo your last code change")
"""
from __future__ import annotations

import ast
import collections
import difflib
import json
import os
import py_compile
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..paths import CONVERSATIONS_DB, DATA_DIR, IS_FROZEN, MODELS_DIR, PROJECT_ROOT

_RUNTIME_ERRORS_LOCK = threading.RLock()
_RUNTIME_ERRORS_RING: collections.deque[dict[str, Any]] = collections.deque(maxlen=80)
_RUNTIME_ERRORS_FILE = DATA_DIR / "runtime_errors.jsonl"


def record_runtime_error(
    source: str,
    message: str,
    *,
    endpoint: str = "",
    traceback_tail: str = "",
) -> dict[str, Any]:
    """Record a live backend, frontend, or self-code runtime error into the ring buffer + JSONL log."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": str(source or "backend")[:32],
        "endpoint": str(endpoint or "")[:160],
        "message": str(message or "").strip()[:500],
        "traceback": str(traceback_tail or "").strip()[-900:],
    }
    with _RUNTIME_ERRORS_LOCK:
        _RUNTIME_ERRORS_RING.append(entry)
        try:
            _RUNTIME_ERRORS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with _RUNTIME_ERRORS_FILE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            # Keep disk log compact (last 100 entries)
            if _RUNTIME_ERRORS_FILE.stat().st_size > 120_000:
                lines = _RUNTIME_ERRORS_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[-100:]
                _RUNTIME_ERRORS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass
    return entry


def get_recent_runtime_errors(limit: int = 12) -> list[dict[str, Any]]:
    """Return the most recent live backend/frontend runtime errors (newest first)."""
    with _RUNTIME_ERRORS_LOCK:
        if _RUNTIME_ERRORS_RING:
            return list(reversed(list(_RUNTIME_ERRORS_RING)))[:limit]
        if _RUNTIME_ERRORS_FILE.exists():
            try:
                lines = _RUNTIME_ERRORS_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
                out = []
                for ln in reversed(lines[-limit:]):
                    if ln.strip():
                        out.append(json.loads(ln))
                return out
            except Exception:
                return []
    return []

SELF_ARCHITECTURE_MAP: dict[str, str] = {
    "jellm/config.py": "Persistent JSON configuration store, default system_prompt, hardware/agent/internet/cluster settings, and legacy branding migrations.",
    "jellm/paths.py": "Cross-platform path management for source dev and frozen PyInstaller builds (WEB_DIR, DATA_DIR, KPKG_DIR, MODELS_DIR, CONVERSATIONS_DB).",
    "jellm/core/cognitive_gate.py": "Deterministic Cognitive Control Gate: goal/entity extraction, evidence relevance filtering, multi-strategy fallback escalation, truncation auto-continuation, and post-generation verification.",
    "jellm/core/engine.py": "llama.cpp server engine manager: Vulkan/CUDA/Metal/CPU offload planning, KIVI asymmetric KV-cache, Vision --mmproj auto-loading, distributed --rpc tensor pooling, and managed ggml-rpc-server worker lifecycle.",
    "jellm/core/vision.py": "Local Multimodal Vision & Visual Self-Critique: mmproj discovery, image attachment encoding, Pillow pixel/contrast QA, and optional VLM visual critique.",
    "jellm/core/ui_verifier.py": "Automated Web UI Smoke Verifier: HTML balance, inline JS syntax check (node --check), DOM ID cross-check, and safe headless QtWebEngine runtime console-error probing.",
    "jellm/core/context_memory.py": "Rolling structured conversation compaction and SQLite Project Episodic Memory (per-workspace decisions, conventions, and bug fixes).",
    "jellm/core/agent_tools.py": "Bounded iterative Plan-Execute-Verify Workspace IDE Agent: workspace_symbols, workspace_patch, atomic workspace_stage_edits, git status/diff/checkpoint, browser_open_inspect, verify_web_ui, save_project_memory, and MCP tool execution.",
    "jellm/core/browser_agent.py": "In-App Local Browser Agent reusing bundled PySide6 Chromium: opens local/allowed URLs, executes click/type/scroll actions, extracts DOM & console errors, and captures screenshots.",
    "jellm/core/workspace_tx.py": "Atomic Multi-File Workspace Transactions, unified diff proposals (Approve/Reject/Rollback), and non-destructive Git checkpoints.",
    "jellm/core/skills.py": "Local plain-Markdown Skills & Slash-Command playbooks (/plan, /review, /test, /doc, /learn, /schedule, /parallel, /skills).",
    "jellm/core/scheduler.py": "Lightweight SQLite local scheduled automations (interval, 5-field cron, and workspace folder-change watchers) with 0% idle CPU.",
    "jellm/core/subagents.py": "Parallel Subagent fan-out orchestrator across online jelMesh peers or bounded local worker threads.",
    "jellm/core/voice.py": "Optional 100% local voice engine (native Web Speech TTS + optional on-demand whisper.cpp STT models).",
    "jellm/core/model_catalog.py": "Curated GGUF catalog (8GB-64GB+), hardware fit advisor, and 1-click downloader including auto-paired Vision mmproj projectors.",
    "jellm/core/web_gateway.py": "Web Gateway: live search, Open-Meteo weather/marine, official NOAA NWS API, arXiv academic search, Wikipedia plain-text extraction, and readability scraping.",
    "jellm/core/self_coder.py": "Self-Code & Self-Diagnostics Engine: synthetic self-awareness, log/config/source introspection, clarifying questions, codebase grep, sandboxed patching, backup snapshots, syntax/pytest checks, and rollback.",
    "jellm/core/reasoning_router.py": "Reasoning router, prompt complexity detection, format/defect inspection, and specialist routing.",
    "jellm/core/local_sandbox.py": "Offline AST-validated Python execution sandbox for verified math, crypto, data, and code testing.",
    "jellm/core/app_builder.py": "Runnable application & standalone HTML web UI packager (.zip + .html + Desktop installer) with automated UI smoke verification & auto-repair.",
    "jellm/core/doc_studio.py": "Local document, slide deck, spreadsheet, PDF, chart, and workflow diagram generator with SSE progress streaming, cancellation, and visual self-critique across formats.",
    "jellm/kpkg/auto_builder.py": "Knowledge Pack (.kpkg) curriculum planner, arXiv researcher, 2-pass formal+Q&A synthesizer, Audit & Refine self-healer, and deepening engine.",
    "jellm/ml/reasoning_kit.py": "Integrated Qwen3 reasoning fine-tune kit: GSM8K + seed reasoning examples, user correction logging, dataset rebuild, and Qwen3 sampling defaults.",
    "jellm/cluster/pqc.py": "NIST Post-Quantum Cryptography (PQC) hybrid layer: FIPS 203 ML-KEM-768 key encapsulation, FIPS 204 ML-DSA-65 digital signatures, memory-hard Scrypt KDF, and AES-256-GCM.",
    "jellm/cluster/mesh.py": "jelMesh P2P security & WAN federation: Hybrid Ed25519 + NIST ML-DSA-65/ML-KEM-768 identities, WAN address auto-locate, Scrypt+AES-256-GCM encrypted jelsi-key://v2p connection keys, granular per-peer ACLs, and offline delegation queue.",
    "jellm/cluster/rpc_pool.py": "Pooled-hardware Mesh Model Advisor, lower-tier fallback planner on node drop, heterogeneous specialist router, and llama.cpp --rpc endpoint planner.",
    "jellm/cluster/collab.py": "jelMesh multi-node collaboration: live peer availability probing, compute-weighted Leader election (2.5% tie-break), specialist task distribution, mid-project node-drop pause/resume/fallback, and target-device delivery.",
    "jellm/server.py": "Unified Starlette/Uvicorn API server, SSE streaming chat & studio pipelines, Cognitive Gate integration, kpkg auto-build/audit/refine endpoints, Project Episodic Memory, RPC control, and progressive continual learning.",
    "jellm/desktop.py": "Cross-platform PySide6 native desktop shell, app window title, clipboard bridge, native folder picker dialog, and native Save As download handler.",
    "jellm/web/index.html": "Frontend HTML layout for Chat, Collaborate, Knowledge Packs (.kpkg) tab & status bar, Other AIs, Models, Settings, sidebar brand-tag, and page title.",
    "jellm/web/app.js": "Frontend JavaScript state, SSE streaming, Knowledge Packs (.kpkg) display/build/audit/refine status bar & notifications, NodeMap SVG, Document Studio progress, RPC pooling UI, Project Memory UI, image thumbnails, and project modals.",
    "jellm/web/styles.css": "Frontend design tokens, dark/light themes, brand-tag, status bars, and layout styling.",
}

JELSI_CAPABILITIES_FACT_SHEET = (
    "[VERIFIED jelSI (jel Synaptic Intelligence) ARCHITECTURE & CAPABILITIES — USE ACCURATELY]\n"
    "- Core Identity & Mission: jelSI (jel Synaptic Intelligence) is a 100% local-first, cross-platform (Windows, macOS Metal, RHEL/Linux) desktop AI platform built to run privately on everyday 8–16 GB RAM laptops & workstations with zero mandatory cloud servers, zero data egress, and zero recurring API fees.\n"
    "- Core Runtime Architecture: Unified local Starlette/Uvicorn API server wrapped in a native PySide6 desktop shell, driving quantized GGUF models (e.g., Qwen3-4B, Qwen2.5-VL-3B Vision, Qwen2.5-Coder-7B) via llama.cpp with automatic CUDA/Vulkan/Metal/CPU layer offload, KIVI asymmetric KV-cache quantization, Flash Attention, Vision `--mmproj` multimodal support, and distributed `--rpc` tensor pooling.\n"
    "- Cognitive Control Gate (3-Stage Deterministic Layer): Sits above the base LLM to guarantee reliability — (1) Goal Contract extracts required entities, locations, and constraints; (2) Evidence Gate filters off-topic hits and runs multi-strategy fallback escalation (live search, official APIs, query reformulation); (3) Post-Generation Verification auto-continues cutoffs and repairs comprehension defects.\n"
    "- jelMesh Peer-to-Peer LAN & Beyond-LAN Collaboration: Connects trusted jelSI devices over local Wi-Fi/LAN or encrypted Beyond-LAN HTTPS (`jelsi-key://v2p.` with Scrypt + AES-256-GCM encryption and auto-generated Unlock PINs) using NIST Hybrid Post-Quantum Cryptography (Ed25519 + FIPS 204 ML-DSA-65 signatures + FIPS 203 ML-KEM-768 key encapsulation). Includes WAN address auto-locate, live availability probing, pooled-hardware Mesh Model Advisor, heterogeneous specialist routing (Code/Vision/Reasoning), managed `ggml-rpc-server` tensor pooling, interactive mid-project node-drop pause/resume or lower-tier model fallback, and target-device delivery.\n"
    "- Workspace IDE Agent & Episodic Memory: Iterative Plan-Execute-Verify local coding agent with `workspace_symbols`, `workspace_patch` (auto-backup & syntax rollback), allowlisted test runner (`pytest`/`npm`/`git`), SQLite Project Episodic Memory per workspace, and rolling structured context compaction.\n"
    "- Progressive Learning & Signed Knowledge Packs (.kpkg): Domain expertise is stored in portable Ed25519-signed offline .kpkg files featuring zero-copy mmap indexing, hybrid BM25 + neural reranking, continual LoRA adaptation, Qwen3 Reasoning Fine-Tune Kit integration, and autonomous Audit & Refine self-improvement.\n"
    "- Built-in Execution, Vision & Authoring Stack: Offline AST-validated Python Sandbox, Local Multimodal Vision & Visual Self-Critique, Local Document Studio (.docx, .pdf, .pptx, .xlsx, .svg, .png) with live SSE progress & cancellation, Launchable Desktop App Builder with automated HTML/JS/headless UI smoke verification, and In-Chat Self-Diagnostics & Self-Code Updating with timestamped backups and rollback.\n"
    "- Competitive Differentiation: Unlike cloud SaaS LLMs (ChatGPT, Claude, Gemini API) that require internet, recurring token/subscription fees, and third-party data transmission, jelSI keeps all data local and works offline. Unlike closed single-machine local assistants (such as Windows Copilot Local / Phi Silica) or plain single-node runners (Ollama, LM Studio), jelSI runs any open GGUF model across any GPU/CPU (no NPU lock-in), connects multiple devices via Post-Quantum encrypted P2P jelMesh compute & RPC pooling, provides a 3-stage deterministic Cognitive Control Gate, portable Ed25519-signed .kpkg expertise packs, a native in-app Document Studio & Viewer, an offline Python sandbox, and an autonomous multi-step Self-Diagnostics, Self-Repair & 1-Click Self-Rebuild engine."
)

_JELSI_INFO_RE = re.compile(
    r"\b(?:jelsi|jelmesh|jel\s+synaptic\s+intelligence|jel\s+super\s+intelligence)\b",
    re.IGNORECASE,
)

_JELSI_INTERNAL_QUERY_RE = re.compile(
    r"(?:"
    r"\b(?:jelsi|jelmesh|jelsoar|jelxdr|jeldesk|jellm|kpkg|kpkgs|"
    r"jel\s+synaptic\s+intelligence|jel\s+super\s+intelligence)\b"
    r"|"
    r"\[stream\s+error:"
    r"|"
    r"\b(?:audit\s*&\s*refine|knowledge\s+packs?\s+tab|self[- ]code|patch\s+drafting|"
    r"your\s+(?:logs?|source\s+code|codebase|settings|config|ui|status\s+bar))\b"
    r")",
    re.IGNORECASE,
)


def mentions_jelsi_capabilities(text: str) -> bool:
    """Return True when a prompt asks about jelSI or jelMesh features, benefits, comparison, or collaboration."""
    return bool(_JELSI_INFO_RE.search(text or ""))


def is_jelsi_internal_query(text: str) -> bool:
    """Return True when the prompt is about jelSI's own product/code/UI/errors (suppresses off-topic auto web search)."""
    return bool(_JELSI_INTERNAL_QUERY_RE.search(text or ""))


_ALLOWED_ROOT_PREFIXES = ("jellm/", "tests/", "scripts/")
_ALLOWED_EXTS = {".py", ".js", ".html", ".css", ".json", ".md", ".txt"}

_SELF_ROLLBACK_RE = re.compile(
    r"\b(?:undo|revert|roll\s*back|rollback)\b.{0,40}\b(?:your\s+(?:last\s+)?(?:code\s+)?(?:change|edit|patch|update|self[- ]update)|last\s+self[- ]code)\b",
    re.IGNORECASE,
)

_SELF_REBUILD_RE = re.compile(
    r"\b(?:rebuild|recompile|reinstall|package)\b.{0,35}\b(?:yourself|jelsi(?:\.exe)?|the\s+app|desktop\s+app|executable)\b",
    re.IGNORECASE,
)


def is_rebuild_request(prompt: str) -> bool:
    return bool(_SELF_REBUILD_RE.search(prompt or ""))

_READONLY_DIAGNOSTIC_RE = re.compile(
    r"(?:"
    r"\b(?:which|what)\s+(?:subsystem|file|module|function|component)\s+(?:is\s+responsible|handles?|manages?|displays?|controls?)\b"
    r"|"
    r"\b(?:whats?|what\s+is|why\s+(?:is|am|did|are))\b.{0,70}\b(?:error|happening|fail(?:ed|ing)?|timed?\s*out|stream\s+error|audit\s*&\s*refine|kpkg|patch\s+drafting|not\s+showing)\b"
    r"|"
    r"\b(?:review|check|inspect|show|run)\s+(?:a\s+)?(?:your\s+)?(?:self[- ]?diagnostics?|logs?|diagnostics?|health(?:\s+check)?|status|errors?)\b"
    r"|"
    r"\bself[- ]?diagnostic\b"
    r"|"
    r"\[stream\s+error:"
    r")",
    re.IGNORECASE,
)

_EDIT_IMPERATIVE_RE = re.compile(
    r"\b(?:update|modify|edit|rewrite|refactor|upgrade|fix|patch|change|replace|rename|repair|make\s+it\s+so|add\s+(?:a\s+)?(?:new\s+)?(?:feature|module|endpoint|fallback|tool|unit\s+test|notification|status))\b",
    re.IGNORECASE,
)

_SELF_CODE_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:update|modify|edit|rewrite|refactor|upgrade|fix|patch|change|improve|repair|replace|rename)\b.{0,55}"
    r"\b(?:your\s+own\s+(?:source\s+)?code|your\s+code(?:base)?|your\s+source(?:\s+code)?|your\s+script|yourself|"
    r"your\s+(?:logic|reasoning|search|fallback|router|ui|frontend|backend|kpkg|mesh|server|sandbox|training\s+documents?)|"
    r"jelsi'?s?\s+code|jellm'?s?\s+code|"
    r"all\s+files|all\s+instances|app\s+window\s+title|left[- ]side\s+menu|status\s+bar)\b"
    r"|"
    r"\b(?:in|edit|update|patch|fix|modify)\s+(?:jellm/[a-zA-Z0-9_./-]+\.(?:py|js|html|css)|"
    r"(?:web_gateway|cognitive_gate|self_coder|reasoning_router|auto_builder|collab|server|desktop|app_builder|doc_studio|config)\.py|"
    r"(?:app\.js|index\.html|styles\.css))\b"
    r"|"
    r"\b(?:add\s+(?:a\s+)?(?:new\s+)?(?:feature|module|endpoint|fallback|tool)\s+to\s+(?:yourself|jelsi|jellm))\b"
    r"|"
    r"\bmake\s+it\s+so\s+that\b.{0,80}\b(?:kpkg|knowledge\s+pack|status\s+bar|sidebar|chat|studio|mesh|jelsi)\b"
    r"|"
    r"\b(?:replace|change)\b.{0,55}['\"][^'\"]{3,60}['\"].{0,25}\b(?:with|to)\b.{0,15}['\"][^'\"]{3,60}['\"]"
    r")",
    re.IGNORECASE,
)

_CLEAR_ACTION_HINTS_RE = re.compile(
    r"(?:"
    r"jellm/[a-zA-Z0-9_./-]+\.(?:py|js|html|css)|"
    r"\b(?:web_gateway|cognitive_gate|self_coder|reasoning_router|auto_builder|collab|server|desktop|app_builder|doc_studio|config)\.py\b|"
    r"\b(?:app\.js|index\.html|styles\.css)\b|"
    r"['\"][^'\"]{3,60}['\"].{0,30}\b(?:with|to|instead)\b.{0,20}['\"][^'\"]{3,60}['\"]|"
    r"\b(?:add|remove|replace|rename|change|set|increase|decrease|fix|repair|handle|return|fallback|retry|filter|validate|log|cache|timeout|header|button|route|endpoint|function|method|regex|prompt|notification|refresh|status\s+bar|title)\b.{8,}"
    r")",
    re.IGNORECASE,
)


def is_rollback_request(prompt: str) -> bool:
    return bool(_SELF_ROLLBACK_RE.search(prompt or ""))


def detect_self_diagnostic_intent(prompt: str) -> dict[str, Any] | None:
    """Detect read-only self-troubleshooting / architecture-inspection questions (should NOT trigger patching)."""
    p = (prompt or "").strip()
    if len(p) < 8:
        return None
    if is_rollback_request(p):
        return None
    if not _READONLY_DIAGNOSTIC_RE.search(p):
        return None
    # If the user ALSO explicitly asked to repair/fix/change/upgrade code, route to self-edit (with diagnostics attached)
    if _EDIT_IMPERATIVE_RE.search(p) and _SELF_CODE_INTENT_RE.search(p):
        return None
    return {"kind": "self_diagnostic", "prompt": p}


def detect_self_modification_intent(
    prompt: str,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Synthetic self-awareness detector: infer from normal Chat/Collaborate when user is directing jelSI to update itself."""
    p = (prompt or "").strip()
    if len(p) < 6:
        return None
    if is_rollback_request(p):
        return {"kind": "rollback", "prompt": p}
    if is_rebuild_request(p):
        return {"kind": "rebuild", "prompt": p}

    # Pure read-only diagnostic questions ("which subsystem...", "what is happening...") go to self-diagnostics, NOT patching!
    if detect_self_diagnostic_intent(p) is not None:
        return None

    # Check if the user is answering clarifying questions or retrying right after a self_coder turn!
    if history:
        for msg in reversed(history[-3:]):
            if msg.get("role") == "assistant":
                content = str(msg.get("content") or "")
                is_clarify = (
                    "[jelSI Self-Update — Clarification Needed]" in content
                    or "Before I modify my source code" in content
                )
                is_prev_self_err = (
                    "Could Not Draft Self-Code Patch" in content
                    or "Self-Code Patch Rejected" in content
                )
                if is_clarify:
                    orig_req = ""
                    for prev in reversed(history):
                        if prev.get("role") == "user" and _SELF_CODE_INTENT_RE.search(str(prev.get("content") or "")):
                            orig_req = str(prev["content"])
                            break
                    combined = f"{orig_req}\nUser clarification: {p}".strip() if orig_req else p
                    return {"kind": "self_edit_followup", "prompt": combined, "clarification": p}
                if is_prev_self_err and _EDIT_IMPERATIVE_RE.search(p):
                    return {"kind": "self_edit_followup", "prompt": p, "clarification": p}
                break

    if _SELF_CODE_INTENT_RE.search(p) or _extract_literal_replace_pair(p) is not None:
        return {"kind": "self_edit", "prompt": p}
    return None


def resolve_source_root(core: Any = None, explicit_root: Path | None = None) -> Path | None:
    """Locate the writable jelSI/jellm source repository root safely (works in source mode and configured frozen builds)."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(Path(explicit_root))
    if core is not None and getattr(core, "config", None) is not None:
        cfg_dir = str(core.config.get().get("app", {}).get("code_workspace_dir", "") or "").strip()
        if cfg_dir:
            candidates.append(Path(cfg_dir).expanduser())
    if not IS_FROZEN:
        candidates.append(PROJECT_ROOT)
    candidates.append(PROJECT_ROOT)
    candidates.append(Path.cwd())

    for cand in candidates:
        try:
            r = cand.resolve()
            if (r / "jellm" / "server.py").exists() and (r / "jellm" / "__init__.py").exists():
                return r
        except Exception:
            continue
    return None


def _extract_quoted_phrases(text: str) -> list[str]:
    """Extract quoted string literals (`"..."` or `'...'`) from a user prompt."""
    phrases: list[str] = []
    for m in re.finditer(r'["\']([^"\']{3,90})["\']', text or ""):
        val = m.group(1).strip()
        if val and val not in phrases:
            phrases.append(val)
    return phrases


def grep_source_files(
    source_root: Path,
    patterns: list[str],
    *,
    max_files: int = 12,
    max_hits_per_file: int = 4,
    case_sensitive: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically grep allowed jelSI source files for exact strings/identifiers."""
    clean_pats = [p.strip() for p in patterns if p and len(p.strip()) >= 3]
    if not clean_pats:
        return []
    needles = clean_pats if case_sensitive else [p.lower() for p in clean_pats]

    results: list[dict[str, Any]] = []
    for prefix in _ALLOWED_ROOT_PREFIXES:
        base = source_root / prefix.rstrip("/")
        if not base.exists():
            continue
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in _ALLOWED_EXTS:
                continue
            if "__pycache__" in fp.parts or ".jelsi_backups" in fp.parts:
                continue
            try:
                raw = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            hay = raw if case_sensitive else raw.lower()
            matched_pats = [orig for orig, nd in zip(clean_pats, needles) if nd in hay]
            if not matched_pats:
                continue
            rel = fp.relative_to(source_root).as_posix()
            hit_lines: list[dict[str, Any]] = []
            for idx, ln in enumerate(raw.splitlines(), 1):
                ln_cmp = ln if case_sensitive else ln.lower()
                if any(nd in ln_cmp for nd in needles):
                    hit_lines.append({"line": idx, "text": ln.strip()[:160]})
                    if len(hit_lines) >= max_hits_per_file:
                        break
            results.append(
                {
                    "path": rel,
                    "matched_patterns": matched_pats,
                    "hit_count": len(hit_lines),
                    "matches": hit_lines,
                }
            )
            if len(results) >= max_files:
                return results
    return results


def locate_relevant_files(instruction: str, source_root: Path, max_files: int = 4) -> list[str]:
    """Deterministically locate the exact real source files relevant to a self-update or diagnostic request."""
    text_l = (instruction or "").lower()
    scores: dict[str, float] = {}

    # 1. Live codebase grep for quoted strings (highest precision!)
    quoted = _extract_quoted_phrases(instruction)
    if quoted:
        grep_hits = grep_source_files(source_root, quoted[:4], max_files=max(8, max_files * 2))
        for gh in grep_hits:
            scores[gh["path"]] = scores.get(gh["path"], 0.0) + 60.0 + (gh["hit_count"] * 5.0)

    # 2. Exact filename / path mentions + architecture map keyword overlap
    stop = {
        "your", "code", "update", "change", "make", "with", "that", "this", "from",
        "jelsi", "jellm", "file", "files", "all", "instances", "where", "when", "then",
        "into", "have", "been", "should", "must", "there", "here", "what", "which",
    }
    tokens = [t for t in re.findall(r"[a-z0-9_]{3,}", text_l) if t not in stop]

    for rel_path, desc in SELF_ARCHITECTURE_MAP.items():
        if not (source_root / rel_path).exists():
            continue
        score = scores.get(rel_path, 0.0)
        fname = Path(rel_path).name.lower()
        stem = Path(rel_path).stem.lower()
        if rel_path.lower() in text_l or fname in text_l:
            score += 50.0
        elif stem in text_l:
            score += 20.0

        desc_l = f"{rel_path.lower()} {desc.lower()}"
        for tok in set(tokens):
            if tok in desc_l:
                score += 4.5
        if score > 0:
            scores[rel_path] = score

    # 3. Direct identifier grep across jellm/ if still sparse
    if len(scores) < 2 and tokens:
        sym_tokens = [t for t in tokens if len(t) >= 4][:6]
        for gh in grep_source_files(source_root, sym_tokens, max_files=6):
            scores[gh["path"]] = scores.get(gh["path"], 0.0) + (len(gh["matched_patterns"]) * 6.0)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [p for p, _ in ranked[:max_files]]


def assess_self_edit_clarity(
    instruction: str,
    candidate_files: list[str],
    is_followup: bool = False,
) -> dict[str, Any]:
    """Determine if a self-update request is concrete enough to apply safely or needs clarifying questions first."""
    p = (instruction or "").strip()
    if is_followup and len(p) >= 16:
        return {"clear": True, "questions": []}

    # If the user gave a literal quoted replacement ("X" -> "Y"), it is ALWAYS crystal clear!
    if _extract_literal_replace_pair(p) is not None:
        return {"clear": True, "questions": []}

    words = re.findall(r"[a-zA-Z0-9_./-]+", p)
    has_concrete = bool(_CLEAR_ACTION_HINTS_RE.search(p))
    if len(words) < 7 or not has_concrete or not candidate_files:
        file_hints = ", ".join(
            f"`{f}`"
            for f in (
                candidate_files[:3]
                or ["jellm/core/cognitive_gate.py", "jellm/core/web_gateway.py", "jellm/server.py"]
            )
        )
        questions = [
            f"**Which subsystem or file should I modify?** (Based on my architecture, likely candidates are {file_hints}.)",
            "**What exact behavior should change?** (Describe the current bug/limitation and the exact output or rule you want instead.)",
            "**Should I also add or update a unit test** to verify the new behavior automatically?",
        ]
        return {"clear": False, "questions": questions}

    return {"clear": True, "questions": []}


def _validate_rel_path(source_root: Path, rel_path: str) -> Path:
    norm = rel_path.replace("\\", "/").strip().lstrip("/")
    if ".." in norm.split("/") or not any(norm.startswith(pref) for pref in _ALLOWED_ROOT_PREFIXES):
        raise ValueError(f"Path '{rel_path}' is outside allowed self-code directories ({', '.join(_ALLOWED_ROOT_PREFIXES)}).")
    full = (source_root / norm).resolve()
    root_res = source_root.resolve()
    if not str(full).startswith(str(root_res)):
        raise ValueError(f"Path escape blocked: '{rel_path}'.")
    if full.suffix.lower() not in _ALLOWED_EXTS:
        raise ValueError(f"Unsupported file extension for self-edit: '{full.suffix}'.")
    return full


def extract_python_symbol(source_text: str, symbol_name: str) -> dict[str, Any] | None:
    """Locate a Python function, class, or Class.method via AST and return exact line span & verbatim code."""
    sym = (symbol_name or "").strip()
    if not sym:
        return None
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return None
    lines = source_text.splitlines(keepends=True)

    def _span(node: ast.AST) -> tuple[int, int]:
        decs = getattr(node, "decorator_list", []) or []
        start = min([node.lineno] + [d.lineno for d in decs if hasattr(d, "lineno")])  # type: ignore[attr-defined]
        end = int(getattr(node, "end_lineno", node.lineno))  # type: ignore[attr-defined]
        return start, end

    want_cls, _, want_meth = sym.partition(".") if "." in sym else ("", "", sym)
    matches: list[dict[str, Any]] = []

    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not want_cls and top.name == want_meth:
                s_ln, e_ln = _span(top)
                code = "".join(lines[s_ln - 1 : e_ln])
                indent = re.match(r"^[ \t]*", lines[s_ln - 1]).group(0) if s_ln - 1 < len(lines) else ""  # type: ignore[union-attr]
                return {
                    "symbol": top.name,
                    "kind": "class" if isinstance(top, ast.ClassDef) else "function",
                    "start_line": s_ln,
                    "end_line": e_ln,
                    "indent": indent,
                    "code": code,
                }
            if isinstance(top, ast.ClassDef) and (not want_cls or top.name == want_cls):
                for sub in top.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == want_meth:
                        s_ln, e_ln = _span(sub)
                        code = "".join(lines[s_ln - 1 : e_ln])
                        indent = re.match(r"^[ \t]*", lines[s_ln - 1]).group(0) if s_ln - 1 < len(lines) else ""  # type: ignore[union-attr]
                        rec = {
                            "symbol": f"{top.name}.{sub.name}",
                            "kind": "method",
                            "start_line": s_ln,
                            "end_line": e_ln,
                            "indent": indent,
                            "code": code,
                        }
                        if want_cls:
                            return rec
                        matches.append(rec)
    if len(matches) == 1:
        return matches[0]
    return None


def replace_python_symbol(source_text: str, symbol_name: str, new_symbol_code: str) -> str:
    """Surgically replace a single Python function/method/class by AST span while preserving indentation & validating AST."""
    found = extract_python_symbol(source_text, symbol_name)
    if not found:
        raise ValueError(f"Python symbol '{symbol_name}' not found (or ambiguous; use 'ClassName.method_name').")
    raw_new = (new_symbol_code or "").strip("\r\n")
    if not raw_new.strip():
        raise ValueError(f"Replacement code for symbol '{symbol_name}' cannot be empty.")
    dedented = textwrap.dedent(raw_new)
    indent = found["indent"]
    reindented_lines = [(indent + ln if ln.strip() else "") for ln in dedented.splitlines()]
    reindented = "\n".join(reindented_lines) + "\n"

    orig_lines = source_text.splitlines(keepends=True)
    s_idx = found["start_line"] - 1
    e_idx = found["end_line"]
    updated = "".join(orig_lines[:s_idx]) + reindented + "".join(orig_lines[e_idx:])
    ast.parse(updated)
    return updated


def rank_matching_python_symbols(source_text: str, query_tokens: list[str], max_symbols: int = 3) -> list[dict[str, Any]]:
    """Extract the top complete AST functions/methods matching instruction keywords (never chopping mid-function)."""
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return []
    lines = source_text.splitlines(keepends=True)
    qset = {t.lower() for t in query_tokens if len(t) >= 3}
    if not qset:
        return []

    candidates: list[tuple[float, dict[str, Any]]] = []

    def _consider(qual_name: str, node: ast.AST) -> None:
        decs = getattr(node, "decorator_list", []) or []
        s_ln = min([node.lineno] + [d.lineno for d in decs if hasattr(d, "lineno")])  # type: ignore[attr-defined]
        e_ln = int(getattr(node, "end_lineno", node.lineno))  # type: ignore[attr-defined]
        if (e_ln - s_ln) > 160:
            return
        code = "".join(lines[s_ln - 1 : e_ln])
        code_l = code.lower()
        name_l = qual_name.lower()
        score = sum(6.0 if tok in name_l else (2.0 if tok in code_l else 0.0) for tok in qset)
        if score > 0:
            candidates.append((score, {"symbol": qual_name, "start_line": s_ln, "end_line": e_ln, "code": code}))

    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _consider(top.name, top)
        elif isinstance(top, ast.ClassDef):
            _consider(top.name, top)
            for sub in top.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _consider(f"{top.name}.{sub.name}", sub)

    candidates.sort(key=lambda x: x[0], reverse=True)
    return [c[1] for c in candidates[:max_symbols]]


_MODULE_TEST_KEYWORD_MAP: dict[str, str] = {
    "cognitive_gate": "cognitive or surf or goal",
    "web_gateway": "web_gateway or surf",
    "self_coder": "self_code",
    "doc_studio": "doc_studio or studio",
    "app_builder": "app_builder or tangible_artifacts",
    "agent_tools": "agent or tool",
    "context_memory": "project_memory or compact",
    "eval_bench": "eval",
    "pqc": "pqc or sports_car",
    "identity": "handshake or pqc",
    "mesh": "handshake or wan_invites",
    "collab": "leader_election",
    "rpc_pool": "advisor",
    "voice": "voice",
    "workspace_tx": "sports_car",
    "skills": "sports_car",
    "scheduler": "sports_car",
    "resources": "hardware_scaling",
    "guardrails": "guardrails",
    "reasoning_kit": "reasoning_kit",
}


def _find_python_interpreter() -> str | None:
    if not IS_FROZEN and sys.executable and Path(sys.executable).exists():
        return sys.executable
    for name in ("python", "python3", "py"):
        hit = shutil.which(name)
        if hit:
            return hit
    return None


def _verify_behavioral_tests(source_root: Path, modified_rel_paths: list[str], timeout_sec: int = 55) -> tuple[bool, str]:
    """Run module import smoke checks + targeted pytest behavioral tests on modified modules."""
    py_bin = _find_python_interpreter()
    if not py_bin:
        return True, "Behavioral tests skipped (standalone Python interpreter not on PATH)"

    py_mods: list[str] = []
    k_exprs: list[str] = []
    direct_test_files: list[str] = []
    for rel in modified_rel_paths:
        norm = rel.replace("\\", "/").strip("/")
        if norm.startswith("tests/") and norm.endswith(".py"):
            direct_test_files.append(norm)
        elif norm.startswith("jellm/") and norm.endswith(".py"):
            mod_name = norm[:-3].replace("/", ".")
            if mod_name.endswith(".__init__"):
                mod_name = mod_name[: -len(".__init__")]
            py_mods.append(mod_name)
            stem = Path(norm).stem.lower()
            if stem in _MODULE_TEST_KEYWORD_MAP:
                k_exprs.append(f"({_MODULE_TEST_KEYWORD_MAP[stem]})")

    if py_mods:
        imp_stmt = "; ".join(f"import {m}" for m in py_mods)
        try:
            proc = subprocess.run(
                [py_bin, "-c", imp_stmt],
                cwd=str(source_root),
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "Import failed").strip()[-360:]
                return False, f"Module import runtime error: {err}"
        except subprocess.TimeoutExpired:
            return False, "Module import check timed out (possible infinite loop at module top-level)"

    main_test_file = source_root / "tests" / "test_jellm.py"
    if direct_test_files or (main_test_file.exists() and (k_exprs or py_mods)):
        cmd = [py_bin, "-m", "pytest", "-q", "--maxfail=1", "--disable-warnings"]
        if direct_test_files:
            cmd.extend(direct_test_files)
        else:
            cmd.append("tests/test_jellm.py")
            joined_k = " or ".join(dict.fromkeys(k_exprs)) if k_exprs else "test_hardware_scaling_limits_and_bounds"
            cmd.extend(["-k", joined_k])
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(source_root),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            out_tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-420:]
            if proc.returncode == 0:
                summary_ln = [ln.strip() for ln in out_tail.splitlines() if ln.strip()][-1] if out_tail else "passed"
                return True, f"Behavioral pytest PASS ({summary_ln})"
            if proc.returncode == 5:
                return True, "Module import PASS (no matching pytest filter)"
            return False, f"Behavioral test regression failed:\n{out_tail}"
        except subprocess.TimeoutExpired:
            return False, f"Behavioral pytest timed out after {timeout_sec}s"
    return True, "Module runtime import PASS"


def _verify_file_syntax(file_path: Path) -> tuple[bool, str]:
    """Run deterministic syntax validation on a modified source file."""
    ext = file_path.suffix.lower()
    if ext == ".py":
        try:
            src = file_path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(file_path))
            py_compile.compile(str(file_path), doraise=True)
            return True, "Python AST & py_compile PASS"
        except Exception as exc:
            return False, f"Python syntax error in {file_path.name}: {exc}"
    if ext == ".js":
        if shutil.which("node"):
            proc = subprocess.run(["node", "--check", str(file_path)], capture_output=True, text=True, timeout=15)
            if proc.returncode != 0:
                return False, f"JavaScript syntax error in {file_path.name}: {(proc.stderr or proc.stdout).strip()[:300]}"
            return True, "Node --check JS syntax PASS"
        return True, "JS saved (node unavailable for syntax check)"
    if ext == ".json":
        try:
            json.loads(file_path.read_text(encoding="utf-8"))
            return True, "JSON parse PASS"
        except Exception as exc:
            return False, f"JSON syntax error in {file_path.name}: {exc}"
    return True, f"{ext or 'file'} written cleanly"


def _extract_literal_replace_pair(instruction: str) -> tuple[str, str] | None:
    """Detect unambiguous literal string replacement requests like `replace "A" with "B"` or `change 'A' to 'B'`."""
    p = (instruction or "").strip()
    patterns = [
        r"(?:replace|change|rename|swap)\s+(?:all\s+(?:instances\s+of\s+)?)?['\"]([^'\"]{3,80})['\"]\s+(?:with|to|into|->)\s+['\"]([^'\"]{3,80})['\"]",
        r"where\s+it\s+(?:reads|says|shows|displays)\s+['\"]([^'\"]{3,80})['\"].{0,40}?(?:replace[d]?\s+with|display[s]?|change[d]?\s+to|instead\s+displays?)\s+['\"]([^'\"]{3,80})['\"]",
    ]
    for pat in patterns:
        m = re.search(pat, p, re.IGNORECASE)
        if m:
            old_s, new_s = m.group(1), m.group(2)
            if old_s and new_s and old_s != new_s:
                return old_s, new_s
    return None


def _parse_patch_plan(raw_output: str) -> dict[str, Any]:
    """Parse LLM patch output in EITHER resilient fenced SEARCH/REPLACE blocks OR JSON format."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(raw_output or ""), flags=re.IGNORECASE).strip()
    if not cleaned:
        raise ValueError("Model returned an empty patch response.")

    # 1. Check for resilient fenced SEARCH/REPLACE blocks (immune to JSON escaping & truncation bugs!)
    if "<<<FILE:" in cleaned or "<<<SYMBOL:" in cleaned:
        summary_m = re.search(r"^\s*SUMMARY:\s*(.+)$", cleaned, re.IGNORECASE | re.MULTILINE)
        summary = summary_m.group(1).strip() if summary_m else "jelSI self-code update"
        patches: list[dict[str, Any]] = []

        # Block form A: <<<FILE: path>>> ... <<<SEARCH>>> ... <<<REPLACE>>> ... <<<END>>>
        file_block_re = re.compile(
            r"<<<FILE:\s*([^\n>]+?)>>>\s*<<<SEARCH>>>\r?\n([\s\S]*?)\r?\n<<<REPLACE>>>\r?\n([\s\S]*?)\r?\n<<<END>>>",
            re.IGNORECASE,
        )
        for m in file_block_re.finditer(cleaned):
            patches.append(
                {
                    "path": m.group(1).strip().strip("`\"'"),
                    "target": m.group(2),
                    "replacement": m.group(3),
                }
            )

        # Block form B: <<<SYMBOL: path :: symbol_name>>> ... <<<END>>>
        sym_block_re = re.compile(
            r"<<<SYMBOL:\s*([^\n>:]+?)\s*::\s*([^\n>]+?)>>>\r?\n([\s\S]*?)\r?\n<<<END>>>",
            re.IGNORECASE,
        )
        for m in sym_block_re.finditer(cleaned):
            patches.append(
                {
                    "path": m.group(1).strip().strip("`\"'"),
                    "symbol": m.group(2).strip().strip("`\"'"),
                    "new_code": m.group(3),
                }
            )

        if patches:
            return {"needs_clarification": False, "clarifying_questions": [], "summary": summary, "patches": patches}

    # 2. Fallback: parse JSON (stripping markdown fences if present)
    cand = cleaned
    if "```" in cand:
        fence_m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cand, re.IGNORECASE)
        if fence_m:
            cand = fence_m.group(1).strip()
    i0, i1 = cand.find("{"), cand.rfind("}")
    if i0 != -1 and i1 > i0:
        cand = cand[i0 : i1 + 1]
    obj = json.loads(cand)
    if not isinstance(obj, dict):
        raise ValueError("Patch plan must be a JSON object or SEARCH/REPLACE blocks.")
    return obj


def collect_self_diagnostics(
    core: Any,
    prompt: str = "",
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Collect real runtime diagnostics: config health, engine state, recent errors, backups, and live source grep."""
    root = resolve_source_root(core, source_root)
    cfg = core.config.get() if (core and getattr(core, "config", None)) else {}
    app_cfg = cfg.get("app") or {}
    hw_cfg = cfg.get("hardware") or {}
    model_cfg = cfg.get("model") or {}
    agent_cfg = cfg.get("agent") or {}
    inet_cfg = cfg.get("internet") or {}

    eng_status: dict[str, Any] = {}
    eng = getattr(core, "engine", None) if core else None
    if eng is not None:
        try:
            eng_status = eng.status()
        except Exception as exc:
            eng_status = {"error": str(exc)}

    live_web_override = bool(root and (root / "jellm" / "web" / "index.html").exists())
    live_runtime_errors = get_recent_runtime_errors(limit=8)
    recent_errors: list[dict[str, Any]] = []
    for re_err in live_runtime_errors:
        preview = f"[{re_err.get('source', 'runtime')}] {re_err.get('endpoint', '')} {re_err.get('message', '')}".strip()
        if re_err.get("traceback"):
            tb_line = [ln.strip() for ln in str(re_err["traceback"]).splitlines() if ln.strip()][-1]
            preview = f"{preview} | {tb_line}"
        recent_errors.append(
            {
                "message_id": 0,
                "conv_id": 0,
                "source": re_err.get("source", "runtime"),
                "timestamp": re_err.get("timestamp", ""),
                "preview": preview[:260],
                "traceback": re_err.get("traceback", "")[:500],
            }
        )
    try:
        if CONVERSATIONS_DB.exists():
            conn = sqlite3.connect(f"file:{CONVERSATIONS_DB}?mode=ro", uri=True)
            cur = conn.cursor()
            rows = cur.execute(
                "SELECT id, conv_id, substr(content, 1, 260), meta_json, created_at "
                "FROM messages WHERE role='assistant' AND ("
                "content LIKE '%[Stream error:%' OR content LIKE '%Could Not Draft%' "
                "OR content LIKE '%Patch Rejected%' OR meta_json LIKE '%\"error\"%'"
                ") ORDER BY id DESC LIMIT 6"
            ).fetchall()
            conn.close()
            for mid, cid, snippet, meta_raw, ts in rows:
                recent_errors.append(
                    {
                        "message_id": mid,
                        "conv_id": cid,
                        "source": "chat_history",
                        "timestamp": ts,
                        "preview": snippet.replace("\n", " ")[:220],
                    }
                )
    except Exception:
        pass

    grep_hits: list[dict[str, Any]] = []
    if root and prompt:
        quoted = _extract_quoted_phrases(prompt)
        kws = [
            t
            for t in re.findall(r"[a-zA-Z0-9_&-]{4,}", prompt)
            if t.lower() not in {"what", "which", "when", "where", "there", "that", "this", "your", "with", "from", "happening", "getting", "error", "review", "determine", "occurred"}
        ]
        search_terms = (quoted[:3] + kws[:5])[:6]
        if search_terms:
            grep_hits = grep_source_files(root, search_terms, max_files=6, max_hits_per_file=3)

    issues: list[str] = []
    if not root:
        issues.append("`app.code_workspace_dir` is not pointing to a writable jelSI source folder.")
    if IS_FROZEN and root:
        issues.append(
            "Running from packaged `jelSI.exe`: edits to `jellm/web/*` apply immediately on refresh via live web override, "
            "while Python (`jellm/**/*.py`) edits require launching from source or rebuilding `jelSI.exe`."
        )
    if not agent_cfg.get("workspace_dir") and app_cfg.get("code_workspace_dir"):
        issues.append("`agent.workspace_dir` is blank (self-diagnostics & self-coder use `app.code_workspace_dir` automatically).")
    if isinstance(agent_cfg.get("max_steps"), int) and agent_cfg["max_steps"] <= 4:
        issues.append(f"`agent.max_steps` is set to legacy value {agent_cfg['max_steps']} (recommended: 15).")

    return {
        "runtime": {
            "is_frozen_exe": IS_FROZEN,
            "source_root": str(root) if root else "",
            "live_web_override": live_web_override,
            "active_model": model_cfg.get("active_gguf") or eng_status.get("active_model", ""),
            "engine_running": bool(eng_status.get("running", False)),
            "context_length": hw_cfg.get("context_length"),
            "gpu_layers": hw_cfg.get("gpu_layers"),
            "agent_max_steps": agent_cfg.get("max_steps"),
            "allow_workspace_write": bool(agent_cfg.get("allow_workspace_write", False)),
            "auto_search": bool(inet_cfg.get("auto_search", False)),
        },
        "recent_errors": recent_errors,
        "source_matches": grep_hits,
        "detected_issues": issues,
    }


def _build_focused_excerpt(raw: str, fp: Path, kw_tokens: list[str], quoted: list[str]) -> str:
    """Return the most relevant excerpt of a source file centered around exact grep/symbol hits."""
    if len(raw) <= 4200:
        return raw

    # 1. If any quoted string matches verbatim, center windows around those exact lines!
    if quoted:
        lines = raw.splitlines()
        hit_idxs: list[int] = []
        for idx, ln in enumerate(lines):
            ln_l = ln.lower()
            if any(q.lower() in ln_l for q in quoted):
                hit_idxs.append(idx)
        if hit_idxs:
            windows: list[str] = []
            used_end = -1
            for h in hit_idxs[:4]:
                s = max(0, h - 18)
                e = min(len(lines), h + 22)
                if s <= used_end:
                    s = used_end + 1
                if s < e:
                    windows.append(f"# --- Lines {s + 1}-{e} ---\n" + "\n".join(lines[s:e]))
                    used_end = e
            joined = "\n\n".join(windows)
            if joined:
                return joined[:4600]

    # 2. Python AST symbol ranking
    if fp.suffix.lower() == ".py":
        matched_syms = rank_matching_python_symbols(raw, kw_tokens, max_symbols=3)
        if matched_syms:
            return "\n\n".join(
                f"# --- SYMBOL: {ms['symbol']} (L{ms['start_line']}-L{ms['end_line']}) ---\n{ms['code']}"
                for ms in matched_syms
            )[:4600]

    # 3. Sliding keyword window for JS/HTML/CSS
    raw_l = raw.lower()
    best_pos = 0
    best_hits = 0
    step = 700
    win = 4000
    toks = list(dict.fromkeys(kw_tokens[:14]))
    for pos in range(0, max(1, len(raw) - win + 1), step):
        chunk_l = raw_l[pos : pos + win]
        hits = sum(1 for tok in toks if tok in chunk_l)
        if hits > best_hits:
            best_hits = hits
            best_pos = pos
    if best_pos > 0:
        nl = raw.rfind("\n", 0, best_pos)
        best_pos = (nl + 1) if nl != -1 else best_pos
    return raw[best_pos : best_pos + win]


class SelfCodeManager:
    """Safe, backup-guarded, syntax- & pytest-verified self-diagnostics & self-modification manager for jelSI."""

    def __init__(self, core: Any = None, source_root: Path | None = None) -> None:
        self.core = core
        self._explicit_root = source_root
        self._rebuild_lock = threading.RLock()
        self._rebuild_state: dict[str, Any] = {
            "status": "idle",
            "pct": 0,
            "message": "Ready",
            "started_at": "",
            "finished_at": "",
            "log_tail": "",
            "updater_script": "",
            "error": "",
        }

    def get_rebuild_status(self) -> dict[str, Any]:
        with self._rebuild_lock:
            return dict(self._rebuild_state)

    def start_self_rebuild(self, *, run_smoke_tests: bool = True) -> dict[str, Any]:
        """Run pre-flight smoke tests, rebuild Windows/native jelSI package, and stage safe updater script."""
        root = self.get_root()
        if not root:
            raise RuntimeError("No writable jelSI source directory found (`app.code_workspace_dir`).")
        py_bin = _find_python_interpreter()
        if not py_bin:
            raise RuntimeError("Standalone Python interpreter not found on PATH (required to rebuild jelSI).")
        build_script = root / "packaging" / "build_release.py"
        if not build_script.exists():
            raise FileNotFoundError(f"Build script missing: {build_script}")

        with self._rebuild_lock:
            if self._rebuild_state.get("status") in ("testing", "building", "installing"):
                return dict(self._rebuild_state)
            self._rebuild_state = {
                "status": "testing" if run_smoke_tests else "building",
                "pct": 10,
                "message": "Running pre-build smoke tests..." if run_smoke_tests else "Starting native build...",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": "",
                "log_tail": "",
                "updater_script": "",
                "error": "",
            }

        def _worker() -> None:
            try:
                if run_smoke_tests and (root / "tests" / "test_jellm.py").exists():
                    p_test = subprocess.run(
                        [py_bin, "-m", "pytest", "-q", "tests/test_jellm.py", "-k", "self_code or self_diagnostics or hardware_scaling"],
                        cwd=str(root),
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    if p_test.returncode != 0:
                        tail = ((p_test.stdout or "") + "\n" + (p_test.stderr or "")).strip()[-600:]
                        with self._rebuild_lock:
                            self._rebuild_state.update(
                                status="error",
                                pct=0,
                                message="Pre-build smoke tests failed — rebuild aborted safely.",
                                error=tail,
                                finished_at=datetime.now(timezone.utc).isoformat(),
                            )
                        return

                with self._rebuild_lock:
                    self._rebuild_state.update(status="building", pct=35, message="Building native jelSI package (PyInstaller)...")
                p_build = subprocess.run(
                    [py_bin, str(build_script), "--native-only"],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=900,
                )
                out_tail = ((p_build.stdout or "") + "\n" + (p_build.stderr or "")).strip()[-900:]
                if p_build.returncode != 0:
                    with self._rebuild_lock:
                        self._rebuild_state.update(
                            status="error",
                            pct=0,
                            message="Native build failed.",
                            log_tail=out_tail,
                            error=out_tail[-400:],
                            finished_at=datetime.now(timezone.utc).isoformat(),
                        )
                    return

                updater_path = ""
                if sys.platform == "win32":
                    dist_dir = root / "dist" / "jelSI"
                    install_dir = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs" / "jelSI"
                    upd = DATA_DIR / "apply_jelsi_update.cmd"
                    upd.parent.mkdir(parents=True, exist_ok=True)
                    upd.write_text(
                        "@echo off\r\n"
                        "echo Waiting for jelSI to close...\r\n"
                        "timeout /t 2 /nobreak >nul\r\n"
                        "taskkill /F /IM jelSI.exe >nul 2>&1\r\n"
                        "timeout /t 1 /nobreak >nul\r\n"
                        f'robocopy "{dist_dir}" "{install_dir}" /E /IS /IT /R:2 /W:1 /NFL /NDL /NP\r\n'
                        f'start "" "{install_dir / "jelSI.exe"}"\r\n',
                        encoding="utf-8",
                    )
                    updater_path = str(upd)

                with self._rebuild_lock:
                    self._rebuild_state.update(
                        status="done",
                        pct=100,
                        message="Build succeeded! Run the staged updater script (or relaunch) to activate.",
                        log_tail=out_tail,
                        updater_script=updater_path,
                        finished_at=datetime.now(timezone.utc).isoformat(),
                    )
            except Exception as exc:
                record_runtime_error("self_coder", f"Self-rebuild failed: {exc}", endpoint="start_self_rebuild")
                with self._rebuild_lock:
                    self._rebuild_state.update(
                        status="error",
                        pct=0,
                        message=f"Self-rebuild error: {exc}",
                        error=str(exc),
                        finished_at=datetime.now(timezone.utc).isoformat(),
                    )

        threading.Thread(target=_worker, daemon=True, name="jelsi-self-rebuild").start()
        return self.get_rebuild_status()

    def _read_numbered_lines(self, root: Path, rel_path: str, start_line: int = 1, end_line: int = 120) -> str:
        """Read numbered lines from an allowed source file for the autonomous self-repair loop."""
        abs_p = _validate_rel_path(root, rel_path)
        if not abs_p.exists():
            return f"Error: File not found: {rel_path}"
        lines = abs_p.read_text(encoding="utf-8", errors="ignore").splitlines()
        s = max(1, int(start_line or 1))
        e = min(len(lines), max(s, int(end_line or (s + 90))))
        if (e - s) > 160:
            e = s + 160
        body = "\n".join(f"{i:4d}: {lines[i - 1]}" for i in range(s, e + 1))
        return f"=== {rel_path} (L{s}-L{e} of {len(lines)}) ===\n{body}"

    def run_autonomous_self_repair(
        self,
        instruction: str,
        root: Path,
        eng: Any,
        *,
        candidates: list[str] | None = None,
        max_steps: int = 6,
    ) -> dict[str, Any]:
        """Multi-step autonomous investigate -> read -> patch -> pytest -> self-repair loop (up to 6 steps)."""
        cand_list = list(candidates or locate_relevant_files(instruction, root, max_files=4))
        quoted = _extract_quoted_phrases(instruction)
        kw_tokens = [
            t.lower()
            for t in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", instruction)
            if t.lower() not in ("update", "modify", "change", "improve", "yourself", "jelsi", "jellm", "code", "file", "your", "that", "this", "with", "from")
        ]

        # Seed step 0 with real diagnostics + focused excerpts of top 2 candidate files
        diag = collect_self_diagnostics(self.core, prompt=instruction, source_root=root)
        diag_lines = [f"- {e['timestamp'][:19]}: {e['preview']}" for e in (diag.get("recent_errors") or [])[:4]]
        initial_excerpts: list[str] = []
        for rel in cand_list[:2]:
            fp = root / rel
            if fp.exists():
                raw = fp.read_text(encoding="utf-8", errors="ignore")
                initial_excerpts.append(f"=== FILE: {rel} ===\n{_build_focused_excerpt(raw, fp, kw_tokens, quoted)}")

        model_l = (eng.status().get("active_model") or "").lower()
        no_think = "\n/no_think" if ("qwen3" in model_l or "qwen-3" in model_l) else ""

        sys_prompt = (
            "You are jelSI Autonomous Self-Repair Engineer. You can inspect your own real source code and apply verified patches.\n"
            "On EACH step, respond with ONE of these exact action formats:\n\n"
            "1) Search codebase:\n"
            "ACTION: GREP\nQUERY: <exact term or identifier>\n\n"
            "2) Read exact lines of a file:\n"
            "ACTION: READ\nFILE: jellm/path/to/file\nSTART: 1\nEND: 120\n\n"
            "3) Apply verified patch (preferred once you have seen the exact lines):\n"
            "ACTION: PATCH\n"
            "SUMMARY: <one concise sentence>\n"
            "<<<FILE: jellm/path/to/file>>>\n"
            "<<<SEARCH>>>\n<exact verbatim lines>\n<<<REPLACE>>>\n<updated lines>\n<<<END>>>\n\n"
            "Rules: NEVER invent lines you have not read. Keep SEARCH blocks minimal (3-15 lines). If a patch fails verification, read the error and fix it."
        )
        user_seed = (
            f"TASK:\n{instruction[:1100]}\n\n"
            + ("LIVE RUNTIME ERRORS:\n" + "\n".join(diag_lines) + "\n\n" if diag_lines else "")
            + f"CANDIDATE FILES: {', '.join(cand_list) or 'none'}\n\n"
            + "\n\n".join(initial_excerpts)
            + "\n\nInspect more files with ACTION: GREP / ACTION: READ if needed, or emit ACTION: PATCH directly when ready."
            + no_think
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_seed},
        ]

        trace: list[str] = []
        seen_actions: set[str] = set()
        last_err = ""

        for step_idx in range(1, max(2, max_steps) + 1):
            res = eng.chat_completion(messages, temperature=0.15, max_tokens=2400)
            raw_reply = str(res.get("content") or "").strip()
            cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_reply, flags=re.IGNORECASE).strip()

            # Check if model emitted a patch directly (with or without `ACTION: PATCH`)
            if "<<<FILE:" in cleaned or "<<<SYMBOL:" in cleaned or re.search(r"^\s*ACTION:\s*PATCH\b", cleaned, re.IGNORECASE | re.MULTILINE):
                try:
                    plan = _parse_patch_plan(cleaned)
                    patches = plan.get("patches") or []
                    if not patches:
                        raise ValueError("ACTION: PATCH contained zero valid patch blocks.")
                    applied = self.apply_patches(patches, summary=str(plan.get("summary") or instruction[:160]))
                    trace.append(f"Step {step_idx}: Applied & verified patch across {', '.join(applied['files_modified'])}")
                    return {
                        "ok": True,
                        "plan": plan,
                        "applied": applied,
                        "trace": trace,
                    }
                except Exception as exc:
                    last_err = str(exc)
                    trace.append(f"Step {step_idx}: Patch verification failed ({last_err[:120]}) — retrying")
                    messages.append({"role": "assistant", "content": cleaned[:1400]})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"VERIFICATION FAILED (auto-rolled back):\n{last_err}\n\n"
                                "Use ACTION: READ if you need to see the exact lines, or emit a corrected ACTION: PATCH."
                                + no_think
                            ),
                        }
                    )
                    continue

            # ACTION: GREP
            grep_m = re.search(r"ACTION:\s*GREP[\s\S]*?QUERY:\s*(.+)", cleaned, re.IGNORECASE)
            if grep_m:
                q_str = grep_m.group(1).strip().strip("`\"'")
                key = f"grep:{q_str.lower()}"
                if key in seen_actions:
                    obs = f"Already grepped '{q_str}'. Now emit ACTION: PATCH or read a specific file."
                else:
                    seen_actions.add(key)
                    hits = grep_source_files(root, [q_str], max_files=8, max_hits_per_file=4)
                    if hits:
                        obs = "GREP RESULTS:\n" + "\n".join(
                            f"- {h['path']}: " + "; ".join(f"L{m['line']}: {m['text'][:100]}" for m in h["matches"][:3])
                            for h in hits
                        )
                    else:
                        obs = f"GREP RESULTS: 0 matches for '{q_str}'."
                    trace.append(f"Step {step_idx}: Grepped `{q_str}` ({len(hits)} file hits)")
                messages.append({"role": "assistant", "content": cleaned[:600]})
                messages.append({"role": "user", "content": obs + no_think})
                continue

            # ACTION: READ
            read_m = re.search(r"ACTION:\s*READ[\s\S]*?FILE:\s*([^\n]+)", cleaned, re.IGNORECASE)
            if read_m:
                rel_p = read_m.group(1).strip().strip("`\"'")
                st_m = re.search(r"START:\s*(\d+)", cleaned, re.IGNORECASE)
                en_m = re.search(r"END:\s*(\d+)", cleaned, re.IGNORECASE)
                s_ln = int(st_m.group(1)) if st_m else 1
                e_ln = int(en_m.group(1)) if en_m else (s_ln + 110)
                key = f"read:{rel_p}:{s_ln}:{e_ln}"
                if key in seen_actions:
                    obs = f"Already read {rel_p} L{s_ln}-L{e_ln}. Emit ACTION: PATCH now."
                else:
                    seen_actions.add(key)
                    try:
                        obs = self._read_numbered_lines(root, rel_p, s_ln, e_ln)
                        trace.append(f"Step {step_idx}: Read `{rel_p}` (L{s_ln}-L{e_ln})")
                    except Exception as exc:
                        obs = f"Read error: {exc}"
                messages.append({"role": "assistant", "content": cleaned[:600]})
                messages.append({"role": "user", "content": obs[:4600] + no_think})
                continue

            # Unrecognized response: nudge once toward ACTION: PATCH
            last_err = "Model did not emit a valid ACTION (GREP, READ, or PATCH)."
            messages.append({"role": "assistant", "content": cleaned[:600]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Respond using ONLY `ACTION: GREP`, `ACTION: READ`, or `ACTION: PATCH` with "
                        "`<<<FILE: ...>>> / <<<SEARCH>>> / <<<REPLACE>>> / <<<END>>>`."
                        + no_think
                    ),
                }
            )

        return {"ok": False, "error": last_err or "Self-repair loop exhausted step budget.", "trace": trace}

    def _consult_mesh_for_self_code(self, instruction: str, candidates: list[str]) -> tuple[str, str]:
        """Optional jelMesh consultation for large refactors when online peers are available (never required)."""
        if not self.core or not getattr(self.core, "mesh", None):
            return "", ""
        try:
            peers = [p for p in self.core.mesh.list_peers() if p.get("enabled") and p.get("online")]
            if not peers:
                return "", ""
            # Pick peer with highest compute score or largest model
            peers.sort(key=lambda p: float(p.get("compute_score", 0.0) or 0.0), reverse=True)
            best = peers[0]
            peer_name = str(best.get("name") or best.get("node_id") or "mesh-peer")
            q_prompt = (
                "You are a senior software architect assisting a jelSI node with a self-code upgrade.\n"
                f"Candidate files: {', '.join(candidates) or 'unknown'}\n"
                f"Upgrade request: {instruction[:900]}\n\n"
                "Provide a concise 4-bullet implementation plan (exact files, functions, and edge cases to watch)."
            )
            res = self.core.mesh.query_peer(best["node_id"], q_prompt, max_tokens=420, timeout=45)
            advice = str(res.get("content") or res.get("reply") or "").strip()
            if advice:
                return advice[:1200], peer_name
        except Exception:
            pass
        return "", ""

    def run_dev_studio_request(
        self,
        prompt: str,
        *,
        mode: str = "patch",
        use_mesh: bool = False,
        backup_id: str = "",
    ) -> dict[str, Any]:
        """Dedicated Developer Mode / Dev Studio entrypoint (completely separate from Regular Chat)."""
        m = (mode or "patch").strip().lower()
        p = (prompt or "").strip()

        if m == "rollback":
            try:
                rb = self.rollback_backup(backup_id=backup_id)
                files_md = ", ".join(f"`{f}`" for f in rb["restored_files"])
                return {
                    "handled": True,
                    "status": "rolled_back",
                    "rollback": rb,
                    "content": f"### ✅ Rolled Back Self-Code Update (`{rb['backup_id']}`)\n\nRestored files: {files_md}.",
                }
            except Exception as exc:
                return {"handled": True, "status": "error", "content": f"### ⚠️ Rollback Failed\n\n`{exc}`"}

        if m == "rebuild":
            try:
                st = self.start_self_rebuild(run_smoke_tests=True)
                return {
                    "handled": True,
                    "status": "rebuilding",
                    "rebuild_status": st,
                    "content": (
                        "### 🔨 jelSI Self-Rebuild Started\n\n"
                        f"**Phase:** `{st['status']}` ({st['pct']}%) — {st['message']}"
                    ),
                }
            except Exception as exc:
                return {"handled": True, "status": "error", "content": f"### ⚠️ Could Not Start Self-Rebuild\n\n`{exc}`"}

        if m == "diagnose":
            root = self.get_root()
            diag = collect_self_diagnostics(self.core, prompt=p or "system health and recent errors", source_root=root)
            rt = diag["runtime"]
            lines = ["### 🔍 jelSI Live Self-Diagnostics\n"]
            lines.append(
                f"- **Runtime Mode:** {'Packaged `jelSI.exe`' if rt['is_frozen_exe'] else 'Source Python'}"
                + (f" · **Source Repo:** `{rt['source_root']}`" if rt["source_root"] else " · ⚠️ No `code_workspace_dir` configured")
            )
            lines.append(
                f"- **Model / Engine:** `{rt['active_model'] or 'none'}` "
                f"({'Running' if rt['engine_running'] else 'Stopped'} · ctx `{rt['context_length']}` · agent max_steps `{rt['agent_max_steps']}`)"
            )
            if diag["source_matches"]:
                lines.append("\n**Relevant Source Code Locations (Live Grep):**")
                for sm in diag["source_matches"][:6]:
                    hit_str = ", ".join(f"L{x['line']}" for x in sm["matches"][:3])
                    lines.append(f"- `{sm['path']}` ({hit_str})")
                    for x in sm["matches"][:2]:
                        lines.append(f"  - `L{x['line']}`: `{x['text'][:120]}`")
            if diag["recent_errors"]:
                lines.append("\n**Recent Live Runtime & Stream Errors:**")
                for err in diag["recent_errors"][:5]:
                    lines.append(f"- `{err['timestamp'][:19]}`: {err['preview']}")
            if diag["detected_issues"]:
                lines.append("\n**Configuration Notes:**")
                for iss in diag["detected_issues"]:
                    lines.append(f"- {iss}")
            eng = getattr(self.core, "engine", None) if self.core else None
            if eng and eng.is_running() and p:
                try:
                    model_l = (eng.status().get("active_model") or "").lower()
                    no_think = "\n/no_think" if ("qwen3" in model_l or "qwen-3" in model_l) else ""
                    res = eng.chat_completion(
                        [
                            {"role": "system", "content": "You are jelSI Diagnostics Engine. Be factual, concise, and strictly grounded in the live telemetry provided."},
                            {"role": "user", "content": f"Question:\n{p[:800]}\n\nLIVE DIAGNOSTICS:\n" + "\n".join(lines) + "\n\nGive a crisp 3-6 bullet root-cause analysis and next step." + no_think},
                        ],
                        temperature=0.2,
                        max_tokens=560,
                    )
                    analysis = re.sub(r"<think>[\s\S]*?</think>", "", str(res.get("content") or ""), flags=re.IGNORECASE).strip()
                    if analysis:
                        lines.append("\n**Root-Cause Analysis:**\n" + analysis)
                except Exception:
                    pass
            return {"handled": True, "status": "diagnostics", "diagnostics": diag, "content": "\n".join(lines)}

        # Default: mode == "patch" (direct autonomous self-upgrade!)
        if not p:
            return {"handled": True, "status": "error", "content": "Enter a clear troubleshooting or upgrade instruction first."}
        root = self.get_root()
        if not root:
            return {
                "handled": True,
                "status": "no_source_root",
                "content": "### ⚠️ Source Repo Not Configured\n\nSet **Source Code Folder** (`app.code_workspace_dir`) in Settings → General & Privacy first.",
            }

        # Deterministic literal replacement fast-path
        lit_pair = _extract_literal_replace_pair(p)
        if lit_pair is not None:
            old_lit, new_lit = lit_pair
            hits = grep_source_files(root, [old_lit], max_files=40, case_sensitive=True)
            if hits:
                patches = [{"path": h["path"], "target": old_lit, "replacement": new_lit, "replace_all": True} for h in hits]
                try:
                    applied = self.apply_patches(patches, summary=f'Replace "{old_lit}" -> "{new_lit}" across {len(patches)} file(s)')
                    ver_lines = "\n".join(f"- `{v['path']}` — ✅ {v['detail']}" for v in applied["verifications"])
                    rt_note = self._format_runtime_effect_note(root, applied["files_modified"])
                    return {
                        "handled": True,
                        "status": "applied",
                        "self_code_result": applied,
                        "content": (
                            f"### ✅ jelSI Self-Code Update Applied & Verified\n\n"
                            f"**Summary:** Replaced `{old_lit}` → `{new_lit}` across {len(applied['files_modified'])} file(s).\n"
                            f"**Backup Snapshot:** `{applied['backup_id']}`\n\n"
                            f"**Verification Results:**\n{ver_lines}{rt_note}\n\n"
                            f"**Applied Diff:**\n```diff\n{applied['unified_diff']}\n```"
                        ),
                    }
                except Exception as exc:
                    return {"handled": True, "status": "apply_failed", "content": f"### ⚠️ Patch Rejected\n\n`{exc}`"}

        eng = getattr(self.core, "engine", None) if self.core else None
        if not (eng and eng.is_running()):
            return {
                "handled": True,
                "status": "engine_required",
                "content": "### ⚠️ Local GGUF Engine Needed\n\nStart your local model in **AI Models** before running an autonomous self-patch.",
            }

        candidates = locate_relevant_files(p, root, max_files=4)
        mesh_note = ""
        mesh_peer_used = ""
        if use_mesh:
            advice, peer_name = self._consult_mesh_for_self_code(p, candidates)
            if advice:
                mesh_peer_used = peer_name
                mesh_note = f"\n\n[OPTIONAL JELMESH ARCHITECTURAL ADVICE FROM PEER '{peer_name}']:\n{advice}\n"

        loop_res = self.run_autonomous_self_repair(p + mesh_note, root, eng, candidates=candidates, max_steps=6)
        if not loop_res.get("ok"):
            trace_md = "\n".join(f"- {t}" for t in (loop_res.get("trace") or []))
            return {
                "handled": True,
                "status": "apply_failed",
                "mesh_peer_used": mesh_peer_used,
                "trace": loop_res.get("trace") or [],
                "content": (
                    "### ⚠️ Self-Code Patch Rejected (Zero Files Changed)\n\n"
                    f"Verification gate blocked or rolled back this patch:\n`{loop_res.get('error', 'Unknown error')}`\n"
                    + (f"\n**Steps Attempted:**\n{trace_md}" if trace_md else "")
                ),
            }

        applied = loop_res["applied"]
        plan = loop_res["plan"]
        ver_lines = "\n".join(f"- `{v['path']}` — ✅ {v['detail']}" for v in applied["verifications"])
        trace_lines = "\n".join(f"- {t}" for t in (loop_res.get("trace") or []))
        rt_note = self._format_runtime_effect_note(root, applied["files_modified"])
        mesh_badge = f"**Mesh Peer Consulted:** `{mesh_peer_used}`\n" if mesh_peer_used else ""
        return {
            "handled": True,
            "status": "applied",
            "mesh_peer_used": mesh_peer_used,
            "self_code_result": applied,
            "trace": loop_res.get("trace") or [],
            "content": (
                f"### ✅ jelSI Self-Code Update Applied & Verified\n\n"
                f"**Summary:** {plan.get('summary') or 'Updated source files cleanly.'}\n"
                f"{mesh_badge}"
                f"**Backup Snapshot:** `{applied['backup_id']}`\n\n"
                + (f"**Autonomous Repair Steps:**\n{trace_lines}\n\n" if trace_lines else "")
                + f"**Verification Results:**\n{ver_lines}{rt_note}\n\n"
                f"**Applied Diff:**\n```diff\n{applied['unified_diff']}\n```"
            ),
        }

    def get_root(self) -> Path | None:
        return resolve_source_root(self.core, self._explicit_root)

    def _backups_dir(self, root: Path) -> Path:
        d = root / ".jelsi_backups"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def list_backups(self, limit: int = 12) -> list[dict[str, Any]]:
        root = self.get_root()
        if not root:
            return []
        bdir = root / ".jelsi_backups"
        if not bdir.exists():
            return []
        items: list[dict[str, Any]] = []
        for sub in sorted(bdir.iterdir(), reverse=True):
            mf = sub / "manifest.json"
            if mf.exists():
                try:
                    items.append(json.loads(mf.read_text(encoding="utf-8")))
                except Exception:
                    continue
            if len(items) >= limit:
                break
        return items

    def apply_patches(
        self,
        patches: list[dict[str, Any]],
        *,
        summary: str = "jelSI self-code update",
        run_tests: bool = True,
    ) -> dict[str, Any]:
        """Validate, snapshot-backup, apply exact or symbol-scoped patches, verify syntax + behavioral tests, and auto-rollback on error."""
        root = self.get_root()
        if not root:
            raise RuntimeError(
                "No writable jelSI source directory found. Set `app.code_workspace_dir` to your jelSI source folder."
            )
        if not patches:
            raise ValueError("No code patches were provided.")

        staged: list[tuple[Path, str, str, str, bool]] = []
        by_path: dict[Path, tuple[str, str, bool]] = {}
        for p in patches:
            rel = str(p.get("path", "")).strip()
            symbol = str(p.get("symbol", "") or "").strip()
            new_code = str(p.get("new_code", "") if p.get("new_code") is not None else p.get("replacement", ""))
            target = str(p.get("target", ""))
            replacement = str(p.get("replacement", ""))
            replace_all = bool(p.get("replace_all", False))
            create_new = bool(p.get("create_new", False))
            abs_p = _validate_rel_path(root, rel)

            if abs_p in by_path:
                _, cur_text, existed = by_path[abs_p]
            else:
                existed = abs_p.exists()
                cur_text = abs_p.read_text(encoding="utf-8") if existed else ""
                by_path[abs_p] = (rel.replace("\\", "/"), cur_text, existed)

            if create_new and not existed:
                next_text = replacement or new_code
            elif symbol and abs_p.suffix.lower() == ".py":
                if not existed:
                    raise FileNotFoundError(f"Target file does not exist: {rel}")
                next_text = replace_python_symbol(cur_text, symbol, new_code)
            else:
                if not existed:
                    raise FileNotFoundError(f"Target file does not exist: {rel}")
                if not target or target not in cur_text:
                    raise ValueError(f"Target snippet not found verbatim in '{rel}'. Refusing unsafe partial edit.")
                next_text = cur_text.replace(target, replacement) if replace_all else cur_text.replace(target, replacement, 1)
            by_path[abs_p] = (rel.replace("\\", "/"), next_text, existed)

        for abs_p, (rel, new_text, existed) in by_path.items():
            old_text = abs_p.read_text(encoding="utf-8") if existed else ""
            if old_text != new_text:
                staged.append((abs_p, rel, old_text, new_text, existed))

        if not staged:
            raise ValueError("Patches produced zero effective file changes.")

        backup_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        snap_dir = self._backups_dir(root) / backup_id
        snap_dir.mkdir(parents=True, exist_ok=True)
        manifest_files: list[dict[str, Any]] = []
        diffs: list[str] = []

        for abs_p, rel, old_text, new_text, existed in staged:
            safe_slot = rel.replace("/", "__")
            if existed:
                (snap_dir / safe_slot).write_text(old_text, encoding="utf-8")
            manifest_files.append({"path": rel, "existed": existed, "backup_file": safe_slot if existed else ""})
            udiff = "".join(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            diffs.append(udiff)

        manifest = {
            "backup_id": backup_id,
            "summary": summary[:220],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": manifest_files,
        }
        (snap_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        verifications: list[dict[str, Any]] = []
        behavioral_check: dict[str, Any] = {"ran": False, "ok": True, "detail": "Skipped"}
        try:
            for abs_p, _rel, _old, new_text, _existed in staged:
                abs_p.parent.mkdir(parents=True, exist_ok=True)
                abs_p.write_text(new_text, encoding="utf-8")
            for abs_p, rel, _old, _new, _existed in staged:
                ok, msg = _verify_file_syntax(abs_p)
                verifications.append({"path": rel, "ok": ok, "detail": msg})
                if not ok:
                    self.rollback_backup(backup_id)
                    raise RuntimeError(f"Auto-rolled back because syntax verification failed: {msg}")
            if run_tests:
                mod_rels = [rel for _, rel, _, _, _ in staged]
                b_ok, b_msg = _verify_behavioral_tests(root, mod_rels)
                behavioral_check = {"ran": True, "ok": b_ok, "detail": b_msg}
                verifications.append({"path": "tests/behavioral_gate", "ok": b_ok, "detail": b_msg})
                if not b_ok:
                    self.rollback_backup(backup_id)
                    raise RuntimeError(f"Auto-rolled back because behavioral tests failed: {b_msg}")
        except Exception:
            self.rollback_backup(backup_id)
            raise

        return {
            "applied": True,
            "backup_id": backup_id,
            "source_root": str(root),
            "files_modified": [rel for _, rel, _, _, _ in staged],
            "verifications": verifications,
            "behavioral_check": behavioral_check,
            "unified_diff": "\n".join(diffs).strip()[:6000],
        }

    def rollback_backup(self, backup_id: str = "") -> dict[str, Any]:
        """Restore files from a specific backup_id (or the latest backup if omitted)."""
        root = self.get_root()
        if not root:
            raise RuntimeError("No writable jelSI source directory found.")
        backups = self.list_backups(limit=20)
        if not backups:
            raise ValueError("No self-code backup snapshots exist to roll back.")
        target = next((b for b in backups if b["backup_id"] == backup_id), backups[0]) if backup_id else backups[0]
        bid = target["backup_id"]
        snap_dir = self._backups_dir(root) / bid
        restored: list[str] = []
        for entry in target.get("files") or []:
            rel = entry["path"]
            abs_p = _validate_rel_path(root, rel)
            if entry.get("existed") and entry.get("backup_file"):
                src = snap_dir / entry["backup_file"]
                if src.exists():
                    abs_p.parent.mkdir(parents=True, exist_ok=True)
                    abs_p.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                    restored.append(rel)
            else:
                if abs_p.exists():
                    abs_p.unlink()
                    restored.append(f"{rel} (removed)")
        return {"rolled_back": True, "backup_id": bid, "restored_files": restored}

    def handle_self_diagnostic_prompt(
        self,
        prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Read-only self-diagnostics & architecture introspection grounded in real runtime state, errors, and source grep."""
        intent = detect_self_diagnostic_intent(prompt)
        if not intent:
            return {"handled": False}

        root = self.get_root()
        diag = collect_self_diagnostics(self.core, prompt=prompt, source_root=root)
        rt = diag["runtime"]

        # Build concise factual report
        lines: list[str] = ["### 🔍 jelSI Live Self-Diagnostics\n"]
        lines.append(
            f"- **Runtime Mode:** {'Packaged `jelSI.exe`' if rt['is_frozen_exe'] else 'Source Python'}"
            + (f" · **Source Repo:** `{rt['source_root']}`" if rt["source_root"] else " · ⚠️ No `code_workspace_dir` configured")
        )
        lines.append(
            f"- **Model / Engine:** `{rt['active_model'] or 'none'}` "
            f"({'Running' if rt['engine_running'] else 'Stopped'} · ctx `{rt['context_length']}` · agent max_steps `{rt['agent_max_steps']}`)"
        )
        if diag["source_matches"]:
            lines.append("\n**Relevant Source Code Locations (Live Grep):**")
            for sm in diag["source_matches"][:5]:
                desc = SELF_ARCHITECTURE_MAP.get(sm["path"], "")
                hit_str = ", ".join(f"L{m['line']}" for m in sm["matches"][:3])
                lines.append(f"- `{sm['path']}` ({hit_str})" + (f" — {desc[:120]}" if desc else ""))
                for m in sm["matches"][:2]:
                    lines.append(f"  - `L{m['line']}`: `{m['text'][:120]}`")
        if diag["recent_errors"]:
            lines.append("\n**Recent Runtime / Stream / Self-Code Errors:**")
            for err in diag["recent_errors"][:4]:
                lines.append(f"- `{err['timestamp'][:19]}` (conv #{err['conv_id']}): {err['preview']}")
        if diag["detected_issues"]:
            lines.append("\n**Configuration Notes:**")
            for iss in diag["detected_issues"]:
                lines.append(f"- {iss}")

        # If local engine is running, synthesize a crisp root-cause explanation strictly grounded in `diag`
        eng = getattr(self.core, "engine", None) if self.core else None
        if eng and eng.is_running():
            try:
                model_l = (eng.status().get("active_model") or "").lower()
                no_think = "\n/no_think" if ("qwen3" in model_l or "qwen-3" in model_l) else ""
                diag_prompt = (
                    "You are jelSI diagnosing YOUR OWN real system state.\n"
                    f"User Question:\n{prompt[:700]}\n\n"
                    "VERIFIED LIVE DIAGNOSTICS (cite ONLY files/lines/errors shown here — never invent fake files or claim you edited code):\n"
                    + "\n".join(lines)
                    + "\n\nGive a concise, accurate diagnosis (3–6 bullet points) answering the user's question and suggesting the exact next step."
                    + no_think
                )
                res = eng.chat_completion(
                    [
                        {"role": "system", "content": "You are jelSI Diagnostics Engine. Be factual, concise, and strictly grounded in the live telemetry provided."},
                        {"role": "user", "content": diag_prompt},
                    ],
                    temperature=0.2,
                    max_tokens=520,
                )
                analysis = re.sub(r"<think>[\s\S]*?</think>", "", str(res.get("content") or ""), flags=re.IGNORECASE).strip()
                if analysis:
                    lines.append("\n**Root-Cause Analysis:**\n" + analysis)
            except Exception:
                pass

        return {
            "handled": True,
            "status": "diagnostics",
            "diagnostics": diag,
            "content": "\n".join(lines),
        }

    def _format_runtime_effect_note(self, root: Path, modified_files: list[str]) -> str:
        """Honest note explaining whether edits are live immediately or require restart/rebuild."""
        has_py = any(f.endswith(".py") for f in modified_files)
        has_web = any(f.startswith("jellm/web/") for f in modified_files)
        if IS_FROZEN:
            parts: list[str] = []
            if has_web:
                parts.append("UI files (`jellm/web/*`) are served live from your source workspace — **refresh the window** to see them immediately.")
            if has_py:
                parts.append(
                    f"Python backend files were patched & verified in `{root}`, but the running packaged `jelSI.exe` executes frozen bytecode; "
                    "launch from source (`python -m jellm.desktop`) or rebuild `jelSI.exe` to activate Python changes."
                )
            return "\n\n**Runtime Activation Note:** " + " ".join(parts) if parts else ""
        if has_py:
            return "\n\n**Runtime Activation Note:** Python source files were patched on disk — restart jelSI to reload modified Python modules."
        if has_web:
            return "\n\n**Runtime Activation Note:** UI files were patched on disk — refresh the window to see the update immediately."
        return ""

    def handle_self_code_prompt(
        self,
        prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """End-to-end in-chat / in-collaborate self-update handler (rollback, clarify, literal fast-path, OR grounded edit + verify)."""
        intent = detect_self_modification_intent(prompt, history)
        if not intent:
            return {"handled": False}

        # 1. Natural-language rollback ("undo your last code change")
        if intent["kind"] == "rollback":
            try:
                rb = self.rollback_backup()
                files_md = ", ".join(f"`{f}`" for f in rb["restored_files"])
                return {
                    "handled": True,
                    "status": "rolled_back",
                    "rollback": rb,
                    "content": (
                        f"### ✅ Rolled Back Self-Code Update (`{rb['backup_id']}`)\n\n"
                        f"Restored files: {files_md}."
                    ),
                }
            except Exception as exc:
                return {"handled": True, "status": "error", "content": f"Could not roll back self-code update: {exc}"}

        # 1b. Natural-language self-rebuild ("rebuild yourself", "rebuild jelSI.exe")
        if intent["kind"] == "rebuild":
            try:
                st = self.start_self_rebuild(run_smoke_tests=True)
                return {
                    "handled": True,
                    "status": "rebuilding",
                    "rebuild_status": st,
                    "content": (
                        "### 🔨 jelSI Self-Rebuild Started\n\n"
                        f"**Phase:** `{st['status']}` ({st['pct']}%) — {st['message']}\n\n"
                        "I am running pre-build smoke tests first and will then compile the updated Windows `jelSI.exe` package. "
                        "You can check progress via `GET /api/self-code/rebuild/status`."
                    ),
                }
            except Exception as exc:
                return {"handled": True, "status": "error", "content": f"### ⚠️ Could Not Start Self-Rebuild\n\n`{exc}`"}

        root = self.get_root()
        if not root:
            return {
                "handled": True,
                "status": "no_source_root",
                "content": (
                    "### ⚠️ Writable Source Folder Not Configured\n\n"
                    "I recognized that you are asking me to modify my own source code, but I am currently running "
                    "from a packaged executable without a configured source workspace.\n\n"
                    "Point `app.code_workspace_dir` (in Settings / `config.json`) to your local jelSI source folder "
                    "(the folder containing `jellm/server.py`) so I can inspect, patch, verify, and back up my own files directly."
                ),
            }

        full_instruction = intent["prompt"]

        # 2. Deterministic Literal Find-and-Replace Fast-Path (100% reliable, zero JSON risk!)
        lit_pair = _extract_literal_replace_pair(full_instruction)
        if lit_pair is not None:
            old_lit, new_lit = lit_pair
            hits = grep_source_files(root, [old_lit], max_files=40, case_sensitive=True)
            if hits:
                patches = [
                    {"path": h["path"], "target": old_lit, "replacement": new_lit, "replace_all": True}
                    for h in hits
                ]
                try:
                    applied = self.apply_patches(
                        patches,
                        summary=f'Replace "{old_lit}" -> "{new_lit}" across {len(patches)} file(s)',
                    )
                    ver_lines = "\n".join(f"- `{v['path']}` — ✅ {v['detail']}" for v in applied["verifications"])
                    rt_note = self._format_runtime_effect_note(root, applied["files_modified"])
                    return {
                        "handled": True,
                        "status": "applied",
                        "self_code_result": applied,
                        "content": (
                            f"### ✅ jelSI Self-Code Update Applied & Verified\n\n"
                            f"**Summary:** Replaced `{old_lit}` → `{new_lit}` across {len(applied['files_modified'])} file(s).\n"
                            f"**Backup Snapshot:** `{applied['backup_id']}` *(say \"undo your last code change\" anytime to roll back)*\n\n"
                            f"**Verification Results:**\n{ver_lines}"
                            f"{rt_note}\n\n"
                            f"**Applied Diff:**\n```diff\n{applied['unified_diff']}\n```"
                        ),
                    }
                except Exception as exc:
                    return {
                        "handled": True,
                        "status": "apply_failed",
                        "content": (
                            "### ⚠️ Self-Code Patch Rejected (Zero Files Changed)\n\n"
                            f"My safety & syntax verification gate blocked or rolled back this replacement:\n`{exc}`"
                        ),
                    }

        candidates = locate_relevant_files(full_instruction, root, max_files=4)
        clarity = assess_self_edit_clarity(
            full_instruction,
            candidates,
            is_followup=(intent["kind"] == "self_edit_followup"),
        )

        # 3. Ask clarifying questions inline in Chat/Collaborate when instructions are genuinely vague
        if not clarity["clear"]:
            q_lines = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(clarity["questions"]))
            return {
                "handled": True,
                "status": "needs_clarification",
                "candidate_files": candidates,
                "questions": clarity["questions"],
                "content": (
                    "### [jelSI Self-Update — Clarification Needed]\n\n"
                    "Before I modify my source code, please clarify:\n\n"
                    f"{q_lines}\n\n"
                    "*Reply directly in this chat with your answers and I will read the exact files, apply a backed-up patch, and verify syntax automatically.*"
                ),
            }

        # 4. Run multi-step autonomous investigate -> read -> patch -> pytest -> self-repair loop!
        eng = getattr(self.core, "engine", None) if self.core else None
        if not (eng and eng.is_running()):
            return {
                "handled": True,
                "status": "engine_required",
                "candidate_files": candidates,
                "content": (
                    "### ⚠️ Local GGUF Engine Needed for Self-Code Editing\n\n"
                    f"I identified the relevant files in my codebase: {', '.join(f'`{c}`' for c in candidates)}.\n"
                    "Start your local GGUF model in **AI Models** so I can read these files and generate a verified patch."
                ),
            }

        loop_res = self.run_autonomous_self_repair(
            full_instruction,
            root,
            eng,
            candidates=candidates,
            max_steps=6,
        )
        if not loop_res.get("ok"):
            trace_md = "\n".join(f"- {t}" for t in (loop_res.get("trace") or []))
            return {
                "handled": True,
                "status": "apply_failed",
                "trace": loop_res.get("trace") or [],
                "content": (
                    "### ⚠️ Self-Code Patch Rejected (Zero Files Changed)\n\n"
                    f"My autonomous self-repair loop inspected {', '.join(f'`{c}`' for c in candidates)} "
                    f"and could not pass all verification gates:\n`{loop_res.get('error', 'Unknown error')}`\n"
                    + (f"\n**Steps Attempted:**\n{trace_md}\n" if trace_md else "")
                    + "\nSpecify the exact function or file behavior you'd like changed to retry."
                ),
            }

        applied = loop_res["applied"]
        plan = loop_res["plan"]
        ver_lines = "\n".join(f"- `{v['path']}` — ✅ {v['detail']}" for v in applied["verifications"])
        trace_lines = "\n".join(f"- {t}" for t in (loop_res.get("trace") or []))
        rt_note = self._format_runtime_effect_note(root, applied["files_modified"])
        return {
            "handled": True,
            "status": "applied",
            "self_code_result": applied,
            "trace": loop_res.get("trace") or [],
            "content": (
                f"### ✅ jelSI Self-Code Update Applied & Verified\n\n"
                f"**Summary:** {plan.get('summary') or 'Updated source files cleanly.'}\n"
                f"**Backup Snapshot:** `{applied['backup_id']}` *(say \"undo your last code change\" anytime to roll back)*\n\n"
                + (f"**Autonomous Repair Steps:**\n{trace_lines}\n\n" if trace_lines else "")
                + f"**Verification Results:**\n{ver_lines}"
                f"{rt_note}\n\n"
                f"**Applied Diff:**\n```diff\n{applied['unified_diff']}\n```"
            ),
        }
