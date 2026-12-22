"""Cross-platform path management for jelSI (jel Synaptic Intelligence — source dev & frozen PyInstaller builds)."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

IS_FROZEN = bool(getattr(sys, "frozen", False))


def _default_user_home() -> Path:
    """Return standard per-user writable `jelSI` data folder (auto-migrating any legacy `jelLM` folder)."""
    override = (os.environ.get("JELSI_HOME") or os.environ.get("JELLM_HOME") or "").strip()
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        new_home = base / "jelSI"
        legacy_home = base / "jelLM"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
        new_home = base / "jelSI"
        legacy_home = base / "jelLM"
    else:
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
        new_home = base / "jelSI"
        legacy_home = base / "jelLM"

    # Seamless one-time rename/migration from legacy `jelLM` folder -> `jelSI`
    try:
        if legacy_home.exists() and not new_home.exists():
            legacy_home.rename(new_home)
    except Exception:
        pass
    return new_home


if IS_FROZEN:
    BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    PROJECT_ROOT = Path(sys.executable).resolve().parent
    _WRITABLE_ROOT = _default_user_home()
    WEB_DIR = BUNDLE_ROOT / "jellm" / "web"
    ASSETS_DIR = BUNDLE_ROOT / "assets"
    BUNDLED_KPKG_DIR = BUNDLE_ROOT / "bundled_kpkg"
    BUNDLED_RUNTIME_DIR = BUNDLE_ROOT / "bundled_runtime"
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    BUNDLE_ROOT = PROJECT_ROOT
    _WRITABLE_ROOT = Path((os.environ.get("JELSI_HOME") or os.environ.get("JELLM_HOME") or str(PROJECT_ROOT)))
    WEB_DIR = Path(__file__).resolve().parent / "web"
    ASSETS_DIR = PROJECT_ROOT / "assets"
    BUNDLED_KPKG_DIR = PROJECT_ROOT / "bundled_kpkg"
    BUNDLED_RUNTIME_DIR = PROJECT_ROOT / "bundled_runtime"

DATA_DIR = Path(os.environ.get("JELLM_DATA_DIR", str(_WRITABLE_ROOT / "data")))
MODELS_DIR = Path(os.environ.get("JELLM_MODELS_DIR", str(_WRITABLE_ROOT / "models")))
RUNTIME_DIR = Path(os.environ.get("JELLM_RUNTIME_DIR", str(_WRITABLE_ROOT / "runtime" / "llama-cpp")))

CONFIG_PATH = DATA_DIR / "config.json"
GROUNDING_DB = DATA_DIR / "grounding.db"
MEMORY_DB = DATA_DIR / "memory.db"
CONVERSATIONS_DB = DATA_DIR / "conversations.db"
SFT_DATASET_PATH = DATA_DIR / "training" / "sft_dataset.jsonl"
DPO_DATASET_PATH = DATA_DIR / "training" / "dpo_dataset.jsonl"
ADAPTERS_DIR = DATA_DIR / "adapters"
KPKG_DIR = DATA_DIR / "kpkg"
KPKG_CACHE_DIR = DATA_DIR / "kpkg" / ".sqlite_mount_cache"
MICRO_LLM_DIR = DATA_DIR / "micro_llm"
CLUSTER_DIR = DATA_DIR / "cluster"
EXPORTS_DIR = DATA_DIR / "exports"
LOGS_DIR = DATA_DIR / "logs"
APP_LOG_PATH = LOGS_DIR / "jelsi.log"
AUDIT_LOG_PATH = DATA_DIR / "guardrail_audit.jsonl"


def seed_bundled_kpkgs() -> int:
    """Copy shipped prebuilt .kpkg packs into the user's KPKG_DIR on first launch if missing."""
    if not BUNDLED_KPKG_DIR.exists():
        return 0
    KPKG_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in sorted(BUNDLED_KPKG_DIR.glob("*.kpkg")):
        dest = KPKG_DIR / src.name
        if not dest.exists():
            try:
                shutil.copy2(src, dest)
                copied += 1
            except Exception:
                continue
    return copied


def seed_bundled_runtime() -> int:
    """Copy pre-bundled llama-server runtime binaries into RUNTIME_DIR on first launch if missing."""
    if not BUNDLED_RUNTIME_DIR.exists():
        return 0
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    if (RUNTIME_DIR / exe_name).exists():
        return 0
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in sorted(BUNDLED_RUNTIME_DIR.iterdir()):
        if not src.is_file():
            continue
        dest = RUNTIME_DIR / src.name
        if not dest.exists():
            try:
                shutil.copy2(src, dest)
                copied += 1
            except Exception:
                continue
    return copied


def ensure_directories() -> None:
    dirs = [
        DATA_DIR,
        MODELS_DIR,
        RUNTIME_DIR,
        SFT_DATASET_PATH.parent,
        ADAPTERS_DIR,
        KPKG_DIR,
        KPKG_CACHE_DIR,
        MICRO_LLM_DIR,
        CLUSTER_DIR,
        EXPORTS_DIR,
        LOGS_DIR,
    ]
    if not IS_FROZEN:
        dirs.append(ASSETS_DIR)
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    seed_bundled_kpkgs()
    seed_bundled_runtime()
