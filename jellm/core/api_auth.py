"""Scoped Bearer / API Key Authentication for jelSI Embedded & Headless Integrations.

Designed for external systems like jelSOAR, CI pipelines, and multi-user servers:
- Keys are prefixed `jelsi_sk_` and stored ONLY as SHA-256 digests in `data/api_keys.json`
- Constant-time hash verification (`hmac.compare_digest`)
- Granular scopes: `chat`, `kpkg:read`, `kpkg:write`, `studio`, `mesh`, `admin`
- Zero friction for local desktop loopback UI unless `require_auth_on_loopback` is explicitly enabled
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR, ensure_directories

API_KEYS_PATH = DATA_DIR / "api_keys.json"

VALID_SCOPES = ("chat", "kpkg:read", "kpkg:write", "studio", "mesh", "admin")


def _sha256_hex(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def required_scope_for_request(method: str, path: str) -> str | None:
    """Map an HTTP (method, path) to the required API key scope, or None for public/PQC-signed routes."""
    p = (path or "").strip()
    m = (method or "GET").upper()
    # Static assets, root UI, health, and P2P PQC-authenticated routes have their own auth
    if p in ("/", "/api/health") or p.startswith("/static/") or p.startswith("/api/v1/cluster/"):
        return None
    if p.startswith("/api/chat") or p.startswith("/v1/chat") or p.startswith("/api/conversations") or p == "/api/spellcheck":
        return "chat"
    if p.startswith("/api/kpkg/"):
        if m == "GET" or p.endswith("/route-test") or p.endswith("/suggest-target") or p.startswith("/api/kpkg/records/"):
            return "kpkg:read"
        return "kpkg:write"
    if p.startswith("/api/studio/") or p.startswith("/api/exports/") or p.startswith("/api/projects") or p.startswith("/api/vibe/"):
        return "studio"
    if p.startswith("/api/cluster/") or p.startswith("/api/mesh/"):
        return "mesh"
    if p.startswith("/api/"):
        return "admin"
    return None


class ApiKeyStore:
    """Thread-safe local store of SHA-256 hashed, scoped API keys."""

    def __init__(self, path: Path = API_KEYS_PATH) -> None:
        ensure_directories()
        self.path = path
        self._lock = threading.RLock()
        self._keys: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass
        return {}

    def _save_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._keys, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def create_key(self, name: str, scopes: list[str] | None = None, scope_id: str = "") -> dict[str, Any]:
        """Create a new scoped API key. Returns the plaintext `token` ONCE (only its SHA-256 is saved)."""
        clean_name = (name or "Integration Key").strip()[:64]
        clean_scopes = [s for s in (scopes or ["chat", "kpkg:read"]) if s in VALID_SCOPES]
        if not clean_scopes:
            raise ValueError(f"At least one valid scope is required: {', '.join(VALID_SCOPES)}")
        key_id = f"key_{secrets.token_hex(6)}"
        token = f"jelsi_sk_{secrets.token_urlsafe(32)}"
        now = datetime.now(timezone.utc).isoformat()
        rec = {
            "key_id": key_id,
            "name": clean_name,
            "prefix": token[:16] + "...",
            "token_sha256": _sha256_hex(token),
            "scopes": sorted(set(clean_scopes)),
            "bound_scope_id": str(scope_id or "").strip()[:80],
            "created_at": now,
            "last_used_at": "",
            "enabled": True,
        }
        with self._lock:
            self._keys[key_id] = rec
            self._save_unlocked()
        return {
            "key_id": key_id,
            "name": clean_name,
            "prefix": rec["prefix"],
            "token": token,
            "scopes": rec["scopes"],
            "bound_scope_id": rec["bound_scope_id"],
            "created_at": now,
        }

    def list_keys(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {k: v for k, v in rec.items() if k != "token_sha256"}
                for rec in self._keys.values()
            ]

    def revoke_key(self, key_id: str) -> bool:
        with self._lock:
            if key_id in self._keys:
                del self._keys[key_id]
                self._save_unlocked()
                return True
            return False

    def verify_token(self, token: str, required_scope: str | None = None) -> dict[str, Any] | None:
        """Verify plaintext token in constant time and check `required_scope`. Returns key metadata or None."""
        raw = (token or "").strip()
        if not raw.startswith("jelsi_sk_"):
            return None
        digest = _sha256_hex(raw)
        with self._lock:
            matched: dict[str, Any] | None = None
            for rec in self._keys.values():
                if not rec.get("enabled", True):
                    continue
                if hmac.compare_digest(str(rec.get("token_sha256", "")), digest):
                    matched = rec
                    break
            if matched is None:
                return None
            scopes = set(matched.get("scopes") or [])
            if required_scope and "admin" not in scopes and required_scope not in scopes:
                return None
            matched["last_used_at"] = datetime.now(timezone.utc).isoformat()
            self._save_unlocked()
            return {k: v for k, v in matched.items() if k != "token_sha256"}
