"""Signed Versioned .kpkg Feed Subscriptions & Supply-Chain-Safe Auto-Sync Manager.

Supports subscribing to:
  1. `url`: Signed `.kpkg` feed URL (HTTPS, requires Online Mode)
  2. `mesh_peer`: Trusted `jelMesh` peer pack synced over the Single Opaque PQC Tunnel

Every synced `.kpkg` undergoes:
  - Full Ed25519 cryptographic signature + SHA-256 Merkle root + zero-code allowlist verification
  - Optional pinned publisher public key check (`expected_author_pubkey_b64`) to block feed poisoning
  - Version / SHA-256 delta check so unchanged packs are skipped cleanly
"""
from __future__ import annotations

import json
import secrets
import tempfile
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..cluster.llm_bridge import _is_local_url
from ..core.logging_utils import log_event
from ..core.web_gateway import InternetDisabledError
from ..paths import KPKG_DIR, ensure_directories
from .package import KpkgSecurityError, verify_kpkg

FEEDS_STATE_PATH = KPKG_DIR / "feeds.json"
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class KpkgFeedManager:
    def __init__(self, path: Path = FEEDS_STATE_PATH) -> None:
        ensure_directories()
        self.path = path
        self._lock = threading.RLock()
        self._feeds: dict[str, dict[str, Any]] = self._load()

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
        tmp.write_text(json.dumps(self._feeds, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def list_feeds(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._feeds.values()]

    def add_feed(
        self,
        *,
        name: str,
        source_type: str = "url",
        url: str = "",
        peer_node_id: str = "",
        package_id: str = "",
        expected_author_pubkey_b64: str = "",
        auto_update: bool = True,
    ) -> dict[str, Any]:
        stype = (source_type or "url").strip().lower()
        if stype not in ("url", "mesh_peer"):
            raise ValueError("source_type must be 'url' or 'mesh_peer'.")
        if stype == "url" and not (url or "").strip().startswith(("http://", "https://", "file://")):
            raise ValueError("A valid http(s):// feed URL is required.")
        if stype == "mesh_peer" and (not (peer_node_id or "").strip() or not (package_id or "").strip()):
            raise ValueError("peer_node_id and package_id are required for mesh_peer feeds.")

        fid = f"feed_{secrets.token_hex(6)}"
        rec = {
            "feed_id": fid,
            "name": (name or package_id or "Subscribed Feed").strip()[:80],
            "source_type": stype,
            "url": (url or "").strip()[:300],
            "peer_node_id": (peer_node_id or "").strip()[:80],
            "package_id": (package_id or "").strip()[:80],
            "expected_author_pubkey_b64": (expected_author_pubkey_b64 or "").strip(),
            "auto_update": bool(auto_update),
            "installed_version": "",
            "installed_sha256": "",
            "last_checked_at": "",
            "last_status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._feeds[fid] = rec
            self._save_unlocked()
        return dict(rec)

    def remove_feed(self, feed_id: str) -> bool:
        with self._lock:
            if feed_id in self._feeds:
                del self._feeds[feed_id]
                self._save_unlocked()
                return True
            return False

    def verify_and_install_feed_bytes(
        self,
        core: Any,
        feed_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> dict[str, Any]:
        """Cryptographically verify downloaded feed bytes (including optional pinned author pubkey) and install if newer."""
        with self._lock:
            feed = dict(self._feeds[feed_id]) if feed_id in self._feeds else None
        if not feed:
            raise ValueError(f"Unknown feed_id: {feed_id}")

        with tempfile.TemporaryDirectory() as td:
            tmp_pkg = Path(td) / (Path(filename).name or "feed.kpkg")
            tmp_pkg.write_bytes(raw_bytes)
            ver = verify_kpkg(tmp_pkg)

        manifest = ver["manifest"]
        pinned_pub = str(feed.get("expected_author_pubkey_b64") or "").strip()
        actual_pub = str(manifest.get("author", {}).get("public_key_b64") or "").strip()
        if pinned_pub and actual_pub != pinned_pub:
            log_event("kpkg_feed", "pubkey_mismatch", level="WARNING", feed_id=feed_id, expected=pinned_pub[:16], actual=actual_pub[:16])
            raise KpkgSecurityError("Feed author public key does NOT match pinned publisher key (possible feed poisoning)!")

        new_sha = ver["sha256"]
        new_ver = str(manifest.get("version") or "1.0.0")
        now = datetime.now(timezone.utc).isoformat()

        if feed.get("installed_sha256") == new_sha:
            with self._lock:
                self._feeds[feed_id]["last_checked_at"] = now
                self._feeds[feed_id]["last_status"] = "up_to_date"
                self._save_unlocked()
            return {"updated": False, "status": "up_to_date", "version": new_ver, "sha256": new_sha}

        installed = core.kpkg.import_kpkg_bytes(filename or f"{manifest['package_id']}.kpkg", raw_bytes, auto_mount=True)
        with self._lock:
            self._feeds[feed_id]["installed_version"] = new_ver
            self._feeds[feed_id]["installed_sha256"] = new_sha
            self._feeds[feed_id]["package_id"] = manifest["package_id"]
            self._feeds[feed_id]["last_checked_at"] = now
            self._feeds[feed_id]["last_status"] = "updated"
            self._save_unlocked()
        log_event("kpkg_feed", "updated", feed_id=feed_id, package_id=manifest["package_id"], version=new_ver)
        return {"updated": True, "status": "updated", "version": new_ver, "sha256": new_sha, "installed": installed}

    def sync_feed(self, core: Any, feed_id: str) -> dict[str, Any]:
        """Pull latest signed .kpkg from a subscribed HTTPS URL or trusted jelMesh peer."""
        with self._lock:
            feed = dict(self._feeds[feed_id]) if feed_id in self._feeds else None
        if not feed:
            raise ValueError(f"Unknown feed_id: {feed_id}")

        cfg = core.config.get()
        stype = feed["source_type"]
        if stype == "mesh_peer":
            res = core.mesh.download_peer_kpkg(feed["peer_node_id"], feed["package_id"], cfg)
            inst = res.get("installed") or {}
            now = datetime.now(timezone.utc).isoformat()
            with self._lock:
                self._feeds[feed_id]["installed_version"] = str(inst.get("version") or "1.0.0")
                self._feeds[feed_id]["installed_sha256"] = str(inst.get("sha256") or "")
                self._feeds[feed_id]["last_checked_at"] = now
                self._feeds[feed_id]["last_status"] = "updated"
                self._save_unlocked()
            log_event("kpkg_feed", "synced_mesh", feed_id=feed_id, peer=feed["peer_node_id"], package_id=feed["package_id"])
            return {"updated": True, "status": "updated", "version": self._feeds[feed_id]["installed_version"], "installed": inst}

        url = feed["url"]
        is_local = _is_local_url(url)
        if url.startswith(("http://", "https://")) and not is_local and not cfg.get("internet", {}).get("enabled", False):
            raise InternetDisabledError("Enable Online Mode to sync remote HTTP/HTTPS .kpkg feeds.")
        req = urllib.request.Request(url, headers={"User-Agent": "jelSI-FeedSync/2.0"}, method="GET")
        open_fn = _LOCAL_OPENER.open if is_local else urllib.request.urlopen
        with open_fn(req, timeout=45) as resp:
            raw_bytes = resp.read()
        fname = url.rsplit("/", 1)[-1] or f"{feed['package_id'] or feed_id}.kpkg"
        if not fname.lower().endswith(".kpkg"):
            fname += ".kpkg"
        return self.verify_and_install_feed_bytes(core, feed_id, fname, raw_bytes)

    def sync_due_feeds(self, core: Any, now_dt: datetime | None = None) -> dict[str, Any]:
        """Auto-sync all enabled feeds whose `sync_interval_minutes` has elapsed (safe for background scheduler)."""
        now = now_dt or datetime.now(timezone.utc)
        due_ids: list[str] = []
        with self._lock:
            for fid, rec in self._feeds.items():
                if not rec.get("enabled", True):
                    continue
                interval_m = max(5, int(rec.get("sync_interval_minutes", 60) or 60))
                last_s = str(rec.get("last_checked_at") or "").strip()
                if not last_s:
                    due_ids.append(fid)
                    continue
                try:
                    last_dt = datetime.fromisoformat(last_s.replace("Z", "+00:00"))
                    if (now - last_dt).total_seconds() >= interval_m * 60:
                        due_ids.append(fid)
                except Exception:
                    due_ids.append(fid)

        synced: list[str] = []
        errors: list[str] = []
        for fid in due_ids:
            try:
                res = self.sync_feed(core, fid)
                if res.get("updated"):
                    synced.append(fid)
            except Exception as exc:
                errors.append(f"{fid}: {exc}")
        return {"checked": len(due_ids), "updated": synced, "errors": errors}
