"""Physical & Cloud External Storage Manager for jelSI.

Supports:
1. Physical external drives (USB SSD/HDD, SD card, secondary internal drives, NAS/SMB mounts)
   with automatic cross-platform drive discovery and quick I/O latency probing.
2. Cloud storage connections:
   - Synced cloud drives (OneDrive, Google Drive, Dropbox, iCloud local mount)
   - Remote cloud endpoints (S3-compatible / R2 / MinIO / WebDAV / Azure / GCS), gated by Offline Mode.
All external connections carry explicit performance/response-time impact warnings.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR, PROJECT_ROOT, ensure_directories
from .web_gateway import InternetDisabledError

STORAGE_STORE_PATH = DATA_DIR / "external_storage.json"

PERFORMANCE_WARNING_PHYSICAL = (
    "External physical storage (USB/SD/NAS) can increase model load times, grounding retrieval latency, "
    "and overall response times compared to internal NVMe/SSD storage."
)
PERFORMANCE_WARNING_CLOUD = (
    "Cloud storage connections depend on network bandwidth and sync latency, which may significantly impact "
    "response times and model availability—especially in offline mode."
)

WIN_DRIVE_TYPES = {
    2: "Removable (USB/SD)",
    3: "Fixed Drive",
    4: "Network / NAS",
    6: "RAM Disk",
}


def _safe_disk_usage(path: Path) -> tuple[float, float]:
    try:
        du = shutil.disk_usage(str(path))
        return round(du.total / 1024**3, 1), round(du.free / 1024**3, 1)
    except Exception:
        return 0.0, 0.0


def _dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return round(total / 1024**3, 3)


def discover_external_drives() -> list[dict[str, Any]]:
    """Discover mounted secondary/external physical drives and synced cloud folders cross-platform."""
    found: list[dict[str, Any]] = []
    sys_name = platform.system()
    project_anchor = str(PROJECT_ROOT.resolve()).lower()[:3]

    if sys_name == "Windows":
        try:
            bitmask = ctypes.windll.kernel32.GetLogicalDrives()
            for idx in range(26):
                if not (bitmask & (1 << idx)):
                    continue
                letter = chr(65 + idx)
                root = f"{letter}:\\"
                dtype = ctypes.windll.kernel32.GetDriveTypeW(root)
                if dtype not in (2, 3, 4):
                    continue
                total_gb, free_gb = _safe_disk_usage(Path(root))
                if total_gb <= 0:
                    continue
                is_primary = root.lower() == project_anchor
                found.append(
                    {
                        "label": f"Drive {letter}: ({WIN_DRIVE_TYPES.get(dtype, 'Drive')})",
                        "path": root,
                        "kind": "physical",
                        "drive_type": WIN_DRIVE_TYPES.get(dtype, "Drive"),
                        "is_primary_os_drive": is_primary,
                        "total_gb": total_gb,
                        "free_gb": free_gb,
                    }
                )
        except Exception:
            pass

        # Detect common synced cloud folders under USERPROFILE
        home = Path.home()
        for cname in ("OneDrive", "Google Drive", "Dropbox", "iCloudDrive"):
            cand = home / cname
            try:
                if not (cand.exists() and cand.is_dir()):
                    continue
            except OSError:
                continue
            total_gb, free_gb = _safe_disk_usage(cand)
            found.append(
                {
                    "label": f"{cname} (Synced Cloud Folder)",
                    "path": str(cand),
                    "kind": "cloud_sync",
                    "drive_type": "Synced Cloud",
                    "is_primary_os_drive": False,
                    "total_gb": total_gb,
                    "free_gb": free_gb,
                }
            )
    elif sys_name == "Darwin":
        vols = Path("/Volumes")
        if vols.exists():
            for p in sorted(vols.iterdir()):
                if p.is_dir() and p.name != "Macintosh HD":
                    total_gb, free_gb = _safe_disk_usage(p)
                    found.append(
                        {
                            "label": f"{p.name} (External Volume)",
                            "path": str(p),
                            "kind": "physical",
                            "drive_type": "External Volume",
                            "is_primary_os_drive": False,
                            "total_gb": total_gb,
                            "free_gb": free_gb,
                        }
                    )
        cloud_dir = Path.home() / "Library" / "CloudStorage"
        if cloud_dir.exists():
            for p in sorted(cloud_dir.iterdir()):
                if p.is_dir():
                    total_gb, free_gb = _safe_disk_usage(p)
                    found.append(
                        {
                            "label": f"{p.name} (Synced Cloud)",
                            "path": str(p),
                            "kind": "cloud_sync",
                            "drive_type": "Synced Cloud",
                            "is_primary_os_drive": False,
                            "total_gb": total_gb,
                            "free_gb": free_gb,
                        }
                    )
    else:
        user = os.environ.get("USER", "")
        for base in (Path("/media") / user, Path("/run/media") / user, Path("/mnt")):
            if base.exists():
                for p in sorted(base.iterdir()):
                    if p.is_dir():
                        total_gb, free_gb = _safe_disk_usage(p)
                        if total_gb > 0:
                            found.append(
                                {
                                    "label": f"{p.name} ({base})",
                                    "path": str(p),
                                    "kind": "physical",
                                    "drive_type": "Mounted Volume",
                                    "is_primary_os_drive": False,
                                    "total_gb": total_gb,
                                    "free_gb": free_gb,
                                }
                            )
    return found


def probe_local_io(target_dir: Path) -> dict[str, Any]:
    """Measure quick write/read latency on a mounted directory (256 KB scratch block)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    probe_file = target_dir / ".jellm_io_probe.tmp"
    payload = os.urandom(256 * 1024)
    try:
        t0 = time.perf_counter()
        probe_file.write_bytes(payload)
        t1 = time.perf_counter()
        _ = probe_file.read_bytes()
        t2 = time.perf_counter()
        write_ms = round((t1 - t0) * 1000.0, 2)
        read_ms = round((t2 - t1) * 1000.0, 2)
        read_mb_s = round(0.25 / max(1e-5, (t2 - t1)), 1)
        return {
            "writable": True,
            "write_ms": write_ms,
            "read_ms": read_ms,
            "read_mb_s": read_mb_s,
        }
    except Exception as exc:
        return {"writable": False, "error": str(exc)}
    finally:
        probe_file.unlink(missing_ok=True)


class ExternalStorageManager:
    def __init__(self, store_path: Path = STORAGE_STORE_PATH) -> None:
        ensure_directories()
        self.store_path = store_path
        self._lock = threading.RLock()
        self._connections: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if self.store_path.exists():
            try:
                return json.loads(self.store_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return []

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self._connections, indent=2), encoding="utf-8")

    def list_connections(self, include_secrets: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for c in self._connections:
                item = dict(c)
                if not include_secrets:
                    item["has_credentials"] = bool(item.get("secret_key") or item.get("access_key"))
                    item["secret_key"] = ""
                    item["access_key"] = ""
                # Refresh live disk stats for local/mounted targets
                if item["kind"] in ("physical", "cloud_sync") and item.get("path"):
                    p = Path(item["path"])
                    item["mounted"] = p.exists()
                    if p.exists():
                        tot, free = _safe_disk_usage(p)
                        item["total_gb"] = tot
                        item["free_gb"] = free
                        item["used_by_jellm_gb"] = _dir_size_gb(p / "jelSI")
                else:
                    item["mounted"] = True
                out.append(item)
            return out

    def connect(
        self,
        name: str,
        kind: str,
        path: str = "",
        provider: str = "local_drive",
        endpoint_url: str = "",
        bucket: str = "",
        prefix: str = "jellm/",
        access_key: str = "",
        secret_key: str = "",
        allocated_gb: float = 100.0,
        store_models: bool = True,
        store_backups: bool = True,
        acknowledged_latency_warning: bool = True,
    ) -> dict[str, Any]:
        kind = kind.strip().lower()
        if kind not in ("physical", "cloud_sync", "cloud_remote"):
            raise ValueError("kind must be 'physical', 'cloud_sync', or 'cloud_remote'.")

        io_stats: dict[str, Any] = {}
        total_gb = float(allocated_gb)
        free_gb = float(allocated_gb)
        clean_path = ""

        if kind in ("physical", "cloud_sync"):
            if not path.strip():
                raise ValueError("A mount path or folder path is required for physical or synced cloud storage.")
            target = Path(path.strip()).expanduser()
            if not target.exists():
                raise ValueError(f"Storage path does not exist or drive is not mounted: {target}")
            clean_path = str(target)
            jellm_root = target / "jelSI"
            (jellm_root / "models").mkdir(parents=True, exist_ok=True)
            (jellm_root / "exports").mkdir(parents=True, exist_ok=True)
            io_stats = probe_local_io(jellm_root)
            total_gb, free_gb = _safe_disk_usage(target)
            # Default external allocation to min(requested, free space on that drive)
            max_alloc = max(5.0, free_gb)
            allocated_gb = min(max(5.0, float(allocated_gb)), max_alloc)
            warning = PERFORMANCE_WARNING_PHYSICAL if kind == "physical" else PERFORMANCE_WARNING_CLOUD
            impact = "moderate" if kind == "physical" else "high"
        else:
            if not endpoint_url.strip():
                raise ValueError("An endpoint URL (e.g., S3, R2, MinIO, or WebDAV URL) is required for remote cloud storage.")
            warning = PERFORMANCE_WARNING_CLOUD
            impact = "high"

        entry = {
            "id": "stor-" + uuid.uuid4().hex[:10],
            "name": name.strip() or (Path(clean_path).name if clean_path else f"{provider}:{bucket or endpoint_url}"),
            "kind": kind,
            "provider": provider.strip().lower() or ("local_drive" if kind == "physical" else "cloud"),
            "path": clean_path,
            "endpoint_url": endpoint_url.strip().rstrip("/"),
            "bucket": bucket.strip(),
            "prefix": prefix.strip() or "jellm/",
            "access_key": access_key.strip(),
            "secret_key": secret_key.strip(),
            "allocated_gb": round(max(10.0, float(allocated_gb)), 1),
            "total_gb": total_gb,
            "free_gb": free_gb,
            "store_models": bool(store_models),
            "store_backups": bool(store_backups),
            "enabled": True,
            "impact_level": impact,
            "latency_warning": warning,
            "acknowledged_latency_warning": bool(acknowledged_latency_warning),
            "io_stats": io_stats,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._lock:
            self._connections.append(entry)
            self._save()

        safe = dict(entry)
        safe["has_credentials"] = bool(entry["access_key"] or entry["secret_key"])
        safe["access_key"] = ""
        safe["secret_key"] = ""
        return safe

    def update_connection(
        self,
        conn_id: str,
        enabled: bool | None = None,
        allocated_gb: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            for c in self._connections:
                if c["id"] == conn_id:
                    if enabled is not None:
                        c["enabled"] = bool(enabled)
                    if allocated_gb is not None:
                        req = max(5.0, float(allocated_gb))
                        if c["kind"] in ("physical", "cloud_sync") and c.get("path"):
                            p = Path(c["path"])
                            if p.exists():
                                _, free = _safe_disk_usage(p)
                                used = _dir_size_gb(p / "jelSI")
                                cap = round(max(5.0, free + used), 1)
                                req = min(req, cap)
                        c["allocated_gb"] = round(req, 1)
                    self._save()
                    return dict(c)
        raise ValueError(f"Unknown storage connection: {conn_id}")

    def set_enabled(self, conn_id: str, enabled: bool) -> dict[str, Any]:
        return self.update_connection(conn_id, enabled=enabled)

    def disconnect(self, conn_id: str) -> bool:
        with self._lock:
            before = len(self._connections)
            self._connections = [c for c in self._connections if c["id"] != conn_id]
            if len(self._connections) != before:
                self._save()
                return True
            return False

    def get_model_directories(self) -> list[dict[str, Any]]:
        """Return enabled external model directories (for ModelManager scanning & download targeting)."""
        dirs: list[dict[str, Any]] = []
        with self._lock:
            for c in self._connections:
                if not c.get("enabled", True) or not c.get("store_models", True):
                    continue
                if c["kind"] in ("physical", "cloud_sync") and c.get("path"):
                    mdir = Path(c["path"]) / "jelSI" / "models"
                    if mdir.exists():
                        dirs.append(
                            {
                                "id": c["id"],
                                "name": c["name"],
                                "kind": c["kind"],
                                "models_dir": mdir,
                                "latency_warning": c["latency_warning"],
                            }
                        )
        return dirs

    def capacity_summary(self) -> dict[str, float]:
        """Compute total/free/used/allocated GB contributed by active external storage."""
        total = 0.0
        free = 0.0
        used = 0.0
        allocated = 0.0
        seen_roots: set[str] = set()
        project_anchor = str(PROJECT_ROOT.resolve()).lower()[:3]

        for c in self.list_connections():
            if not c.get("enabled", True):
                continue
            alloc = float(c.get("allocated_gb", 0.0))
            if c["kind"] in ("physical", "cloud_sync") and c.get("mounted") and c.get("path"):
                drive_free = float(c.get("free_gb", 0.0))
                drive_used = float(c.get("used_by_jellm_gb", 0.0))
                eff_alloc = min(alloc, max(5.0, drive_free + drive_used))
                anchor = str(Path(c["path"]).resolve()).lower()[:3]
                if platform.system() == "Windows" and anchor == project_anchor:
                    used += drive_used
                    continue
                if anchor in seen_roots:
                    continue
                seen_roots.add(anchor)
                total += float(c.get("total_gb", 0.0))
                free += drive_free
                used += drive_used
                allocated += eff_alloc
            elif c["kind"] == "cloud_remote":
                total += alloc
                free += alloc
                allocated += alloc

        return {
            "external_total_gb": round(total, 1),
            "external_free_gb": round(free, 1),
            "external_used_gb": round(used, 2),
            "external_allocated_gb": round(allocated, 1),
        }

    def test_connection(self, conn_id: str, internet_enabled: bool) -> dict[str, Any]:
        with self._lock:
            conn = next((dict(c) for c in self._connections if c["id"] == conn_id), None)
        if not conn:
            raise ValueError(f"Unknown storage connection: {conn_id}")

        if conn["kind"] in ("physical", "cloud_sync"):
            p = Path(conn["path"])
            if not p.exists():
                return {"ok": False, "error": f"Path is not currently mounted: {p}"}
            stats = probe_local_io(p / "jelSI")
            tot, free = _safe_disk_usage(p)
            return {
                "ok": bool(stats.get("writable", False)),
                "kind": conn["kind"],
                "total_gb": tot,
                "free_gb": free,
                "io_stats": stats,
                "latency_warning": conn["latency_warning"],
            }

        # Remote cloud endpoint test (requires Internet Access ON)
        if not internet_enabled:
            raise InternetDisabledError(
                "Internet Access is OFF (Offline Mode). Enable Internet Access in Settings to test remote cloud storage."
            )
        t0 = time.perf_counter()
        req = urllib.request.Request(conn["endpoint_url"], method="HEAD", headers={"User-Agent": "jelSI-Storage/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "ok": True,
                    "http_status": resp.status,
                    "latency_ms": ms,
                    "latency_warning": conn["latency_warning"],
                }
        except urllib.error.HTTPError as he:
            # S3/R2 endpoints often return 403/405 on unsigned HEAD, which still confirms network reachability
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": he.code in (200, 301, 302, 400, 403, 405),
                "http_status": he.code,
                "latency_ms": ms,
                "note": "Endpoint reachable (authentication required for bucket operations).",
                "latency_warning": conn["latency_warning"],
            }

    def sync_file_to_connection(self, conn_id: str, local_file: Path, internet_enabled: bool) -> dict[str, Any]:
        with self._lock:
            conn = next((dict(c) for c in self._connections if c["id"] == conn_id), None)
        if not conn:
            raise ValueError(f"Unknown storage connection: {conn_id}")
        if not local_file.exists():
            raise ValueError(f"Local file not found: {local_file}")

        if conn["kind"] in ("physical", "cloud_sync"):
            dest_dir = Path(conn["path"]) / "jelSI" / "exports"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / local_file.name
            t0 = time.perf_counter()
            shutil.copy2(local_file, dest)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "synced": True,
                "destination": str(dest),
                "elapsed_ms": ms,
                "latency_warning": conn["latency_warning"],
            }

        if not internet_enabled:
            raise InternetDisabledError(
                "Internet Access is OFF (Offline Mode). Enable Internet Access in Settings to sync to remote cloud storage."
            )
        # Upload via HTTP PUT for WebDAV / pre-signed S3/R2 URLs
        prefix = conn.get("prefix", "jellm/").strip("/")
        target_url = f"{conn['endpoint_url']}/{prefix}/{local_file.name}" if prefix else f"{conn['endpoint_url']}/{local_file.name}"
        t0 = time.perf_counter()
        req = urllib.request.Request(
            target_url,
            data=local_file.read_bytes(),
            method="PUT",
            headers={"Content-Type": "application/octet-stream", "User-Agent": "jelSI-Storage/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "synced": True,
                "destination": target_url,
                "http_status": resp.status,
                "elapsed_ms": ms,
                "latency_warning": conn["latency_warning"],
            }
