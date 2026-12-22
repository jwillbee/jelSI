"""Named jelMesh Groups / Channels & TLP-Safe Shared .kpkg Pack Subscriptions.

Enables distributed research groups and SOC teams to organize trusted peers into named groups
(e.g., 'Malware Research', 'IR Blue Team', 'Genomics Lab') with group-level TLP ceilings
and 1-click PQC-encrypted .kpkg pack auto-sync across members.
"""
from __future__ import annotations

import json
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.logging_utils import log_event
from ..kpkg.package import normalize_tlp, tlp_allowed
from ..paths import CLUSTER_DIR, ensure_directories

GROUPS_PATH = CLUSTER_DIR / "mesh_groups.json"


class MeshGroupManager:
    def __init__(self, path: Path = GROUPS_PATH) -> None:
        ensure_directories()
        self.path = Path(path)
        self._lock = threading.RLock()
        self._groups: dict[str, dict[str, Any]] = self._load()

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
        tmp.write_text(json.dumps(self._groups, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def create_group(
        self,
        name: str,
        *,
        description: str = "",
        max_tlp: str = "TLP:GREEN",
        member_node_ids: list[str] | None = None,
        shared_kpkg_ids: list[str] | None = None,
        auto_sync_kpkgs: bool = True,
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()[:80]
        if not clean_name:
            raise ValueError("Group name is required.")
        gid = f"grp_{secrets.token_hex(6)}"
        now = datetime.now(timezone.utc).isoformat()
        rec = {
            "group_id": gid,
            "name": clean_name,
            "description": (description or "").strip()[:240],
            "max_tlp": normalize_tlp(max_tlp),
            "member_node_ids": sorted({str(x).strip() for x in (member_node_ids or []) if str(x).strip()}),
            "shared_kpkg_ids": sorted({str(x).strip() for x in (shared_kpkg_ids or []) if str(x).strip()}),
            "auto_sync_kpkgs": bool(auto_sync_kpkgs),
            "created_at": now,
            "updated_at": now,
            "last_synced_at": "",
        }
        with self._lock:
            self._groups[gid] = rec
            self._save_unlocked()
        log_event("mesh_group", "created", group_id=gid, name=clean_name, max_tlp=rec["max_tlp"])
        return dict(rec)

    def list_groups(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._groups.values()]

    def get_group(self, group_id: str) -> dict[str, Any]:
        with self._lock:
            if group_id not in self._groups:
                raise ValueError(f"Unknown mesh group: {group_id}")
            return dict(self._groups[group_id])

    def update_group(
        self,
        group_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        max_tlp: str | None = None,
        member_node_ids: list[str] | None = None,
        shared_kpkg_ids: list[str] | None = None,
        auto_sync_kpkgs: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if group_id not in self._groups:
                raise ValueError(f"Unknown mesh group: {group_id}")
            rec = self._groups[group_id]
            if name is not None and name.strip():
                rec["name"] = name.strip()[:80]
            if description is not None:
                rec["description"] = description.strip()[:240]
            if max_tlp is not None:
                rec["max_tlp"] = normalize_tlp(max_tlp)
            if member_node_ids is not None:
                rec["member_node_ids"] = sorted({str(x).strip() for x in member_node_ids if str(x).strip()})
            if shared_kpkg_ids is not None:
                rec["shared_kpkg_ids"] = sorted({str(x).strip() for x in shared_kpkg_ids if str(x).strip()})
            if auto_sync_kpkgs is not None:
                rec["auto_sync_kpkgs"] = bool(auto_sync_kpkgs)
            rec["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._save_unlocked()
            return dict(rec)

    def delete_group(self, group_id: str) -> bool:
        with self._lock:
            if group_id in self._groups:
                del self._groups[group_id]
                self._save_unlocked()
                return True
            return False

    def share_kpkg_with_group(self, core: Any, group_id: str, package_id: str) -> dict[str, Any]:
        """Add a local .kpkg to a group's shared list ONLY if its TLP does not exceed the group's max_tlp."""
        grp = self.get_group(group_id)
        pkg_meta = next(
            (p for p in core.kpkg.list_packages() if not p.get("error") and p.get("package_id") == package_id),
            None,
        )
        if not pkg_meta:
            raise ValueError(f"Knowledge Pack '{package_id}' not found.")
        if pkg_meta.get("privacy", "shareable") == "private":
            raise PermissionError(f"Private Knowledge Pack '{package_id}' cannot be shared with a group.")
        pkg_tlp = normalize_tlp(pkg_meta.get("tlp"))
        if not tlp_allowed(pkg_tlp, grp["max_tlp"]):
            raise PermissionError(
                f"TLP violation: pack '{package_id}' is {pkg_tlp}, which exceeds group '{grp['name']}' ceiling ({grp['max_tlp']})."
            )
        cur = set(grp["shared_kpkg_ids"])
        cur.add(package_id)
        return self.update_group(group_id, shared_kpkg_ids=sorted(cur))

    def sync_group_kpkgs(self, core: Any, group_id: str) -> dict[str, Any]:
        """Pull new/updated TLP-permitted .kpkg packs from all trusted members in this group over the PQC tunnel."""
        grp = self.get_group(group_id)
        cfg = core.config.get()
        synced: list[dict[str, Any]] = []
        skipped: list[str] = []
        errors: list[str] = []

        for node_id in grp.get("member_node_ids") or []:
            try:
                cat = core.mesh.fetch_peer_kpkg_catalog(node_id, cfg)
                if not cat.get("visible"):
                    continue
                for pk in cat.get("packages") or []:
                    pid = str(pk.get("package_id") or "")
                    if not pid:
                        continue
                    pk_tlp = normalize_tlp(pk.get("tlp"))
                    if not tlp_allowed(pk_tlp, grp["max_tlp"]):
                        skipped.append(f"{pid} ({pk_tlp} > {grp['max_tlp']})")
                        continue
                    # If group specifies explicit shared_kpkg_ids, honor that allowlist; otherwise sync all TLP-safe packs
                    if grp["shared_kpkg_ids"] and pid not in grp["shared_kpkg_ids"]:
                        continue
                    if pk.get("already_installed"):
                        continue
                    dl = core.mesh.download_peer_kpkg(node_id, pid, cfg)
                    synced.append({"peer_id": node_id, "package_id": pid, "name": dl.get("installed", {}).get("name", pid)})
            except Exception as exc:
                errors.append(f"{node_id}: {exc}")

        with self._lock:
            self._groups[group_id]["last_synced_at"] = datetime.now(timezone.utc).isoformat()
            self._save_unlocked()

        log_event("mesh_group", "kpkgs_synced", group_id=group_id, synced=len(synced), errors=len(errors))
        return {"group_id": group_id, "synced": synced, "skipped": skipped, "errors": errors}
