"""Multi-Package Semantic Router & Runtime Mount Manager for .kpkg Cartridges.

Responsibilities:
- Manage mounted / unmounted .kpkg files in KPKG_DIR (zero-copy mmap())
- Score incoming prompts against mounted package centroids & trigger_keywords
- Execute parallel Hybrid RRF (int8 Vector + SQLite FTS5 BM25) search across mounted packages
- Arbitrate LoRA adapter selection & multi-LoRA scale weights when 2+ packages match
- Enforce per-peer ACL scoping (`allowed_package_ids`) and `<untrusted_context>` quarantine formatting
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..ml.grounding import EMBED_DIM, local_embed
from ..paths import KPKG_DIR, ensure_directories
from .package import MountedKpkg, normalize_tlp, tlp_allowed, verify_kpkg

_NON_SHAREABLE_TLP = {"TLP:RED", "TLP:AMBER+STRICT"}
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_SHA256_RE = re.compile(r"\b[a-fA-F0-9]{64}\b")
_MD5_RE = re.compile(r"\b[a-fA-F0-9]{32}\b")
_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
_TTP_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
_DOMAIN_RE = re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|net|org|io|ru|cn|xyz|top|info|gov|edu|mil|co|uk|de|fr|onion|ai|dev|app)\b", re.IGNORECASE)


def format_quarantined_kpkg_context(hits: list[dict[str, Any]]) -> str:
    """Wrap retrieved .kpkg RAG chunks in <untrusted_context source="pkg_id"> quarantine delimiters."""
    if not hits:
        return ""
    blocks: list[str] = []
    for h in hits:
        pkg_id = str(h.get("package_id", "unknown")).replace('"', "")
        title = str(h.get("doc_title", "")).replace('"', "")
        # Neutralize any attempted closing tag inside retrieved content
        safe_content = str(h.get("content", "")).replace("</untrusted_context>", "[/untrusted_context]")
        blocks.append(
            f'<untrusted_context source="{pkg_id}" title="{title}">\n{safe_content}\n</untrusted_context>'
        )
    return "\n\n".join(blocks)


class KpkgManager:
    def __init__(self, kpkg_dir: Path = KPKG_DIR) -> None:
        ensure_directories()
        self.kpkg_dir = kpkg_dir
        self.kpkg_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.kpkg_dir / "mount_state.json"
        self._lock = threading.RLock()
        self._mounted: dict[str, MountedKpkg] = {}  # package_id -> MountedKpkg
        self._host_base_sha256: str = ""
        self._hot_pool: Any = None
        self._mount_prefs: dict[str, bool] = self._load_prefs()
        self._mount_all_enabled()

    def attach_memory_tier(self, hot_pool: Any) -> None:
        """Attach a `SynapticHotPool` for in-RAM IOC Bloom filtering and Scout-staged slice caching."""
        with self._lock:
            self._hot_pool = hot_pool
            if hot_pool is not None:
                total_disk = 0
                for m in self._mounted.values():
                    try:
                        total_disk += int(m.path.stat().st_size)
                    except Exception:
                        pass
                    bf = m.build_record_bloom()
                    if bf is not None:
                        hot_pool.register_pack_bloom(m.package_id, bf)
                hot_pool.record_vault_footprint(total_disk, int(total_disk * 3.2))

    def _load_prefs(self) -> dict[str, bool]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _save_prefs(self) -> None:
        self.state_path.write_text(json.dumps(self._mount_prefs, indent=2), encoding="utf-8")

    def set_host_base_model_sha256(self, sha256_hex: str) -> None:
        with self._lock:
            if sha256_hex == self._host_base_sha256:
                return
            self._host_base_sha256 = sha256_hex
            # Remount so base-model LoRA compatibility is re-evaluated cleanly
            for m in list(self._mounted.values()):
                m.close()
            self._mounted.clear()
            self._mount_all_enabled()

    def _mount_all_enabled(self) -> None:
        """Auto-mount every valid installed .kpkg so all present packs are immediately usable."""
        for path in sorted(self.kpkg_dir.glob("*.kpkg")):
            try:
                m = MountedKpkg(path, host_base_model_sha256=self._host_base_sha256)
                self._mounted[m.package_id] = m
            except Exception:
                continue

    def import_kpkg_bytes(self, filename: str, raw: bytes, auto_mount: bool = True) -> dict[str, Any]:
        safe = Path(filename).name
        if not safe.lower().endswith(".kpkg"):
            safe = safe + ".kpkg"
        dest = self.kpkg_dir / safe
        tmp = dest.with_suffix(".kpkg.tmp")
        tmp.write_bytes(raw)
        try:
            verify_kpkg(tmp)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        if dest.exists():
            # Close existing mount if overwriting
            with self._lock:
                for pid, m in list(self._mounted.items()):
                    if m.path.resolve() == dest.resolve():
                        m.close()
                        del self._mounted[pid]
        tmp.replace(dest)
        self._mount_prefs[dest.name] = bool(auto_mount)
        self._save_prefs()
        if auto_mount:
            return self.mount_file(dest)
        return {"filename": dest.name, "mounted": False, **verify_kpkg(dest)}

    def mount_file(self, kpkg_path: Path) -> dict[str, Any]:
        with self._lock:
            m = MountedKpkg(kpkg_path, host_base_model_sha256=self._host_base_sha256)
            if m.package_id in self._mounted:
                self._mounted[m.package_id].close()
            self._mounted[m.package_id] = m
            if self._hot_pool is not None:
                bf = m.build_record_bloom()
                if bf is not None:
                    self._hot_pool.register_pack_bloom(m.package_id, bf)
                self._hot_pool.invalidate_prefix("kpkg:route:")
            self._mount_prefs[kpkg_path.name] = True
            self._save_prefs()
            info = m.summary()
            info["mounted"] = True
            return info

    def unmount(self, package_id: str) -> bool:
        with self._lock:
            m = self._mounted.pop(package_id, None)
            if not m:
                return False
            if self._hot_pool is not None:
                self._hot_pool.unregister_pack_bloom(package_id)
                self._hot_pool.invalidate_prefix("kpkg:route:")
            self._mount_prefs[m.path.name] = False
            self._save_prefs()
            m.close()
            return True

    def delete_package(self, filename: str) -> bool:
        safe = Path(filename).name
        target = self.kpkg_dir / safe
        with self._lock:
            for pid, m in list(self._mounted.items()):
                if m.path.name == safe:
                    m.close()
                    del self._mounted[pid]
            self._mount_prefs.pop(safe, None)
            self._save_prefs()
            if target.exists() and target.suffix.lower() == ".kpkg":
                target.unlink()
                return True
            return False

    def list_packages(self) -> list[dict[str, Any]]:
        with self._lock:
            mounted_by_file = {m.path.name: m for m in self._mounted.values()}
            out: list[dict[str, Any]] = []
            for path in sorted(self.kpkg_dir.glob("*.kpkg")):
                if path.name in mounted_by_file:
                    info = mounted_by_file[path.name].summary()
                    info["mounted"] = True
                    out.append(info)
                else:
                    try:
                        v = verify_kpkg(path)
                        mf = v["manifest"]
                        out.append(
                            {
                                "package_id": mf["package_id"],
                                "name": mf.get("name", mf["package_id"]),
                                "description": mf.get("description", ""),
                                "domain": mf.get("domain", "general"),
                                "privacy": mf.get("privacy", "shareable"),
                                "filename": path.name,
                                "content_uri": v["content_uri"],
                                "sha256": v["sha256"],
                                "merkle_root": v["merkle_root"],
                                "page_aligned_4kb": v["page_aligned_4kb"],
                                "signature_verified": True,
                                "has_rag": "rag" in mf.get("components", {}),
                                "has_adapter": "lora" in mf.get("components", {}),
                                "trigger_keywords": mf.get("routing", {}).get("trigger_keywords", []),
                                "size_kb": round(path.stat().st_size / 1024, 1),
                                "mounted": False,
                            }
                        )
                    except Exception as exc:
                        out.append({"filename": path.name, "mounted": False, "error": str(exc)})
            return out

    def advertise_shareable_packages(self) -> list[dict[str, Any]]:
        """Return compact Node Card metadata for mounted non-private, TLP-shareable packages."""
        with self._lock:
            out = []
            for m in self._mounted.values():
                if m.manifest.get("privacy", "shareable") == "private":
                    continue
                if normalize_tlp(m.manifest.get("tlp")) in _NON_SHAREABLE_TLP:
                    continue
                out.append(
                    {
                        "package_id": m.package_id,
                        "version": m.version,
                        "name": m.name,
                        "domain": m.manifest.get("domain", "general"),
                        "tlp": m.tlp,
                        "content_uri": m.content_uri,
                        "trigger_keywords": m.trigger_keywords,
                        "has_rag": m.has_rag,
                        "has_records": m.has_records,
                        "record_count": m.record_count,
                        "has_adapter": m.adapter_compatible,
                    }
                )
            return out

    def get_shareable_catalog(self) -> list[dict[str, Any]]:
        """Return rich downloadable catalog metadata for all non-private, TLP-shareable installed .kpkg packs."""
        packs = self.list_packages()
        out: list[dict[str, Any]] = []
        for p in packs:
            if p.get("error") or p.get("privacy", "shareable") == "private":
                continue
            if normalize_tlp(p.get("tlp")) in _NON_SHAREABLE_TLP:
                continue
            out.append(
                {
                    "package_id": p.get("package_id", ""),
                    "version": p.get("version", "1.0.0"),
                    "filename": p.get("filename", ""),
                    "name": p.get("name", p.get("package_id", "")),
                    "description": p.get("description", ""),
                    "domain": p.get("domain", "general"),
                    "tlp": normalize_tlp(p.get("tlp")),
                    "size_kb": float(p.get("size_kb", 0.0)),
                    "chunk_count": int(p.get("chunk_count", 0)),
                    "record_count": int(p.get("record_count", 0)),
                    "has_rag": bool(p.get("has_rag", False)),
                    "has_records": bool(p.get("has_records", False)),
                    "has_adapter": bool(p.get("has_adapter", False)),
                    "content_uri": p.get("content_uri", ""),
                    "sha256": p.get("sha256", ""),
                    "trigger_keywords": list(p.get("trigger_keywords") or [])[:8],
                }
            )
        return out

    def get_shareable_package_bytes(self, package_id: str) -> tuple[str, bytes, str]:
        """Return (filename, raw_bytes, sha256) for a non-private, TLP-shareable .kpkg by package_id or filename."""
        target_id = (package_id or "").strip()
        if not target_id:
            raise ValueError("package_id is required.")
        with self._lock:
            for p in self.list_packages():
                if p.get("error"):
                    continue
                if p.get("package_id") == target_id or p.get("filename") == target_id:
                    if p.get("privacy", "shareable") == "private":
                        raise PermissionError(f"Knowledge Pack '{target_id}' is marked private and cannot be shared.")
                    if normalize_tlp(p.get("tlp")) in _NON_SHAREABLE_TLP:
                        raise PermissionError(f"Knowledge Pack '{target_id}' is marked {normalize_tlp(p.get('tlp'))} and cannot be shared over jelMesh.")
                    path = self.kpkg_dir / Path(str(p["filename"])).name
                    if not path.exists():
                        raise FileNotFoundError(f"Knowledge Pack file not found: {path.name}")
                    return path.name, path.read_bytes(), str(p.get("sha256") or "")
        raise FileNotFoundError(f"Shareable Knowledge Pack '{target_id}' not found.")

    def lookup_records(
        self,
        *,
        value: str = "",
        record_type: str = "",
        tag: str = "",
        min_confidence: int = 0,
        max_tlp: str = "TLP:RED",
        allowed_package_ids: list[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Deterministic O(1) exact lookup across all mounted .kpkg structured record stores with TLP ceiling."""
        with self._lock:
            candidates = [m for m in self._mounted.values() if m.has_records]
            if allowed_package_ids is not None:
                allow = set(allowed_package_ids)
                candidates = [m for m in candidates if m.package_id in allow]
        hits: list[dict[str, Any]] = []
        val_clean = (value or "").strip()
        for m in candidates:
            if not tlp_allowed(m.tlp, max_tlp):
                continue
            # Microsecond in-RAM Bloom filter negative-reject skips Cold Vault SQLite I/O completely!
            if val_clean and self._hot_pool is not None and not self._hot_pool.bloom_might_contain(m.package_id, val_clean):
                continue
            hits.extend(
                m.lookup_records(
                    value=value,
                    record_type=record_type,
                    tag=tag,
                    min_confidence=min_confidence,
                    max_tlp=max_tlp,
                    limit=limit,
                )
            )
        hits.sort(key=lambda r: (int(r.get("confidence", 0)), str(r.get("last_seen", ""))), reverse=True)
        return hits[:limit]

    def extract_and_lookup_indicators(
        self,
        text: str,
        *,
        max_tlp: str = "TLP:RED",
        allowed_package_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Auto-extract IPv4s, SHA-256/MD5 hashes, CVEs, MITRE TTPs, and domains from text & enrich against mounted .kpkg packs."""
        raw = text or ""
        extracted: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for rtype, rx in (
            ("ip", _IPV4_RE),
            ("sha256", _SHA256_RE),
            ("md5", _MD5_RE),
            ("cve", _CVE_RE),
            ("ttp", _TTP_RE),
            ("domain", _DOMAIN_RE),
        ):
            for m in rx.findall(raw):
                val = str(m).strip()
                key = (rtype, val.lower())
                if key not in seen:
                    seen.add(key)
                    extracted.append((rtype, val))

        matches: list[dict[str, Any]] = []
        for rtype, val in extracted[:60]:
            # Match by exact value regardless of minor type label differences (e.g. 'ip' vs 'ipv4')
            recs = self.lookup_records(value=val, max_tlp=max_tlp, allowed_package_ids=allowed_package_ids, limit=10)
            for r in recs:
                r["extracted_type"] = rtype
                matches.append(r)

        return {
            "extracted_count": len(extracted),
            "extracted": [{"type": t, "value": v} for t, v in extracted[:60]],
            "match_count": len(matches),
            "matches": matches,
        }

    def route_and_retrieve(
        self,
        prompt: str,
        top_k: int = 4,
        allowed_package_ids: list[str] | None = None,
        min_route_score: float = 0.16,
        use_hot_pool: bool = True,
    ) -> dict[str, Any]:
        """Score mounted .kpkg packages, run parallel Hybrid RRF search, and arbitrate LoRAs."""
        cache_key = f"kpkg:route:{(prompt or '').strip().lower()}:{top_k}"
        if use_hot_pool and allowed_package_ids is None and self._hot_pool is not None:
            cached = self._hot_pool.get_slice(cache_key)
            if isinstance(cached, dict):
                return cached
        with self._lock:
            candidates = list(self._mounted.values())
            if allowed_package_ids is not None:
                allow_set = set(allowed_package_ids)
                candidates = [m for m in candidates if m.package_id in allow_set]

        if not candidates:
            return {
                "local_confidence": 0.0,
                "matched_packages": [],
                "hits": [],
                "quarantined_context": "",
                "selected_loras": [],
                "suggest_peer_delegation": True,
            }

        q_vec = local_embed(prompt, dim=EMBED_DIM)
        q_low = prompt.lower()
        explicit_scope = allowed_package_ids is not None

        scored: list[tuple[float, MountedKpkg, list[str]]] = []
        for m in candidates:
            cos_pack = float(np.dot(q_vec, m.centroid))
            cos_chap = cos_pack
            if getattr(m, "chapter_centroids", None) is not None and len(m.chapter_centroids) > 0:
                cos_chap = float(np.max(m.chapter_centroids @ q_vec))
            # True positive cosine (fixes (cos+1)/2 mapping unrelated 0.0 -> 0.50 -> false trigger!)
            cos_best = max(0.0, cos_pack, cos_chap)
            # Word-boundary keyword matching so short keywords ('go', 'api', 'git') never false-match substrings
            kw_hits = [
                kw for kw in m.trigger_keywords
                if kw and re.search(rf"(?<![a-z0-9_]){re.escape(kw)}(?![a-z0-9_])", q_low)
            ]
            kw_boost = min(0.55, 0.28 * len(kw_hits))
            score = round(min(1.0, 0.72 * cos_best + kw_boost), 4)
            if explicit_scope or score >= min_route_score or kw_hits:
                scored.append((score, m, kw_hits))

        scored.sort(key=lambda x: x[0], reverse=True)
        # Bound SQLite FTS5 fan-out cleanly even when 25-50+ .kpkg packs are simultaneously mounted
        max_fanout = 3 if len(candidates) > 6 else 4
        active = scored[:max_fanout]

        # Fast-path direct lookup for 1 active pack (avoids ThreadPoolExecutor dispatch latency); parallel for 2+
        all_hits: list[dict[str, Any]] = []
        rag_active = [(score, m) for score, m, _ in active if m.has_rag]
        if len(rag_active) == 1:
            route_score, m = rag_active[0]
            try:
                for h in m.search_hybrid_rrf(prompt, top_k):
                    h["route_score"] = route_score
                    h["combined_score"] = round(h["rrf_score"] * (0.5 + route_score), 5)
                    all_hits.append(h)
            except Exception:
                pass
        elif len(rag_active) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(rag_active))) as pool:
                futures = [
                    (score, m, pool.submit(m.search_hybrid_rrf, prompt, top_k))
                    for score, m in rag_active
                ]
                for route_score, _m, fut in futures:
                    try:
                        for h in fut.result(timeout=5):
                            h["route_score"] = route_score
                            h["combined_score"] = round(h["rrf_score"] * (0.5 + route_score), 5)
                            all_hits.append(h)
                    except Exception:
                        continue

        # Fast-path O(1) structured kpkg/2.0 indicator/record enrichment (IPs, hashes, CVEs, MITRE TTPs, domains)
        record_hits: list[dict[str, Any]] = []
        record_pkg_ids: set[str] = set()
        if any(m.has_records for m in candidates):
            try:
                enr = self.extract_and_lookup_indicators(prompt, allowed_package_ids=allowed_package_ids)
                for rec in (enr.get("matches") or [])[: max(4, top_k)]:
                    pid = str(rec.get("package_id") or "")
                    pname = str(rec.get("package_name") or pid)
                    rtype = str(rec.get("record_type") or "record").upper()
                    rval = str(rec.get("value") or "")
                    rtitle = str(rec.get("title") or "")
                    rsev = str(rec.get("severity") or "")
                    rconf = int(rec.get("confidence", 0))
                    rtlp = str(rec.get("tlp") or "TLP:CLEAR")
                    rtags = ", ".join(str(t) for t in (rec.get("tags") or []))
                    lines = [
                        f"Verified {rtype} Intelligence Record: {rval}",
                        f"Summary: {rtitle}" if rtitle else "",
                        f"Severity: {rsev} | Confidence: {rconf}% | Classification: {rtlp}" if rsev else f"Confidence: {rconf}% | Classification: {rtlp}",
                        f"Tags: {rtags}" if rtags else "",
                    ]
                    content_str = "\n".join(ln for ln in lines if ln)
                    rec_title = f"[{rtype}] {rval}" + (f" — {rtitle}" if rtitle else "")
                    record_hits.append(
                        {
                            "package_id": pid,
                            "package_name": pname,
                            "doc_title": rec_title,
                            "title": rec_title,
                            "source": f"kpkg-v2-record/{rtype.lower()}",
                            "content": content_str,
                            "rrf_score": 1.0,
                            "route_score": 1.0,
                            "combined_score": 1.5,
                            "tlp": rtlp,
                            "record_type": rtype.lower(),
                            "record_value": rval,
                        }
                    )
                    if pid:
                        record_pkg_ids.add(pid)
            except Exception:
                pass

        all_hits.extend(record_hits)
        all_hits.sort(key=lambda x: x.get("combined_score", 0.0), reverse=True)
        top_hits = all_hits[:top_k]

        # Arbitrate LoRA composition when 1+ compatible LoRA packages match
        lora_candidates = [(s, m) for s, m, _ in active if m.has_adapter and m.adapter_compatible]
        selected_loras: list[dict[str, Any]] = []
        if lora_candidates:
            total_s = sum(s for s, _ in lora_candidates) or 1.0
            for s, m in lora_candidates:
                base_scale = float(m.manifest.get("components", {}).get("lora", {}).get("default_scale", 1.0))
                comp_scale = round(base_scale * (s / total_s), 3) if len(lora_candidates) > 1 else base_scale
                selected_loras.append(
                    {
                        "package_id": m.package_id,
                        "adapter_path": str(m.adapter_cached_path) if m.adapter_cached_path else "",
                        "scale": comp_scale,
                        "route_score": s,
                    }
                )

        best_score = max((active[0][0] if active else 0.0), (0.95 if record_hits else 0.0))
        # High local confidence if either strong package match or retrieved chunks/records exist
        local_conf = round(min(1.0, best_score + (0.15 if top_hits else 0.0)), 3)

        matched_pkgs = [
            {
                "package_id": m.package_id,
                "name": m.name,
                "score": s,
                "matched_keywords": kws,
                "adapter_compatible": m.adapter_compatible,
            }
            for s, m, kws in active
        ]
        seen_pids = {mp["package_id"] for mp in matched_pkgs}
        for m in candidates:
            if m.package_id in record_pkg_ids and m.package_id not in seen_pids:
                matched_pkgs.insert(
                    0,
                    {
                        "package_id": m.package_id,
                        "name": m.name,
                        "score": 1.0,
                        "matched_keywords": ["exact_ioc_record"],
                        "adapter_compatible": m.adapter_compatible,
                    },
                )

        result = {
            "local_confidence": local_conf,
            "matched_packages": matched_pkgs,
            "hits": top_hits,
            "quarantined_context": format_quarantined_kpkg_context(top_hits),
            "selected_loras": selected_loras,
            "suggest_peer_delegation": local_conf < 0.48,
        }
        if use_hot_pool and allowed_package_ids is None and self._hot_pool is not None and (top_hits or matched_pkgs):
            self._hot_pool.put_slice(cache_key, result, source="demand")
        return result

    def close_all(self) -> None:
        with self._lock:
            for m in self._mounted.values():
                m.close()
            self._mounted.clear()
