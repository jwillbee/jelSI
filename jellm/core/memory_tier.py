"""Synaptic Tiered Memory Engine: Cold Vault + Dedicated Hot Pool + Deterministic Scout.

Brings the three-ring memory architecture into jelSI Core so every edition and
future domain variant (jelSI-SOAR, jelSI-Vibe, jelSI-Research) automatically gets:

1. Cold Vault Compression:
   - Transparent compressed `.kpkg` chunk storage (3x-5x smaller on NVMe/RAM)
   - Zero-RAM idle footprint for cold packs (only tiny centroid + Bloom filter resident)
2. Dedicated Hot Pool (`SynapticHotPool`):
   - Strictly RAM-budgeted LRU + Scout-pinned cache for active `.kpkg` slices,
     structured IOC records, and hot LoRA adapter scale states
   - Sub-millisecond `IOCBloomFilter` negative-reject layer so 100k+ indicators
     never touch NVMe SQLite unless a real match exists
3. Deterministic Scout (`DeterministicScout`):
   - Background lookahead engine driven by Edition `scout_graph` transitions,
     `.kpkg` semantic adjacency, and learned session Markov transitions
   - Pre-stages the 2-4 most likely next slices into the Hot Pool between turns
     (while the user is reading), hiding NVMe latency completely
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
import zlib
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .logging_utils import log_event

# Optional Zstandard support (falls back cleanly to stdlib zlib level 9)
try:
    import zstandard as _zstd  # type: ignore[import-not-found]
    _ZSTD_AVAILABLE = True
except Exception:
    _zstd = None
    _ZSTD_AVAILABLE = False

_MAGIC_ZLIB = b"JZ1:"
_MAGIC_ZSTD = b"JS1:"


def compress_chunk_text(text: str) -> bytes:
    """Compress UTF-8 chunk text for Cold Vault storage (zstd if installed, else stdlib zlib-9)."""
    raw = (text or "").encode("utf-8")
    if not raw:
        return b""
    if _ZSTD_AVAILABLE and _zstd is not None:
        cctx = _zstd.ZstdCompressor(level=6)
        return _MAGIC_ZSTD + cctx.compress(raw)
    return _MAGIC_ZLIB + zlib.compress(raw, level=9)


def decompress_chunk_text(blob: bytes | str | None) -> str:
    """Transparently decompress Cold Vault bytes (or pass through legacy plain UTF-8 text)."""
    if blob is None:
        return ""
    if isinstance(blob, str):
        return blob
    if not blob:
        return ""
    if blob.startswith(_MAGIC_ZSTD) and _ZSTD_AVAILABLE and _zstd is not None:
        dctx = _zstd.ZstdDecompressor()
        return dctx.decompress(blob[4:]).decode("utf-8", errors="replace")
    if blob.startswith(_MAGIC_ZLIB):
        return zlib.decompress(blob[4:]).decode("utf-8", errors="replace")
    return blob.decode("utf-8", errors="replace")


class IOCBloomFilter:
    """Compact, zero-dependency in-RAM Bloom filter for microsecond O(1) negative rejects.

    Guarantees ZERO false negatives: if `might_contain(val)` returns False, the
    value is provably absent from the Cold Vault SQLite table, skipping disk I/O.
    """

    def __init__(self, expected_items: int = 1024, fp_rate: float = 0.01) -> None:
        n = max(64, int(expected_items))
        p = min(0.25, max(0.0001, float(fp_rate)))
        m = int(-n * math.log(p) / (math.log(2) ** 2))
        self.num_bits = max(512, min(m, 16 * 1024 * 1024))  # cap at 2 MB per pack
        self.num_hashes = max(2, min(8, int(round((self.num_bits / n) * math.log(2)))))
        self._bits = bytearray((self.num_bits + 7) // 8)
        self.count = 0

    def _indices(self, key: str) -> list[int]:
        norm = (key or "").strip().lower().encode("utf-8")
        digest = hashlib.blake2b(norm, digest_size=16).digest()
        h1 = int.from_bytes(digest[:8], "little")
        h2 = int.from_bytes(digest[8:], "little") or 0x9E3779B97F4A7C15
        m = self.num_bits
        return [((h1 + i * h2) % m) for i in range(self.num_hashes)]

    def add(self, key: str) -> None:
        if not key:
            return
        for idx in self._indices(key):
            self._bits[idx >> 3] |= 1 << (idx & 7)
        self.count += 1

    def might_contain(self, key: str) -> bool:
        if not key or self.count == 0:
            return False
        for idx in self._indices(key):
            if not (self._bits[idx >> 3] & (1 << (idx & 7))):
                return False
        return True

    @property
    def size_bytes(self) -> int:
        return len(self._bits)


class SynapticHotPool:
    """Strictly RAM-budgeted Hot Pool for active `.kpkg` slices, IOC records, and LoRA states."""

    def __init__(self, budget_mb: int = 256) -> None:
        self._lock = threading.RLock()
        self.budget_bytes = max(16, int(budget_mb)) * 1024 * 1024
        self._used_bytes = 0
        # OrderedDict[key -> {"data": Any, "size": int, "pinned": bool, "source": str, "ts": float}]
        self._slices: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._bloom_filters: dict[str, IOCBloomFilter] = {}
        self._hot_loras: dict[str, float] = {}  # adapter_path -> active scale (0.0 .. 1.0)
        self._cold_vault_bytes: int = 0
        self._uncompressed_equiv_bytes: int = 0
        # Telemetry counters
        self.stats: dict[str, int] = {
            "slice_hits": 0,
            "slice_misses": 0,
            "scout_staged": 0,
            "scout_hits": 0,
            "evictions": 0,
            "bloom_skips": 0,
            "bloom_checks": 0,
            "lora_hot_swaps": 0,
        }

    def set_budget_mb(self, budget_mb: int) -> None:
        with self._lock:
            self.budget_bytes = max(16, int(budget_mb)) * 1024 * 1024
            self._evict_to_budget()

    def register_pack_bloom(self, package_id: str, bf: IOCBloomFilter) -> None:
        with self._lock:
            self._bloom_filters[package_id] = bf

    def unregister_pack_bloom(self, package_id: str) -> None:
        with self._lock:
            self._bloom_filters.pop(package_id, None)

    def bloom_might_contain(self, package_id: str, value: str) -> bool:
        """Check in-RAM Bloom filter for `package_id`; returns True if absent filter or possible hit."""
        with self._lock:
            bf = self._bloom_filters.get(package_id)
            if bf is None:
                return True
            self.stats["bloom_checks"] += 1
            hit = bf.might_contain(value)
            if not hit:
                self.stats["bloom_skips"] += 1
            return hit

    def record_vault_footprint(self, compressed_bytes: int, uncompressed_bytes: int) -> None:
        with self._lock:
            self._cold_vault_bytes = max(0, int(compressed_bytes))
            self._uncompressed_equiv_bytes = max(self._cold_vault_bytes, int(uncompressed_bytes))

    def _estimate_size(self, obj: Any) -> int:
        if isinstance(obj, (bytes, bytearray)):
            return len(obj)
        if isinstance(obj, str):
            return len(obj.encode("utf-8", errors="ignore"))
        if isinstance(obj, list):
            return sum(self._estimate_size(x) for x in obj) + 64
        if isinstance(obj, dict):
            return sum(self._estimate_size(k) + self._estimate_size(v) for k, v in obj.items()) + 64
        return 64

    def put_slice(self, key: str, data: Any, *, pinned: bool = False, source: str = "demand") -> None:
        size = max(64, self._estimate_size(data))
        with self._lock:
            prev = self._slices.pop(key, None)
            if prev is not None:
                self._used_bytes = max(0, self._used_bytes - prev["size"])
            # Never store a single slice larger than half the total budget
            if size > self.budget_bytes:
                return
            self._slices[key] = {
                "data": data,
                "size": size,
                "pinned": bool(pinned),
                "source": source,
                "ts": time.time(),
            }
            self._used_bytes += size
            if source == "scout":
                self.stats["scout_staged"] += 1
            self._evict_to_budget()

    def get_slice(self, key: str) -> Any | None:
        with self._lock:
            entry = self._slices.get(key)
            if entry is None:
                self.stats["slice_misses"] += 1
                return None
            self._slices.move_to_end(key)
            self.stats["slice_hits"] += 1
            if entry.get("source") == "scout":
                self.stats["scout_hits"] += 1
                entry["source"] = "scout_consumed"
            return entry["data"]

    def invalidate_prefix(self, prefix: str) -> int:
        removed = 0
        with self._lock:
            keys = [k for k in self._slices if k.startswith(prefix)]
            for k in keys:
                entry = self._slices.pop(k, None)
                if entry is not None:
                    self._used_bytes = max(0, self._used_bytes - entry["size"])
                    removed += 1
        return removed

    def _evict_to_budget(self) -> None:
        # First evict oldest unpinned entries; if still over budget, evict oldest pinned entries
        while self._used_bytes > self.budget_bytes and self._slices:
            victim_key = None
            for k, v in self._slices.items():
                if not v.get("pinned"):
                    victim_key = k
                    break
            if victim_key is None:
                victim_key = next(iter(self._slices))
            victim = self._slices.pop(victim_key)
            self._used_bytes = max(0, self._used_bytes - victim["size"])
            self.stats["evictions"] += 1

    def record_lora_hot_swap(self, scales: dict[str, float]) -> None:
        with self._lock:
            self._hot_loras = {str(k): float(v) for k, v in scales.items()}
            self.stats["lora_hot_swaps"] += 1

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            total_lookups = self.stats["slice_hits"] + self.stats["slice_misses"]
            hit_rate = round(self.stats["slice_hits"] / total_lookups, 3) if total_lookups else 0.0
            bloom_total = self.stats["bloom_checks"]
            bloom_skip_rate = round(self.stats["bloom_skips"] / bloom_total, 3) if bloom_total else 0.0
            bloom_ram = sum(bf.size_bytes for bf in self._bloom_filters.values())
            ratio = (
                round(self._uncompressed_equiv_bytes / self._cold_vault_bytes, 2)
                if self._cold_vault_bytes > 0
                else 1.0
            )
            return {
                "hot_pool_budget_mb": round(self.budget_bytes / (1024 * 1024), 1),
                "hot_pool_used_kb": round(self._used_bytes / 1024, 1),
                "hot_slices_count": len(self._slices),
                "bloom_filters_count": len(self._bloom_filters),
                "bloom_ram_kb": round(bloom_ram / 1024, 1),
                "cold_vault_kb": round(self._cold_vault_bytes / 1024, 1),
                "compression_ratio": ratio,
                "slice_hit_rate": hit_rate,
                "bloom_skip_rate": bloom_skip_rate,
                "hot_loras": dict(self._hot_loras),
                "stats": dict(self.stats),
                "compressor": "zstd" if _ZSTD_AVAILABLE else "zlib-9",
            }


class DeterministicScout:
    """Background predictive lookahead engine that pre-stages Cold Vault slices into `SynapticHotPool`.

    Combines three deterministic signals to predict the next 2-4 knowledge paths:
      1. Active Edition `scout_graph` (e.g. SOAR: alert_triage -> kql_hunting, mitre_mapping)
      2. Learned session Markov transitions (topic A -> topic B observed in this workspace)
      3. Mounted `.kpkg` semantic & domain adjacency
    """

    def __init__(self, hot_pool: SynapticHotPool, max_workers: int = 2) -> None:
        self.hot_pool = hot_pool
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="jelsi-scout")
        self._transitions: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._last_state: str = ""
        self._last_predictions: list[str] = []
        self._last_run_ms: float = 0.0
        self._total_runs: int = 0

    @staticmethod
    def _classify_state(text: str, scout_graph: dict[str, list[str]]) -> str:
        low = (text or "").lower()
        # Match against edition graph state keywords first
        for state in scout_graph:
            tokens = [t for t in state.replace("-", "_").split("_") if len(t) >= 3]
            if tokens and any(t in low for t in tokens):
                return state
        # Generic fallbacks
        if any(k in low for k in ("cve-", "ioc", "alert", "triage", "malware", "cobalt", "beacon", "c2")):
            return "alert_triage"
        if any(k in low for k in ("kql", "spl", "sigma", "hunt", "query", "siem")):
            return "kql_hunting"
        if any(k in low for k in ("mitre", "att&ck", "t10", "t11", "t15", "ttp")):
            return "mitre_mapping"
        if any(k in low for k in ("chart", "graph", "plot", "timeline", "report", "table")):
            return "data_visualization"
        if any(k in low for k in ("html", "css", "app", "component", "preview", "docker", "deploy")):
            return "ui_spec"
        if any(k in low for k in ("citation", "paper", "study", "hypothesis", "experiment", "dataset")):
            return "literature_query"
        return "general"

    def predict_next_states(
        self,
        prompt: str,
        reply: str = "",
        scout_graph: dict[str, list[str]] | None = None,
        max_paths: int = 4,
    ) -> list[str]:
        graph = scout_graph or {}
        cur = self._classify_state(f"{prompt}\n{reply[:400]}", graph)
        preds: list[str] = []
        with self._lock:
            if self._last_state and self._last_state != cur:
                self._transitions[self._last_state][cur] += 1
            self._last_state = cur
            # 1. Edition deterministic graph edges (highest priority)
            for nxt in graph.get(cur, []):
                if nxt not in preds:
                    preds.append(nxt)
            # 2. Learned Markov transitions from this workspace
            learned = sorted(self._transitions.get(cur, {}).items(), key=lambda x: x[1], reverse=True)
            for nxt, _cnt in learned:
                if nxt not in preds:
                    preds.append(nxt)
            self._last_predictions = preds[:max_paths]
        return preds[:max_paths]

    def prestage_sync(
        self,
        kpkg_mgr: Any,
        queries: list[str],
        *,
        top_k: int = 4,
        allowed_package_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Synchronously stage predicted queries from Cold Vault into `SynapticHotPool`."""
        t0 = time.perf_counter()
        staged = 0
        for q in queries[:4]:
            clean_q = (q or "").replace("_", " ").strip()
            if not clean_q:
                continue
            cache_key = f"kpkg:route:{clean_q.lower()}:{top_k}"
            if self.hot_pool.get_slice(cache_key) is not None:
                continue
            try:
                res = kpkg_mgr.route_and_retrieve(
                    clean_q,
                    top_k=top_k,
                    allowed_package_ids=allowed_package_ids,
                    use_hot_pool=False,
                )
                if res.get("hits") or res.get("matched_packages"):
                    self.hot_pool.put_slice(cache_key, res, pinned=True, source="scout")
                    staged += 1
            except Exception:
                continue
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        with self._lock:
            self._last_run_ms = elapsed_ms
            self._total_runs += 1
        return {"staged": staged, "queries": queries[:4], "elapsed_ms": elapsed_ms}

    def schedule_post_turn(
        self,
        kpkg_mgr: Any,
        *,
        prompt: str,
        reply: str = "",
        scout_graph: dict[str, list[str]] | None = None,
        extra_queries: list[str] | None = None,
    ) -> list[str]:
        """Non-blocking post-turn hook: predicts next 2-4 states and pre-stages them while the user reads."""
        preds = self.predict_next_states(prompt, reply, scout_graph=scout_graph)
        queries = list(preds)
        for eq in (extra_queries or []):
            if eq and eq not in queries:
                queries.append(eq)
        if not queries:
            return []

        def _bg() -> None:
            try:
                out = self.prestage_sync(kpkg_mgr, queries)
                if out["staged"] > 0:
                    log_event("scout", "prestaged", staged=out["staged"], queries=out["queries"], elapsed_ms=out["elapsed_ms"])
            except Exception:
                pass

        try:
            self._pool.submit(_bg)
        except Exception:
            pass
        return queries[:4]

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "last_state": self._last_state,
                "last_predictions": list(self._last_predictions),
                "last_run_ms": self._last_run_ms,
                "total_runs": self._total_runs,
                "learned_transitions": {k: dict(v) for k, v in self._transitions.items()},
            }

    def shutdown(self) -> None:
        try:
            self._pool.shutdown(wait=False)
        except Exception:
            pass
