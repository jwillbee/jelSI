"""Portable Knowledge Package (.kpkg) Compiler, Cryptographic Verifier, & Zero-Copy mmap() Mounter.

Implements the .kpkg specification:
- Uncompressed 4KB-aligned ZIP_STORED container for direct mmap() zero-copy vector & tensor access
- Content-addressed SHA-256 URI (`kpkg://sha256:<hash>`)
- Binary SHA-256 Merkle root over all payload files + Ed25519 author signature (`signature.ed25519`)
- Zero arbitrary code execution allowlist (strictly forbids .pkl, .pt, .py, binaries)
- SQLite FTS5 (BM25) + int8-quantized memory-mapped vector table (`knowledge/vectors.usearch`)
- Base-model SHA-256 compatibility check: rejects incompatible LoRA adapters while still mounting RAG
- Optional load-time smoke tests (`eval/sanity_checks.json`)
"""
from __future__ import annotations

import hashlib
import json
import mmap
import re
import sqlite3
import struct
import tempfile
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..cluster.identity import NodeIdentity
from ..ml.grounding import EMBED_DIM, chunk_text, local_embed
from ..paths import KPKG_CACHE_DIR, KPKG_DIR, ensure_directories

PAGE_ALIGN = 4096
VECTOR_MAGIC = b"KPVEC1\x00\x00"  # 8-byte header + uint32 count + uint32 dim + float32[count] scales + int8[count, dim]

TLP_LEVELS = ("TLP:CLEAR", "TLP:GREEN", "TLP:AMBER", "TLP:AMBER+STRICT", "TLP:RED")
TLP_RANK: dict[str, int] = {lvl: idx for idx, lvl in enumerate(TLP_LEVELS)}


def normalize_tlp(raw: str | None) -> str:
    """Normalize Traffic Light Protocol (TLP 2.0) sensitivity labels to canonical form."""
    s = str(raw or "").strip().upper()
    if not s:
        return "TLP:CLEAR"
    if not s.startswith("TLP:"):
        s = f"TLP:{s}"
    if s == "TLP:WHITE":
        return "TLP:CLEAR"
    return s if s in TLP_RANK else "TLP:CLEAR"


def tlp_allowed(item_tlp: str | None, max_tlp: str | None) -> bool:
    return TLP_RANK.get(normalize_tlp(item_tlp), 0) <= TLP_RANK.get(normalize_tlp(max_tlp), 4)

ALLOWED_PATHS = {
    "manifest.json",
    "signature.ed25519",
    "adapter/adapter.gguf",
    "adapter/config.json",
    "knowledge/store.sqlite",
    "knowledge/vectors.usearch",
    "eval/sanity_checks.json",
}

FORBIDDEN_EXTENSIONS = {
    ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".py", ".pyc",
    ".exe", ".dll", ".so", ".dylib", ".sh", ".bat", ".ps1", ".js",
}


class KpkgSecurityError(ValueError):
    """Raised when a .kpkg fails security allowlist, Merkle integrity, or Ed25519 verification."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def compute_merkle_root(file_hashes: dict[str, str]) -> str:
    """Deterministic binary SHA-256 Merkle root over sorted (path:sha256) leaves."""
    if not file_hashes:
        return hashlib.sha256(b"empty-kpkg").hexdigest()
    level = [
        hashlib.sha256(f"{path}:{digest}".encode("utf-8")).digest()
        for path, digest in sorted(file_hashes.items())
    ]
    while len(level) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            nxt.append(hashlib.sha256(left + right).digest())
        level = nxt
    return level[0].hex()


def quantize_vectors_int8(vectors: np.ndarray) -> bytes:
    """Serialize (N, D) float32 vectors into a compact mmap-friendly int8 binary buffer."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n, d = arr.shape
    scales = np.max(np.abs(arr), axis=1).astype(np.float32)
    scales_safe = np.where(scales < 1e-8, 1.0, scales)
    q = np.clip(np.round((arr / scales_safe[:, None]) * 127.0), -127, 127).astype(np.int8)
    header = VECTOR_MAGIC + struct.pack("<II", n, d)
    return header + scales_safe.tobytes() + q.tobytes()


def _write_4kb_aligned_member(zf: zipfile.ZipFile, arcname: str, data: bytes) -> int:
    """Write a ZIP_STORED entry padded with an extra field so raw data starts at a 4KB boundary."""
    cur_pos = zf.fp.tell()
    name_bytes = arcname.encode("utf-8")
    # Local file header = 30 + len(filename) + len(extra)
    base_data_pos = cur_pos + 30 + len(name_bytes)
    rem = base_data_pos % PAGE_ALIGN
    extra = b""
    if rem != 0:
        needed = (PAGE_ALIGN - rem) % PAGE_ALIGN
        # ZIP extra block needs at least 4 bytes (2B header ID + 2B data size)
        if needed < 4:
            needed += PAGE_ALIGN
        pad_payload_len = needed - 4
        extra = struct.pack("<HH", 0xCAFE, pad_payload_len) + (b"\x00" * pad_payload_len)

    zi = zipfile.ZipInfo(arcname)
    zi.compress_type = zipfile.ZIP_STORED
    zi.extra = extra
    zf.writestr(zi, data)
    return cur_pos + 30 + len(name_bytes) + len(extra)


def _locate_member_data_offset(zf: zipfile.ZipFile, arcname: str) -> tuple[int, int]:
    """Return exact (data_byte_offset, data_byte_size) inside an uncompressed ZIP_STORED file."""
    info = zf.getinfo(arcname)
    if info.compress_type != zipfile.ZIP_STORED:
        raise KpkgSecurityError(f"Member '{arcname}' must be uncompressed (ZIP_STORED) for zero-copy mmap.")
    fp = zf.fp
    fp.seek(info.header_offset)
    hdr = fp.read(30)
    sig, _, _, _, _, _, _, _, _, fname_len, extra_len = struct.unpack("<IHHHHHIIIHH", hdr)
    if sig != 0x04034B50:
        raise KpkgSecurityError(f"Corrupt ZIP local header for '{arcname}'.")
    data_offset = info.header_offset + 30 + fname_len + extra_len
    return data_offset, info.file_size


_FTS_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "into", "about",
    "what", "when", "where", "which", "how", "why", "are", "was", "were", "have",
    "has", "been", "will", "can", "could", "would", "should", "not", "but", "use",
    "using", "used", "make", "give", "show", "tell", "explain", "please", "help",
    "need", "want", "does", "did", "can", "you", "they", "them", "their", "there",
    "these", "those", "some", "more", "most", "very", "just", "only", "also",
}

_SYMBOL_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{1,48}|--[a-zA-Z0-9-]+")


def _extract_symbol_tokens(text: str, limit: int = 80) -> str:
    """Extract technical identifiers, operators, flags, and hyphenated/dotted tokens for exact FTS5 matching."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in _SYMBOL_TOKEN_RE.findall(text or ""):
        clean = tok.strip(".-")
        low = clean.lower()
        if len(low) < 2 or low in _FTS_STOPWORDS:
            continue
        # Prioritize code/syntax tokens (hyphenated, underscored, camelCase, dotted, flags, or short technical acronyms)
        is_tech = (
            "_" in clean
            or "-" in clean
            or "." in clean
            or any(c.isupper() for c in clean[1:])
            or clean.startswith("--")
        )
        if is_tech or len(out) < 25:
            if low not in seen:
                seen.add(low)
                # Normalize hyphens/dots to underscore aliases too so FTS5 matches either form
                out.append(low)
                if "-" in low or "." in low:
                    out.append(re.sub(r"[-.]+", "_", low))
        if len(out) >= limit:
            break
    return " ".join(out)


def _classify_chunk_type(section: str, body: str, source: str = "") -> str:
    sec_l = (section or "").lower()
    src_l = (source or "").lower()
    if src_l.startswith("official-doc:") or src_l.startswith("seed-url:") or src_l.startswith("github:"):
        return "primary_doc"
    if "**q:**" in body.lower() or "### q" in body.lower() or "worked" in sec_l or "q&a" in sec_l:
        return "qa"
    if any(k in sec_l for k in ("pitfall", "anti-pattern", "failure", "debug", "wrong vs", "edge case", "trap")):
        return "pitfall"
    if any(k in sec_l for k in ("syntax", "operator", "reference", "grammar", "signature", "api", "flag", "schema")):
        return "syntax_ref"
    if "```" in body or any(k in sec_l for k in ("example", "pattern", "recipe", "playbook", "implementation", "code")):
        return "worked_example"
    return "reference"


def chunk_document_structured(
    text: str,
    *,
    title: str = "Untitled",
    pack_name: str = "",
    source: str = "kpkg",
    max_chunk_chars: int = 1150,
) -> list[dict[str, str]]:
    """Structure-aware atomic chunker that NEVER splits fenced code blocks, Markdown tables, or Q&A pairs.

    Splits on Markdown headings (## / ###), preserves table headers on continuation chunks,
    and prepends a Contextual Retrieval breadcrumb for high-precision FTS5 + vector recall.
    """
    raw = (text or "").replace("\r\n", "\n").strip()
    if not raw:
        return []

    lines = raw.split("\n")
    # 1. Group lines into atomic structural units: (section_heading, unit_kind, unit_text)
    units: list[tuple[str, str, str]] = []
    cur_section = title
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        # Heading line
        if re.match(r"^#{1,4}\s+\S", stripped):
            cur_section = re.sub(r"^#{1,4}\s+", "", stripped).strip()[:100]
            i += 1
            continue

        # Fenced code block (atomic — never split mid-code)
        if stripped.startswith("```"):
            buf = [ln]
            i += 1
            while i < n:
                buf.append(lines[i])
                if lines[i].strip().startswith("```") and len(buf) > 1:
                    i += 1
                    break
                i += 1
            units.append((cur_section, "code", "\n".join(buf)))
            continue

        # Markdown table (atomic — if huge, split on row boundaries repeating header)
        if "|" in stripped and stripped.startswith("|") and i + 1 < n and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            tbuf = [ln, lines[i + 1]]
            i += 2
            while i < n and lines[i].strip().startswith("|") and "|" in lines[i]:
                tbuf.append(lines[i])
                i += 1
            header = "\n".join(tbuf[:2])
            body_rows = tbuf[2:]
            cur_tbl = header
            for row_ln in body_rows:
                if len(cur_tbl) + len(row_ln) + 1 > max_chunk_chars and cur_tbl != header:
                    units.append((cur_section, "table", cur_tbl))
                    cur_tbl = header + "\n" + row_ln
                else:
                    cur_tbl += "\n" + row_ln
            if cur_tbl.strip():
                units.append((cur_section, "table", cur_tbl))
            continue

        # Worked Q&A block (**Q:** ... **A:** ... kept intact)
        if re.match(r"^(?:\*\*Q(?:uestion)?\s*\d*:\*\*|Q\d*:)\s*", stripped, re.IGNORECASE):
            qbuf = [ln]
            i += 1
            while i < n:
                nxt = lines[i].strip()
                if re.match(r"^#{1,4}\s+\S", nxt) or re.match(r"^(?:\*\*Q(?:uestion)?\s*\d*:\*\*|Q\d*:)\s*", nxt, re.IGNORECASE):
                    break
                qbuf.append(lines[i])
                i += 1
            units.append((cur_section, "qa", "\n".join(qbuf).strip()))
            continue

        # Blank line
        if not stripped:
            i += 1
            continue

        # Normal paragraph / bullet list block
        pbuf = [ln]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or re.match(r"^#{1,4}\s+\S", nxt)
                or nxt.startswith("```")
                or (nxt.startswith("|") and i + 1 < n and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]))
                or re.match(r"^(?:\*\*Q(?:uestion)?\s*\d*:\*\*|Q\d*:)\s*", nxt, re.IGNORECASE)
            ):
                break
            pbuf.append(lines[i])
            i += 1
        units.append((cur_section, "prose", "\n".join(pbuf).strip()))

    if not units:
        # Fallback to legacy chunker if text had no clear structure
        return [
            {
                "section": title,
                "chunk_type": _classify_chunk_type(title, ch, source),
                "content": ch,
            }
            for ch in chunk_text(raw, chunk_size=max_chunk_chars, doc_title=title)
        ]

    # 2. Pack adjacent units within the same section up to max_chunk_chars without breaking atomic units
    packed: list[tuple[str, str]] = []
    cur_sec = units[0][0]
    cur_parts: list[str] = []
    cur_len = 0

    def _flush() -> None:
        nonlocal cur_parts, cur_len
        if cur_parts:
            packed.append((cur_sec, "\n\n".join(cur_parts).strip()))
            cur_parts = []
            cur_len = 0

    for sec, kind, utxt in units:
        if not utxt:
            continue
        if sec != cur_sec:
            _flush()
            cur_sec = sec
        # If a single prose unit is huge, sub-split cleanly on sentence boundaries
        if kind == "prose" and len(utxt) > max_chunk_chars:
            _flush()
            for sub in chunk_text(utxt, chunk_size=max_chunk_chars, overlap=80, doc_title=""):
                packed.append((sec, sub.strip()))
            continue
        # Keep Q&A blocks standalone when large so each Q&A is a crisp retrieval target
        if kind == "qa" and cur_len > 0 and (cur_len + len(utxt) > max_chunk_chars):
            _flush()
        elif cur_len > 0 and (cur_len + len(utxt) + 2 > max_chunk_chars):
            _flush()
        cur_parts.append(utxt)
        cur_len += len(utxt) + 2
    _flush()

    # 3. Decorate with Contextual Retrieval breadcrumbs
    out: list[dict[str, str]] = []
    for sec, body in packed:
        if len(body) < 15:
            continue
        ctype = _classify_chunk_type(sec, body, source)
        ctx_parts = []
        if pack_name:
            ctx_parts.append(f"Pack: {pack_name}")
        ctx_parts.append(f"Module: {title}")
        if sec and sec != title:
            ctx_parts.append(f"Section: {sec}")
        ctx_parts.append(f"Type: {ctype}")
        breadcrumb = f"[Context: {' | '.join(ctx_parts)}]\n"
        # Avoid double breadcrumb if body already carries one
        clean_body = re.sub(r"^\[Context:[^\]]+\]\s*", "", body).strip()
        out.append({
            "section": sec or title,
            "chunk_type": ctype,
            "content": breadcrumb + clean_body,
        })
    return out


def _build_knowledge_sqlite_and_vectors(
    documents: list[dict[str, Any]] | None = None,
    chunk_size: int = 1150,
    pack_name: str = "",
    records: list[dict[str, Any]] | None = None,
) -> tuple[bytes, bytes | None, np.ndarray, list[list[float]], int, int]:
    """Create read-only SQLite DB with symbol-aware FTS5 (BM25) + int8 vectors + optional O(1) typed records table."""
    chunks_rows: list[tuple[int, str, str, str, str, str, str, str]] = []
    vecs: list[np.ndarray] = []
    chapter_centroids: list[list[float]] = []
    seen_hashes: set[str] = set()
    now_iso = datetime.now(timezone.utc).isoformat()

    cid = 0
    for doc in (documents or []):
        title = str(doc.get("title", "Untitled")).strip() or "Untitled"
        source = str(doc.get("source", "kpkg")).strip() or "kpkg"
        text = str(doc.get("text", "")).strip()
        if not text:
            continue
        doc_vecs: list[np.ndarray] = []
        structured_chunks = chunk_document_structured(
            text,
            title=title,
            pack_name=pack_name,
            source=source,
            max_chunk_chars=chunk_size,
        )
        for ch_obj in structured_chunks:
            ch = ch_obj["content"]
            norm_key = hashlib.sha1(re.sub(r"\s+", " ", ch.lower()).encode("utf-8")).hexdigest()
            if norm_key in seen_hashes:
                continue
            seen_hashes.add(norm_key)
            sec = ch_obj["section"]
            ctype = ch_obj["chunk_type"]
            syms = _extract_symbol_tokens(f"{title} {sec} {ch}")
            chunks_rows.append((cid, title, source, ch, sec, ctype, syms, now_iso))
            v = local_embed(ch, dim=EMBED_DIM)
            vecs.append(v)
            doc_vecs.append(v)
            cid += 1
        if doc_vecs and len(chapter_centroids) < 16:
            c_mat = np.stack(doc_vecs).astype(np.float32)
            c_vec = np.mean(c_mat, axis=0)
            cn = float(np.linalg.norm(c_vec))
            if cn > 1e-8:
                c_vec /= cn
                chapter_centroids.append([round(float(x), 4) for x in c_vec.tolist()])

    record_rows: list[tuple[str, str, str, str, str, str, int, str, str, str, str, str, str]] = []
    for rec in (records or []):
        if not isinstance(rec, dict):
            continue
        rtype = str(rec.get("record_type") or rec.get("type") or "entity").strip().lower()[:48]
        val = str(rec.get("value") or "").strip()
        if not val:
            continue
        title = str(rec.get("title") or "").strip()[:180]
        desc = str(rec.get("description") or "").strip()[:2000]
        rec_tlp = normalize_tlp(rec.get("tlp"))
        conf = max(0, min(100, int(rec.get("confidence", 80))))
        sev = str(rec.get("severity") or "medium").strip().lower()[:24]
        raw_tags = rec.get("tags") or []
        tags = [str(t).strip().lower() for t in raw_tags if str(t).strip()][:24] if isinstance(raw_tags, list) else []
        attrs = rec.get("attrs") if isinstance(rec.get("attrs"), dict) else {}
        first_seen = str(rec.get("first_seen") or now_iso).strip()[:40]
        last_seen = str(rec.get("last_seen") or now_iso).strip()[:40]
        src = str(rec.get("source") or "kpkg").strip()[:160]
        record_rows.append((
            rtype,
            val,
            val.lower(),
            title,
            desc,
            rec_tlp,
            conf,
            sev,
            json.dumps(tags, ensure_ascii=False),
            json.dumps(attrs, ensure_ascii=False),
            first_seen,
            last_seen,
            src,
        ))

    if not chunks_rows and not record_rows:
        raise ValueError("Cannot compile knowledge component with zero text chunks and zero structured records.")

    vec_bytes: bytes | None = None
    centroid = np.zeros(EMBED_DIM, dtype=np.float32)
    if vecs:
        mat = np.stack(vecs).astype(np.float32)
        centroid = np.mean(mat, axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-8:
            centroid /= c_norm
        vec_bytes = quantize_vectors_int8(mat)

    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "store.sqlite"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                content_z BLOB,
                section TEXT NOT NULL DEFAULT '',
                chunk_type TEXT NOT NULL DEFAULT 'reference',
                symbols TEXT NOT NULL DEFAULT '',
                verified_at TEXT NOT NULL DEFAULT ''
            );
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                title,
                section,
                content,
                symbols,
                content='',
                tokenize='porter unicode61'
            );
            CREATE TABLE records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_type TEXT NOT NULL,
                value TEXT NOT NULL,
                value_norm TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                tlp TEXT NOT NULL DEFAULT 'TLP:CLEAR',
                confidence INTEGER NOT NULL DEFAULT 80,
                severity TEXT NOT NULL DEFAULT 'medium',
                tags_json TEXT NOT NULL DEFAULT '[]',
                attrs_json TEXT NOT NULL DEFAULT '{}',
                first_seen TEXT NOT NULL DEFAULT '',
                last_seen TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX idx_records_type_val ON records(record_type, value_norm);
            CREATE INDEX idx_records_val ON records(value_norm);
            CREATE INDEX idx_records_type ON records(record_type);
            """
        )
        if chunks_rows:
            from ..core.memory_tier import compress_chunk_text

            compressed_rows = [
                (cid, title, src, "", compress_chunk_text(content), sec, ctype, syms, ver_at)
                for (cid, title, src, content, sec, ctype, syms, ver_at) in chunks_rows
            ]
            conn.executemany(
                "INSERT INTO chunks (id, title, source, content, content_z, section, chunk_type, symbols, verified_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                compressed_rows,
            )
            conn.executemany(
                "INSERT INTO chunks_fts (rowid, title, section, content, symbols) VALUES (?, ?, ?, ?, ?)",
                [(cid, title, sec, content, syms) for (cid, title, _src, content, sec, _ct, syms, _va) in chunks_rows],
            )
        if record_rows:
            conn.executemany(
                "INSERT INTO records (record_type, value, value_norm, title, description, tlp, confidence, severity, tags_json, attrs_json, first_seen, last_seen, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                record_rows,
            )
        conn.commit()
        conn.close()
        sqlite_bytes = db_path.read_bytes()

    return sqlite_bytes, vec_bytes, centroid.astype(np.float32), chapter_centroids, len(chunks_rows), len(record_rows)


def compile_kpkg(
    output_path: Path,
    package_id: str,
    name: str,
    description: str,
    identity: NodeIdentity,
    documents: list[dict[str, Any]] | None = None,
    lora_gguf_path: Path | None = None,
    lora_config: dict[str, Any] | None = None,
    trigger_keywords: list[str] | None = None,
    base_model_family: str = "qwen2.5-3b",
    base_model_sha256: str = "",
    sanity_checks: list[dict[str, Any]] | None = None,
    domain: str = "general",
    privacy: str = "shareable",
    *,
    records: list[dict[str, Any]] | None = None,
    version: str = "1.0.0",
    tlp: str = "TLP:CLEAR",
    feed_url: str = "",
) -> dict[str, Any]:
    """Compile a signed, 4KB-aligned .kpkg portable knowledge package (RAG + optional O(1) typed records + LoRA)."""
    ensure_directories()
    clean_id = re.sub(r"[^a-zA-Z0-9._-]", "-", package_id.strip() or name.strip().lower().replace(" ", "-"))
    if not clean_id:
        raise ValueError("package_id or name is required.")

    payload_files: dict[str, bytes] = {}
    components: dict[str, Any] = {}
    centroid_vec = np.zeros(EMBED_DIM, dtype=np.float32)
    chapter_centroids: list[list[float]] = []

    # Optional RAG knowledge + structured typed records component
    if documents or records:
        sqlite_bytes, vec_bytes, centroid_vec, chapter_centroids, chunk_count, record_count = _build_knowledge_sqlite_and_vectors(
            documents=documents,
            pack_name=name.strip() or clean_id,
            records=records,
        )
        payload_files["knowledge/store.sqlite"] = sqlite_bytes
        if vec_bytes is not None and chunk_count > 0:
            payload_files["knowledge/vectors.usearch"] = vec_bytes
            components["rag"] = {
                "chunk_count": chunk_count,
                "document_count": len(documents or []),
                "retrieval_strategy": "hybrid_rrf",
                "chunker": "structured_atomic_v2",
                "top_k": 4,
                "store_path": "knowledge/store.sqlite",
                "vectors_path": "knowledge/vectors.usearch",
            }
        if record_count > 0:
            rec_types = sorted({str(r.get("record_type") or r.get("type") or "entity").strip().lower() for r in (records or []) if isinstance(r, dict) and r.get("value")})
            components["records"] = {
                "record_count": record_count,
                "record_types": rec_types,
                "store_path": "knowledge/store.sqlite",
            }

    # Optional LoRA adapter component
    if lora_gguf_path is not None:
        if not lora_gguf_path.exists():
            raise ValueError(f"LoRA GGUF file not found: {lora_gguf_path}")
        if lora_gguf_path.suffix.lower() != ".gguf":
            raise KpkgSecurityError("Only .gguf LoRA adapters are permitted inside .kpkg packages.")
        lora_bytes = lora_gguf_path.read_bytes()
        lcfg = {
            "rank": int((lora_config or {}).get("rank", 16)),
            "alpha": int((lora_config or {}).get("alpha", 32)),
            "default_scale": float((lora_config or {}).get("default_scale", 1.0)),
            "target_modules": (lora_config or {}).get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        }
        payload_files["adapter/adapter.gguf"] = lora_bytes
        payload_files["adapter/config.json"] = json.dumps(lcfg, indent=2).encode("utf-8")
        components["lora"] = {
            "adapter_path": "adapter/adapter.gguf",
            "config_path": "adapter/config.json",
            "default_scale": lcfg["default_scale"],
            "rank": lcfg["rank"],
            "size_mb": round(len(lora_bytes) / 1024**2, 2),
        }

    if not components:
        raise ValueError("A .kpkg must include at least one component (knowledge documents and/or a .gguf LoRA adapter).")

    # Optional load-time sanity checks
    if sanity_checks:
        payload_files["eval/sanity_checks.json"] = json.dumps({"checks": sanity_checks}, indent=2).encode("utf-8")
        components["eval"] = {"sanity_checks_path": "eval/sanity_checks.json", "check_count": len(sanity_checks)}

    # Also embed name/description/keywords into centroid if no RAG docs exist
    kw_list = [k.strip().lower() for k in (trigger_keywords or []) if k.strip()]
    if float(np.linalg.norm(centroid_vec)) < 1e-8:
        centroid_vec = local_embed(f"{name} {description} {' '.join(kw_list)}", dim=EMBED_DIM)

    file_hashes = {path: sha256_bytes(raw) for path, raw in payload_files.items()}
    merkle_root = compute_merkle_root(file_hashes)

    norm_tlp = normalize_tlp(tlp)
    manifest = {
        "schema_version": "kpkg/2.0" if records else "kpkg/1.0",
        "package_id": clean_id,
        "version": str(version or "1.0.0").strip()[:48],
        "name": name.strip() or clean_id,
        "description": description.strip(),
        "domain": domain.strip() or "general",
        "privacy": privacy if privacy in ("private", "shareable") else "shareable",
        "tlp": norm_tlp,
        "feed_url": str(feed_url or "").strip()[:300],
        "author": {
            "node_id": identity.node_id,
            "public_key_b64": identity.public_key_b64,
            "algorithm": "Ed25519",
        },
        "compatibility": {
            "base_model_family": base_model_family,
            "base_model_sha256": base_model_sha256,
            "embedding_model": "jellm-local-256d / nomic-embed-text-v1.5",
            "embedding_dimensions": EMBED_DIM,
            "embedding_quantization": "int8",
        },
        "routing": {
            "trigger_keywords": kw_list,
            "summary_centroid": [round(float(x), 5) for x in centroid_vec.tolist()],
            "chapter_centroids": chapter_centroids,
        },
        "components": components,
        "integrity": {
            "merkle_root": merkle_root,
            "files": file_hashes,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    sig_b64 = identity.sign(manifest_bytes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.name.endswith(".kpkg"):
        output_path = output_path.with_suffix(".kpkg")

    offsets: dict[str, int] = {}
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as zf:
        offsets["manifest.json"] = _write_4kb_aligned_member(zf, "manifest.json", manifest_bytes)
        offsets["signature.ed25519"] = _write_4kb_aligned_member(zf, "signature.ed25519", sig_b64.encode("ascii"))
        for arcname, raw in sorted(payload_files.items()):
            offsets[arcname] = _write_4kb_aligned_member(zf, arcname, raw)

    pkg_sha = sha256_file(output_path)
    return {
        "package_id": clean_id,
        "name": manifest["name"],
        "path": str(output_path),
        "filename": output_path.name,
        "content_uri": f"kpkg://sha256:{pkg_sha}",
        "sha256": pkg_sha,
        "merkle_root": merkle_root,
        "size_kb": round(output_path.stat().st_size / 1024, 1),
        "page_aligned": all((off % PAGE_ALIGN) == 0 for off in offsets.values()),
        "manifest": manifest,
    }


def verify_kpkg(kpkg_path: Path) -> dict[str, Any]:
    """Strictly verify .kpkg allowlist, zero arbitrary code, 4KB alignment, Merkle root, and Ed25519 signature."""
    if not kpkg_path.exists():
        raise FileNotFoundError(f".kpkg not found: {kpkg_path}")

    with zipfile.ZipFile(kpkg_path, "r") as zf:
        names = zf.namelist()
        # 1. Zero Arbitrary Code Execution Allowlist Check
        for name in names:
            norm = name.replace("\\", "/")
            if norm.startswith("/") or ".." in norm.split("/"):
                raise KpkgSecurityError(f"Path traversal forbidden in .kpkg: '{name}'")
            ext = Path(norm).suffix.lower()
            if ext in FORBIDDEN_EXTENSIONS:
                raise KpkgSecurityError(f"Forbidden executable/pickle file in .kpkg: '{name}'")
            if norm not in ALLOWED_PATHS:
                raise KpkgSecurityError(f"Disallowed file in .kpkg archive: '{name}'")

        if "manifest.json" not in names or "signature.ed25519" not in names:
            raise KpkgSecurityError(".kpkg missing required manifest.json or signature.ed25519")

        # 2. Verify Ed25519 Signature over manifest.json
        manifest_bytes = zf.read("manifest.json")
        sig_b64 = zf.read("signature.ed25519").decode("ascii").strip()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        pub_b64 = manifest.get("author", {}).get("public_key_b64", "")
        if not pub_b64 or not NodeIdentity.verify(pub_b64, manifest_bytes, sig_b64):
            raise KpkgSecurityError("Ed25519 cryptographic signature verification FAILED for manifest.json.")

        # 3. Verify SHA-256 of every payload file & Merkle root
        actual_hashes: dict[str, str] = {}
        aligned = True
        for name in names:
            off, _ = _locate_member_data_offset(zf, name)
            if off % PAGE_ALIGN != 0:
                aligned = False
            if name in ("manifest.json", "signature.ed25519"):
                continue
            actual_hashes[name] = sha256_bytes(zf.read(name))

        expected_merkle = manifest.get("integrity", {}).get("merkle_root", "")
        actual_merkle = compute_merkle_root(actual_hashes)
        if not expected_merkle or actual_merkle != expected_merkle:
            raise KpkgSecurityError(
                f"Merkle root mismatch! Expected {expected_merkle[:16]}..., got {actual_merkle[:16]}..."
            )

    pkg_sha = sha256_file(kpkg_path)
    return {
        "valid": True,
        "content_uri": f"kpkg://sha256:{pkg_sha}",
        "sha256": pkg_sha,
        "merkle_root": actual_merkle,
        "signature_verified": True,
        "page_aligned_4kb": aligned,
        "manifest": manifest,
    }


class MountedKpkg:
    """Zero-copy mmap()-backed mounted .kpkg cartridge."""

    def __init__(self, kpkg_path: Path, host_base_model_sha256: str = "") -> None:
        self.path = kpkg_path
        verification = verify_kpkg(kpkg_path)
        self.manifest: dict[str, Any] = verification["manifest"]
        self.package_id: str = self.manifest["package_id"]
        self.name: str = self.manifest.get("name", self.package_id)
        self.content_uri: str = verification["content_uri"]
        self.sha256: str = verification["sha256"]
        self.merkle_root: str = verification["merkle_root"]
        self.page_aligned_4kb: bool = verification["page_aligned_4kb"]

        self._fp = open(kpkg_path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)

        self.has_rag = False
        self.has_records = False
        self.record_count = 0
        self.version: str = str(self.manifest.get("version") or "1.0.0")
        self.tlp: str = normalize_tlp(self.manifest.get("tlp"))
        self.feed_url: str = str(self.manifest.get("feed_url") or "")
        self.has_adapter = False
        self.adapter_compatible = False
        self.adapter_rejection_reason = ""
        self.adapter_cached_path: Path | None = None

        self._vec_count = 0
        self._vec_dim = EMBED_DIM
        self._vec_scales: np.ndarray | None = None
        self._vec_q: np.ndarray | None = None
        self._vec_f32: np.ndarray | None = None
        self._sqlite_path: Path | None = None
        self._sqlite_local = threading.local()
        self._sqlite_conns: list[sqlite3.Connection] = []
        self._sqlite_lock = threading.Lock()

        centroid_list = self.manifest.get("routing", {}).get("summary_centroid") or []
        if len(centroid_list) == EMBED_DIM:
            self.centroid = np.array(centroid_list, dtype=np.float32)
        else:
            self.centroid = local_embed(self.name + " " + self.manifest.get("description", ""), dim=EMBED_DIM)
        raw_ch_centroids = self.manifest.get("routing", {}).get("chapter_centroids") or []
        valid_ch = [c for c in raw_ch_centroids if isinstance(c, list) and len(c) == EMBED_DIM]
        self.chapter_centroids: np.ndarray | None = (
            np.array(valid_ch, dtype=np.float32) if valid_ch else None
        )
        self.trigger_keywords: list[str] = [
            k.lower() for k in self.manifest.get("routing", {}).get("trigger_keywords", []) if k.strip()
        ]

        self._mount_components(host_base_model_sha256)
        self.sanity_results = self._run_sanity_checks()

    def _mount_components(self, host_base_model_sha256: str) -> None:
        KPKG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.path, "r") as zf:
            names = set(zf.namelist())

            # 1. Zero-copy mmap() over int8 vectors + read-only SQLite FTS5 / O(1) structured records
            if "knowledge/store.sqlite" in names:
                cached_db = KPKG_CACHE_DIR / f"{self.sha256[:16]}.sqlite"
                if not cached_db.exists():
                    cached_db.write_bytes(zf.read("knowledge/store.sqlite"))
                self._sqlite_path = cached_db

                if "knowledge/vectors.usearch" in names:
                    v_off, v_size = _locate_member_data_offset(zf, "knowledge/vectors.usearch")
                    if v_size >= 16 and self._mm[v_off : v_off + 8] == VECTOR_MAGIC:
                        n, d = struct.unpack("<II", self._mm[v_off + 8 : v_off + 16])
                        scales_off = v_off + 16
                        q_off = scales_off + n * 4
                        self._vec_scales = np.frombuffer(self._mm, dtype=np.float32, count=n, offset=scales_off)
                        self._vec_q = np.frombuffer(self._mm, dtype=np.int8, count=n * d, offset=q_off).reshape(n, d)
                        self._vec_count = n
                        self._vec_dim = d
                        if 0 < n <= 25000:
                            self._vec_f32 = (self._vec_q.astype(np.float32) * (self._vec_scales[:, None] / 127.0))
                    self.has_rag = True

                rec_meta = self.manifest.get("components", {}).get("records")
                if isinstance(rec_meta, dict) and int(rec_meta.get("record_count", 0)) > 0:
                    self.has_records = True
                    self.record_count = int(rec_meta.get("record_count", 0))

            # 2. Compatibility Rule for LoRA Adapter
            if "adapter/adapter.gguf" in names:
                self.has_adapter = True
                req_sha = str(self.manifest.get("compatibility", {}).get("base_model_sha256", "")).strip()
                if req_sha and host_base_model_sha256 and req_sha.lower() != host_base_model_sha256.lower():
                    self.adapter_compatible = False
                    self.adapter_rejection_reason = (
                        f"Base model SHA-256 mismatch (package expects {req_sha[:12]}..., "
                        f"host is {host_base_model_sha256[:12]}...). LoRA rejected; RAG mounted safely."
                    )
                else:
                    self.adapter_compatible = True
                    cached_lora = KPKG_CACHE_DIR / f"{self.sha256[:16]}_adapter.gguf"
                    if not cached_lora.exists():
                        cached_lora.write_bytes(zf.read("adapter/adapter.gguf"))
                    self.adapter_cached_path = cached_lora

    def _run_sanity_checks(self) -> dict[str, Any]:
        with zipfile.ZipFile(self.path, "r") as zf:
            if "eval/sanity_checks.json" not in zf.namelist():
                return {"ran": 0, "passed": 0, "ok": True}
            checks = json.loads(zf.read("eval/sanity_checks.json").decode("utf-8")).get("checks", [])

        passed = 0
        for chk in checks:
            q = str(chk.get("query", ""))
            expect = str(chk.get("expect_substring", "")).lower()
            if not q or not self.has_rag:
                passed += 1
                continue
            hits = self.search_hybrid_rrf(q, top_k=3)
            if any(expect in h["content"].lower() for h in hits):
                passed += 1
        return {"ran": len(checks), "passed": passed, "ok": passed == len(checks)}

    def _get_ro_conn(self) -> sqlite3.Connection:
        """Return a thread-local persistent read-only SQLite connection for sub-millisecond FTS5 lookups."""
        conn = getattr(self._sqlite_local, "conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(f"file:{self._sqlite_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA mmap_size = 67108864")
            conn.execute("PRAGMA cache_size = -8000")
            conn.execute("PRAGMA temp_store = MEMORY")
        except Exception:
            pass
        self._sqlite_local.conn = conn
        with self._sqlite_lock:
            self._sqlite_conns.append(conn)
        return conn

    def search_hybrid_rrf(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict[str, Any]]:
        """Sub-millisecond Hybrid Reciprocal Rank Fusion over mmap vectors + symbol-aware SQLite FTS5 BM25."""
        if not self.has_rag or self._sqlite_path is None:
            return []

        vec_ranks: dict[int, int] = {}
        vec_sims: dict[int, float] = {}
        if self._vec_count > 0 and (self._vec_f32 is not None or (self._vec_q is not None and self._vec_scales is not None)):
            q_vec = local_embed(query, dim=self._vec_dim)
            if self._vec_f32 is not None:
                sims = self._vec_f32 @ q_vec
            else:
                raw_dots = self._vec_q.astype(np.float32) @ q_vec
                sims = raw_dots * (self._vec_scales / 127.0)
            order = np.argsort(-sims)[: max(top_k * 3, 12)]
            for rank, idx in enumerate(order, 1):
                sv = float(sims[int(idx)])
                if sv > 0.08:
                    vec_ranks[int(idx)] = rank
                    vec_sims[int(idx)] = sv

        bm25_ranks: dict[int, int] = {}
        raw_terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_.-]+", query) if len(t) >= 2]
        fts_terms: list[str] = []
        seen_t: set[str] = set()
        for t in raw_terms:
            clean_t = t.strip(".-")
            if len(clean_t) < 2 or clean_t in _FTS_STOPWORDS:
                continue
            if clean_t not in seen_t:
                seen_t.add(clean_t)
                fts_terms.append(clean_t)
            if "-" in clean_t or "." in clean_t:
                alias = re.sub(r"[-.]+", "_", clean_t)
                if alias not in seen_t:
                    seen_t.add(alias)
                    fts_terms.append(alias)
        if not fts_terms:
            fts_terms = [t for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2]

        conn = self._get_ro_conn()
        if fts_terms:
            fts_q = " OR ".join(f'"{t}"' for t in fts_terms[:12])
            try:
                rows = conn.execute(
                    "SELECT rowid AS id, bm25(chunks_fts) AS score FROM chunks_fts "
                    "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
                    (fts_q, max(top_k * 3, 12)),
                ).fetchall()
                for rank, r in enumerate(rows, 1):
                    bm25_ranks[int(r["id"])] = rank
            except sqlite3.OperationalError:
                pass

        cand_ids = set(vec_ranks.keys()) | set(bm25_ranks.keys())
        if not cand_ids:
            return []

        rrf_scores: list[tuple[float, int]] = []
        for cid in cand_ids:
            s = 0.0
            if cid in vec_ranks:
                s += 1.0 / (rrf_k + vec_ranks[cid])
            if cid in bm25_ranks:
                # Slight BM25 priority for exact technical syntax/operator matches
                s += 1.15 / (rrf_k + bm25_ranks[cid])
            # Dual-hit bonus when BOTH vector and BM25 agree
            if cid in vec_ranks and cid in bm25_ranks:
                s += 0.004
            rrf_scores.append((s, cid))
        rrf_scores.sort(reverse=True)
        picked = rrf_scores[:top_k]

        from ..core.memory_tier import decompress_chunk_text

        out: list[dict[str, Any]] = []
        for score, cid in picked:
            try:
                row = conn.execute("SELECT id, title, source, content, content_z FROM chunks WHERE id = ?", (cid,)).fetchone()
                has_z = True
            except sqlite3.OperationalError:
                row = conn.execute("SELECT id, title, source, content FROM chunks WHERE id = ?", (cid,)).fetchone()
                has_z = False
            if row:
                txt_val = decompress_chunk_text(row["content_z"]) if (has_z and row["content_z"]) else row["content"]
                out.append(
                    {
                        "package_id": self.package_id,
                        "package_name": self.name,
                        "chunk_id": row["id"],
                        "doc_title": f"[{self.name}] {row['title']}",
                        "source": f"{self.content_uri}#{row['id']}",
                        "content": txt_val,
                        "rrf_score": round(score, 5),
                        "vec_sim": round(vec_sims.get(cid, 0.0), 4),
                        "bm25_hit": cid in bm25_ranks,
                    }
                )
        return out

    def lookup_records(
        self,
        *,
        value: str = "",
        record_type: str = "",
        tag: str = "",
        min_confidence: int = 0,
        max_tlp: str = "TLP:RED",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Deterministic O(1) indexed lookup over structured typed records (IOCs, CVEs, TTPs, rules, dataset rows)."""
        if not self.has_records or self._sqlite_path is None:
            return []
        if not tlp_allowed(self.tlp, max_tlp):
            return []

        clauses: list[str] = []
        params: list[Any] = []
        val_clean = (value or "").strip().lower()
        type_clean = (record_type or "").strip().lower()
        tag_clean = (tag or "").strip().lower()
        if val_clean:
            clauses.append("value_norm = ?")
            params.append(val_clean)
        if type_clean:
            clauses.append("record_type = ?")
            params.append(type_clean)
        if min_confidence > 0:
            clauses.append("confidence >= ?")
            params.append(int(min_confidence))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT id, record_type, value, title, description, tlp, confidence, severity, "
            "tags_json, attrs_json, first_seen, last_seen, source "
            f"FROM records {where_sql} ORDER BY confidence DESC, id ASC LIMIT ?"
        )
        params.append(max(1, min(500, int(limit) * (3 if tag_clean else 1))))

        conn = self._get_ro_conn()
        try:
            rows = conn.execute(sql, tuple(params)).fetchall()
        except sqlite3.OperationalError:
            return []

        out: list[dict[str, Any]] = []
        for r in rows:
            rec_tlp = normalize_tlp(r["tlp"])
            if not tlp_allowed(rec_tlp, max_tlp):
                continue
            try:
                tags = json.loads(r["tags_json"] or "[]")
            except Exception:
                tags = []
            if tag_clean and tag_clean not in [str(t).lower() for t in tags]:
                continue
            try:
                attrs = json.loads(r["attrs_json"] or "{}")
            except Exception:
                attrs = {}
            out.append({
                "package_id": self.package_id,
                "package_name": self.name,
                "package_version": self.version,
                "record_id": r["id"],
                "record_type": r["record_type"],
                "value": r["value"],
                "title": r["title"],
                "description": r["description"],
                "tlp": rec_tlp,
                "confidence": int(r["confidence"]),
                "severity": r["severity"],
                "tags": tags,
                "attrs": attrs,
                "first_seen": r["first_seen"],
                "last_seen": r["last_seen"],
                "source": r["source"],
            })
            if len(out) >= limit:
                break
        return out

    def build_record_bloom(self) -> Any | None:
        """Build a compact in-RAM IOCBloomFilter over all structured `records.value` entries."""
        if not self.has_records or self._sqlite_path is None:
            return None
        from ..core.memory_tier import IOCBloomFilter

        conn = self._get_ro_conn()
        try:
            rows = conn.execute("SELECT value FROM records").fetchall()
        except sqlite3.OperationalError:
            return None
        if not rows:
            return None
        bf = IOCBloomFilter(expected_items=max(128, len(rows)), fp_rate=0.01)
        for r in rows:
            bf.add(str(r["value"] or ""))
        return bf

    def close(self) -> None:
        with self._sqlite_lock:
            for c in self._sqlite_conns:
                try:
                    c.close()
                except Exception:
                    pass
            self._sqlite_conns.clear()
        try:
            self._sqlite_local.conn = None
        except Exception:
            pass
        try:
            self._vec_f32 = None
            self._vec_scales = None
            self._vec_q = None
            self._mm.close()
        except Exception:
            pass
        try:
            self._fp.close()
        except Exception:
            pass

    def summary(self) -> dict[str, Any]:
        return {
            "package_id": self.package_id,
            "version": self.version,
            "name": self.name,
            "description": self.manifest.get("description", ""),
            "domain": self.manifest.get("domain", "general"),
            "privacy": self.manifest.get("privacy", "shareable"),
            "tlp": self.tlp,
            "feed_url": self.feed_url,
            "filename": self.path.name,
            "content_uri": self.content_uri,
            "sha256": self.sha256,
            "merkle_root": self.merkle_root,
            "page_aligned_4kb": self.page_aligned_4kb,
            "signature_verified": True,
            "has_rag": self.has_rag,
            "chunk_count": self._vec_count,
            "has_records": self.has_records,
            "record_count": self.record_count,
            "has_adapter": self.has_adapter,
            "adapter_compatible": self.adapter_compatible,
            "adapter_rejection_reason": self.adapter_rejection_reason,
            "trigger_keywords": self.trigger_keywords,
            "sanity_checks": self.sanity_results,
            "compatibility": self.manifest.get("compatibility", {}),
            "size_kb": round(self.path.stat().st_size / 1024, 1),
        }
