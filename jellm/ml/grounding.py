"""Local Grounding & Hybrid RAG Engine (BM25 + Local Semantic Vectors + Neural Reranking).

100% offline, SQLite-backed, supports DOCX, PDF, PPTX, XLSX, ODT, RTF, TXT, MD, CSV, JSON, HTML, and source code.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import contextlib
import sqlite3
import threading
import xml.etree.ElementTree as ET
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..paths import GROUNDING_DB, ensure_directories

EMBED_DIM = 256
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def local_embed(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Fast, deterministic, offline 256-dim semantic vector using signed word + char-3gram hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize(text)
    if not tokens:
        return vec

    for tok in tokens:
        # Word feature
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * 1.5

        # Character 3-grams for fuzzy/morphological matching
        padded = f"<{tok}>"
        if len(padded) >= 3:
            for i in range(len(padded) - 2):
                gram = padded[i : i + 3]
                gh = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                gidx = int.from_bytes(gh[:4], "little") % dim
                gsign = 1.0 if (gh[4] & 1) == 0 else -1.0
                vec[gidx] += gsign * 0.45

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")


def sanitize_text(text: str) -> str:
    """Remove NUL bytes, non-printable control characters, and lone surrogates."""
    cleaned = _CTRL_RE.sub("", text or "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _is_likely_binary(raw: bytes) -> bool:
    sample = raw[:4096]
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    non_text = sum(1 for b in sample if b < 9 or (13 < b < 32))
    return (non_text / len(sample)) > 0.12


def _extract_docx_text(raw: bytes) -> str:
    """Extract clean readable text from Word (.docx) OOXML packages using stdlib zipfile + XML."""
    blocks: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = zf.namelist()
        xml_targets = [n for n in names if n == "word/document.xml"]
        xml_targets += sorted(n for n in names if re.match(r"^word/(header|footer)\d*\.xml$", n))
        if "word/footnotes.xml" in names:
            xml_targets.append("word/footnotes.xml")
        for target in xml_targets:
            try:
                root = ET.fromstring(zf.read(target))
            except Exception:
                continue
            for p in root.iter():
                if not p.tag.endswith("}p") and p.tag != "p":
                    continue
                parts: list[str] = []
                for node in p.iter():
                    tag = node.tag.split("}")[-1]
                    if tag == "t" and node.text:
                        parts.append(node.text)
                    elif tag == "tab":
                        parts.append("\t")
                    elif tag in ("br", "cr"):
                        parts.append("\n")
                line = "".join(parts).strip()
                if line:
                    blocks.append(line)
    return sanitize_text("\n\n".join(blocks))


def _extract_pptx_text(raw: bytes) -> str:
    """Extract slide text from PowerPoint (.pptx) OOXML packages."""
    slides: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        slide_files = [n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)]
        slide_files.sort(key=lambda s: int(re.search(r"slide(\d+)\.xml$", s).group(1)))
        for idx, name in enumerate(slide_files, start=1):
            try:
                root = ET.fromstring(zf.read(name))
            except Exception:
                continue
            lines: list[str] = []
            for p in root.iter():
                if p.tag.split("}")[-1] != "p":
                    continue
                txt = "".join(
                    n.text for n in p.iter() if n.tag.split("}")[-1] == "t" and n.text
                ).strip()
                if txt:
                    lines.append(txt)
            if lines:
                slides.append(f"Slide {idx}:\n" + "\n".join(lines))
    return sanitize_text("\n\n".join(slides))


def _extract_xlsx_text(raw: bytes) -> str:
    """Extract readable cell text from Excel (.xlsx) OOXML workbooks."""
    sheets_out: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            try:
                sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in sroot.iter():
                    if si.tag.split("}")[-1] == "si":
                        shared.append("".join(n.text for n in si.iter() if n.tag.split("}")[-1] == "t" and n.text))
            except Exception:
                pass
        sheet_files = sorted(n for n in zf.namelist() if re.match(r"^xl/worksheets/sheet\d+\.xml$", n))
        for idx, name in enumerate(sheet_files, start=1):
            try:
                root = ET.fromstring(zf.read(name))
            except Exception:
                continue
            rows_txt: list[str] = []
            for row in root.iter():
                if row.tag.split("}")[-1] != "row":
                    continue
                cells: list[str] = []
                for c in row:
                    if c.tag.split("}")[-1] != "c":
                        continue
                    ctype = c.attrib.get("t", "")
                    val = ""
                    for child in c:
                        ctag = child.tag.split("}")[-1]
                        if ctag == "v" and child.text:
                            if ctype == "s":
                                try:
                                    val = shared[int(child.text)]
                                except Exception:
                                    val = child.text
                            else:
                                val = child.text
                        elif ctag == "is":
                            val = "".join(n.text for n in child.iter() if n.tag.split("}")[-1] == "t" and n.text)
                    if val.strip():
                        cells.append(val.strip())
                if cells:
                    rows_txt.append(" | ".join(cells))
            if rows_txt:
                sheets_out.append(f"Sheet {idx}:\n" + "\n".join(rows_txt))
    return sanitize_text("\n\n".join(sheets_out))


def _extract_odt_text(raw: bytes) -> str:
    """Extract paragraph/heading text from OpenDocument (.odt) files."""
    blocks: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        if "content.xml" in zf.namelist():
            root = ET.fromstring(zf.read("content.xml"))
            for elem in root.iter():
                tag = elem.tag.split("}")[-1]
                if tag in ("p", "h"):
                    txt = "".join(elem.itertext()).strip()
                    if txt:
                        blocks.append(txt)
    return sanitize_text("\n\n".join(blocks))


def _extract_rtf_text(raw: bytes) -> str:
    text = raw.decode("latin-1", errors="ignore")
    text = re.sub(r"\\'[0-9a-fA-F]{2}", " ", text)
    text = re.sub(r"\\par[d]?\b", "\n", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = text.replace("{", "").replace("}", "")
    return sanitize_text(text)


def extract_text_from_bytes(filename: str, raw: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return sanitize_text(_extract_pdf_text(raw))
    if ext == ".docx":
        return _extract_docx_text(raw)
    if ext == ".pptx":
        return _extract_pptx_text(raw)
    if ext == ".xlsx":
        return _extract_xlsx_text(raw)
    if ext == ".odt":
        return _extract_odt_text(raw)
    if ext == ".rtf":
        return _extract_rtf_text(raw)
    if ext == ".json":
        try:
            obj = json.loads(raw.decode("utf-8", errors="ignore"))
            return sanitize_text(json.dumps(obj, indent=2))
        except Exception:
            pass
    if raw[:4] == b"PK\x03\x04" or _is_likely_binary(raw):
        raise ValueError(
            f"Unsupported binary file '{filename}'. Supported grounding formats: "
            ".docx, .pdf, .pptx, .xlsx, .odt, .rtf, .txt, .md, .csv, .json, .html, and source code."
        )
    return sanitize_text(raw.decode("utf-8", errors="ignore"))


def _extract_pdf_text(raw: bytes) -> str:
    """Extract PDF text using PySide6.QtPdf if available, with pure-Python stream fallback."""
    try:
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        from PySide6.QtPdf import QPdfDocument

        doc = QPdfDocument()
        buf = QBuffer()
        buf.setData(QByteArray(raw))
        buf.open(QIODevice.OpenModeFlag.ReadOnly)
        doc.load(buf)
        pages = []
        for i in range(doc.pageCount()):
            txt = doc.getAllText(i).text()
            if txt:
                pages.append(txt)
        doc.close()
        if pages:
            return "\n\n".join(pages)
    except Exception:
        pass

    # Pure-Python fallback: decompress FlateDecode streams and extract literal strings
    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        data = match.group(1)
        try:
            data = zlib.decompress(data)
        except Exception:
            pass
        for s in re.findall(rb"\(([^()]{2,300})\)", data):
            decoded = s.decode("latin-1", errors="ignore").strip()
            if any(c.isalpha() for c in decoded):
                chunks.append(decoded)
    return " ".join(chunks)


_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+(.+)|(?:section|chapter|part)\s+[\w.-]+[:\-–]\s*(.+)|([A-Z][A-Za-z0-9 /&\-]{3,60}):)$"
)


def _detect_heading(para: str) -> str:
    first = para.splitlines()[0].strip() if para else ""
    if not first or len(first) > 90:
        return ""
    m = _HEADING_RE.match(first)
    if m:
        return (m.group(1) or m.group(2) or m.group(3) or "").strip()
    return ""


def chunk_text(
    text: str,
    chunk_size: int = 750,
    overlap: int = 120,
    doc_title: str = "",
) -> list[str]:
    """Contextual Retrieval chunker: tracks section headings & prepends compact context headers."""
    cleaned = sanitize_text(text)
    if not cleaned:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    raw_chunks: list[tuple[str, str]] = []  # (section_heading, body)
    current_heading = ""
    buf = ""
    buf_heading = ""

    for para in paragraphs:
        h = _detect_heading(para)
        if h:
            current_heading = h
        if len(buf) + len(para) + 2 <= chunk_size:
            if not buf:
                buf_heading = current_heading
            buf = f"{buf}\n\n{para}".strip()
        else:
            if buf:
                raw_chunks.append((buf_heading, buf))
            if len(para) <= chunk_size:
                buf = para
                buf_heading = current_heading
            else:
                start = 0
                while start < len(para):
                    end = min(len(para), start + chunk_size)
                    raw_chunks.append((current_heading, para[start:end].strip()))
                    if end >= len(para):
                        break
                    start = max(start + 1, end - overlap)
                buf = ""
                buf_heading = ""
    if buf:
        raw_chunks.append((buf_heading, buf))

    out: list[str] = []
    clean_title = (doc_title or "").strip()
    for heading, body in raw_chunks:
        if clean_title or heading:
            ctx_parts = [p for p in (clean_title, heading) if p]
            prefix = f"[Context: {' > '.join(ctx_parts)}]\n"
            if not body.startswith("[Context:"):
                out.append(prefix + body)
            else:
                out.append(body)
        else:
            out.append(body)
    return out


class GroundingStore:
    def __init__(self, db_path: Path = GROUNDING_DB) -> None:
        ensure_directories()
        self.db_path = db_path
        self._lock = threading.RLock()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    tag TEXT NOT NULL DEFAULT 'private',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    char_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    tokens_json TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                """
            )

    def add_document(
        self,
        title: str,
        text: str,
        source: str = "manual",
        tag: str = "private",
        chunk_size: int = 750,
    ) -> dict[str, Any]:
        chunks = chunk_text(text, chunk_size=chunk_size, doc_title=title)
        if not chunks:
            raise ValueError("Document contains no extractable text.")

        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents (title, source, tag, enabled, char_count, chunk_count, created_at)
                VALUES (?, ?, ?, 1, ?, ?, ?)
                """,
                (title.strip() or "Untitled Document", source, tag.strip() or "private", len(text), len(chunks), now),
            )
            doc_id = cur.lastrowid
            for idx, ch in enumerate(chunks):
                toks = tokenize(ch)
                emb = local_embed(ch).tobytes()
                conn.execute(
                    """
                    INSERT INTO chunks (doc_id, chunk_index, content, tokens_json, embedding)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (doc_id, idx, ch, json.dumps(toks), emb),
                )
            conn.commit()
        return {
            "id": doc_id,
            "title": title,
            "source": source,
            "tag": tag,
            "enabled": True,
            "char_count": len(text),
            "chunk_count": len(chunks),
            "created_at": now,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, source, tag, enabled, char_count, chunk_count, created_at "
                "FROM documents ORDER BY id DESC"
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "title": r["title"],
                    "source": r["source"],
                    "tag": r["tag"],
                    "enabled": bool(r["enabled"]),
                    "char_count": r["char_count"],
                    "chunk_count": r["chunk_count"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def set_document_enabled(self, doc_id: int, enabled: bool) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE documents SET enabled = ? WHERE id = ?", (1 if enabled else 0, doc_id))
            conn.commit()
            return cur.rowcount > 0

    def set_document_tag(self, doc_id: int, tag: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE documents SET tag = ? WHERE id = ?", (tag.strip() or "private", doc_id))
            conn.commit()
            return cur.rowcount > 0

    def delete_document(self, doc_id: int) -> bool:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            conn.commit()
            return cur.rowcount > 0

    def list_chunks(self, doc_id: int) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, doc_id, chunk_index, content FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC",
                (doc_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_chunk(self, chunk_id: int, content: str) -> dict[str, Any]:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Chunk content cannot be empty.")
        toks = tokenize(cleaned)
        emb = local_embed(cleaned).tobytes()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE chunks SET content = ?, tokens_json = ?, embedding = ? WHERE id = ?",
                (cleaned, json.dumps(toks), emb, chunk_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Chunk not found: {chunk_id}")
            row = conn.execute("SELECT doc_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            if row:
                tot_chars = conn.execute(
                    "SELECT COALESCE(SUM(LENGTH(content)), 0) FROM chunks WHERE doc_id = ?",
                    (row["doc_id"],),
                ).fetchone()[0]
                conn.execute("UPDATE documents SET char_count = ? WHERE id = ?", (int(tot_chars), row["doc_id"]))
            conn.commit()
        return {"id": chunk_id, "content": cleaned}

    def delete_chunk(self, chunk_id: int) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT doc_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            if not row:
                return False
            doc_id = row["doc_id"]
            conn.execute("DELETE FROM chunks WHERE id = ?", (chunk_id,))
            cnt = conn.execute("SELECT COUNT(*), COALESCE(SUM(LENGTH(content)), 0) FROM chunks WHERE doc_id = ?", (doc_id,)).fetchone()
            conn.execute(
                "UPDATE documents SET chunk_count = ?, char_count = ? WHERE id = ?",
                (int(cnt[0]), int(cnt[1]), doc_id),
            )
            conn.commit()
            return True

    def get_all_corpus_text(self, enabled_only: bool = True) -> str:
        with self._lock, self._connect() as conn:
            where = "WHERE d.enabled = 1" if enabled_only else ""
            rows = conn.execute(
                f"SELECT c.content FROM chunks c JOIN documents d ON c.doc_id = d.id {where} ORDER BY c.id"
            ).fetchall()
            return "\n\n".join(r["content"] for r in rows)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        allowed_tags: list[str] | None = None,
        neural_scorer: Callable[[np.ndarray, np.ndarray], float] | None = None,
        dense_embed_fn: Callable[[str], np.ndarray | None] | None = None,
    ) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        q_vec = local_embed(query)
        q_dense = dense_embed_fn(query) if dense_embed_fn is not None else None
        if not q_tokens and float(np.linalg.norm(q_vec)) == 0.0:
            return []

        with self._lock, self._connect() as conn:
            sql = """
                SELECT c.id, c.doc_id, c.chunk_index, c.content, c.tokens_json, c.embedding,
                       d.title, d.source, d.tag
                FROM chunks c
                JOIN documents d ON c.doc_id = d.id
                WHERE d.enabled = 1
            """
            params: list[Any] = []
            if allowed_tags is not None:
                if not allowed_tags:
                    return []
                placeholders = ",".join("?" for _ in allowed_tags)
                sql += f" AND d.tag IN ({placeholders})"
                params.extend(allowed_tags)
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        # Compute BM25 stats across active chunks
        n_docs = len(rows)
        doc_tokens: list[list[str]] = [json.loads(r["tokens_json"]) for r in rows]
        avg_dl = sum(len(t) for t in doc_tokens) / max(1, n_docs)
        df: dict[str, int] = {}
        q_set = set(q_tokens)
        for toks in doc_tokens:
            seen = set(toks)
            for qt in q_set:
                if qt in seen:
                    df[qt] = df.get(qt, 0) + 1

        k1, b = 1.5, 0.75
        scored: list[dict[str, Any]] = []
        for row, toks in zip(rows, doc_tokens):
            # BM25 score
            dl = max(1, len(toks))
            tf_map: dict[str, int] = {}
            for t in toks:
                if t in q_set:
                    tf_map[t] = tf_map.get(t, 0) + 1
            bm25 = 0.0
            for qt, tf in tf_map.items():
                idf = math.log(1.0 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                bm25 += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl))
            bm25_norm = 1.0 - math.exp(-bm25 / 3.0)

            # Cosine similarity on local semantic vector (+ optional GGUF dense embedding boost)
            c_vec = np.frombuffer(row["embedding"], dtype=np.float32)
            cos = float(np.dot(q_vec, c_vec))
            cos_norm = max(0.0, (cos + 1.0) * 0.5)
            if q_dense is not None and dense_embed_fn is not None:
                c_dense = dense_embed_fn(row["content"][:512])
                if c_dense is not None and c_dense.shape == q_dense.shape:
                    d_cos = float(np.dot(q_dense, c_dense))
                    cos_norm = 0.4 * cos_norm + 0.6 * max(0.0, (d_cos + 1.0) * 0.5)

            # Optional learned neural relevance score
            neural_score = 0.5
            if neural_scorer is not None:
                try:
                    neural_score = float(neural_scorer(q_vec, c_vec))
                except Exception:
                    neural_score = 0.5

            combined = 0.45 * bm25_norm + 0.35 * cos_norm + 0.20 * neural_score
            if combined > 0.22 or bm25 > 0.0:
                scored.append(
                    {
                        "chunk_id": row["id"],
                        "doc_id": row["doc_id"],
                        "doc_title": row["title"],
                        "source": row["source"],
                        "tag": row["tag"],
                        "chunk_index": row["chunk_index"],
                        "content": row["content"],
                        "score": round(combined, 4),
                        "bm25": round(bm25_norm, 4),
                        "semantic": round(cos_norm, 4),
                        "neural": round(neural_score, 4),
                    }
                )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            d = conn.execute("SELECT COUNT(*) AS n, COALESCE(SUM(char_count), 0) AS chars FROM documents").fetchone()
            c = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
            return {
                "document_count": int(d["n"]),
                "total_chars": int(d["chars"]),
                "chunk_count": int(c["n"]),
            }
