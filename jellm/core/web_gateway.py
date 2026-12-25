"""Offline-first controlled Internet Gateway 2.0 for jelSI.

Hard-blocks all outbound network access unless explicitly enabled by user settings.
Provides frontier-grade local web search & scraping with zero mandatory API keys:
1. Live Weather & Marine Surf Forecasts via official Open-Meteo JSON APIs (daily + hourly)
2. Multi-Provider Tiered Search:
   - Optional Pro JSON APIs (zero overhead when unconfigured): Brave Search, Tavily, SearXNG
   - Zero-key Structured APIs: Wikipedia extracts, arXiv papers, GitHub/StackExchange dev search,
     Google News RSS, DuckDuckGo HTML, Bing RSS
3. Readability-Grade HTML Extraction: strips nav/header/footer/aside/scripts, preserves HTML
   <table> blocks as Markdown tables, parses JSON-LD structured data and publication dates
4. In-Memory Chunk-and-Rerank: finds the highest-relevance passages anywhere in a 15,000+ char
   scraped page instead of truncating blindly at 1,400 chars
5. Optional JavaScript-Rendered SPA Fallback: isolated offscreen PySide6 QtWebEngine subprocess
   triggered ONLY when static HTML is sparse/JS-gated (strictly honoring domain guardrails)
6. Short-TTL SQLite Web Cache (data/web_cache.db) for instant follow-up turns
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
import math
import re
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from ..paths import DATA_DIR
from .cognitive_gate import analyze_prompt_goal, extract_location_robust, filter_sources_by_goal
from .guardrails import GuardrailEngine

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_APP_UA = "jelSI/1.0 (Local-First Desktop AI Assistant; +https://github.com/jellm)"

_WEATHER_RE = re.compile(
    r"\b(weather|forecast|temperature|temp|rain|snow|wind|humidity|uv index|surf(?:ing|er|ers)?|swell|wave height|waves|tides?|beach conditions?)\b",
    re.IGNORECASE,
)
_SURF_RE = re.compile(r"\b(surf(?:ing|er|ers)?|swell|wave|waves|tide|tides|ocean|beach|break)\b", re.IGNORECASE)
_ARXIV_RE = re.compile(r"\b(arxiv|paper|papers|preprint|research paper|study|benchmark paper|transformer architecture|kv cache paper)\b", re.IGNORECASE)
_CODE_DEV_RE = re.compile(r"\b(github|repo|repository|library|package|python|javascript|typescript|rust|luau|roblox|error|exception|traceback|stack overflow|api docs|sdk|release notes)\b", re.IGNORECASE)
_SPA_HINT_RE = re.compile(r"(__NEXT_DATA__|id=[\"'](?:root|app|__next)[\"']|enable javascript|loading\.\.\.|window\.__INITIAL_STATE__)", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)

_US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri",
    "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "DC": "District of Columbia",
}
_NEWS_RE = re.compile(
    r"\b(latest|news|today|recent|current|update|updates|2025|2026|happening|released?|announcement|score|game|price|stock)\b",
    re.IGNORECASE,
)

_WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Light rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Light snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Rain showers", 81: "Moderate rain showers", 82: "Heavy rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Severe thunderstorm with hail",
}

_STOPWORDS = {
    "what", "will", "the", "be", "for", "is", "are", "was", "were", "can", "you", "tell", "me",
    "give", "show", "please", "about", "how", "do", "does", "did", "a", "an", "of", "to", "in",
    "on", "at", "this", "that", "there", "latest", "current", "currently", "right", "now", "like",
    "with", "from", "and", "or", "if", "when", "where", "why", "which", "who", "find", "search",
}


class InternetDisabledError(PermissionError):
    """Raised whenever outbound internet access is requested while offline mode is active."""


class DomainBlockedError(PermissionError):
    """Raised when a URL violates user domain allowlist/blocklist rules."""


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript|svg|header|footer|nav|aside|form).*?>.*?</\1>", " ", raw_html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class _ReadabilityHTMLParser(HTMLParser):
    """Zero-dependency Readability-style HTML extractor preserving headings, lists, and Markdown tables."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "button", "iframe"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "main", "li", "br", "h1", "h2", "h3", "h4", "pre", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._in_title = False
        self._in_table = False
        self._in_cell = False
        self._title_parts: list[str] = []
        self._blocks: list[str] = []
        self._cur_buf: list[str] = []
        self._table_rows: list[list[str]] = []
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []
        self.published_date = ""
        self.meta_desc = ""

    def _flush_block(self) -> None:
        txt = re.sub(r"\s+", " ", "".join(self._cur_buf)).strip()
        self._cur_buf.clear()
        if len(txt) >= 2:
            self._blocks.append(txt)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "meta":
            prop = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "").strip()
            if content:
                if prop in ("article:published_time", "og:updated_time", "pubdate", "date", "dc.date") and not self.published_date:
                    self.published_date = content[:32]
                elif prop in ("description", "og:description") and not self.meta_desc:
                    self.meta_desc = content[:400]
            return
        if t == "title":
            self._in_title = True
            return
        if self._skip_stack:
            # Track nested tags matching the currently skipped container so its closing tag pops accurately
            if t == self._skip_stack[-1] or t in self._SKIP_TAGS:
                self._skip_stack.append(t)
            return
        if t in self._SKIP_TAGS:
            self._skip_stack.append(t)
            return
        # Skip obvious cookie/sidebar/ad containers by class/id
        cid = f"{attr_map.get('class', '')} {attr_map.get('id', '')}".lower()
        if t in ("div", "section") and re.search(r"\b(cookie|consent|navbar|breadcrumb|sidebar|footer|promo|advert|modal|popup)\b", cid):
            self._skip_stack.append(t)
            return
        if t == "table":
            self._flush_block()
            self._in_table = True
            self._table_rows = []
            return
        if self._in_table:
            if t == "tr":
                self._cur_row = []
            elif t in ("td", "th"):
                self._in_cell = True
                self._cur_cell = []
            return
        if t in ("h1", "h2", "h3", "h4"):
            self._flush_block()
            self._cur_buf.append(f"\n{'#' * int(t[1])} ")
        elif t == "li":
            self._flush_block()
            self._cur_buf.append("- ")
        elif t in self._BLOCK_TAGS:
            self._flush_block()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
            return
        if self._skip_stack:
            if t == self._skip_stack[-1]:
                self._skip_stack.pop()
            return
        if self._in_table:
            if t in ("td", "th") and self._in_cell:
                cell = re.sub(r"\s+", " ", "".join(self._cur_cell)).strip().replace("|", "/")
                self._cur_row.append(cell[:120])
                self._cur_cell = []
                self._in_cell = False
            elif t == "tr":
                if any(self._cur_row):
                    self._table_rows.append(self._cur_row)
                self._cur_row = []
            elif t == "table":
                self._in_table = False
                if self._table_rows:
                    max_cols = min(8, max(len(r) for r in self._table_rows))
                    md_lines: list[str] = []
                    for r_idx, row in enumerate(self._table_rows[:25]):
                        padded = (row + [""] * max_cols)[:max_cols]
                        md_lines.append("| " + " | ".join(padded) + " |")
                        if r_idx == 0:
                            md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")
                    self._blocks.append("\n".join(md_lines))
                self._table_rows = []
            return
        if t in self._BLOCK_TAGS:
            self._flush_block()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._skip_stack:
            return
        if self._in_table and self._in_cell:
            self._cur_cell.append(data)
        else:
            self._cur_buf.append(data)

    def get_result(self) -> dict[str, str]:
        self._flush_block()
        title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
        # Deduplicate adjacent boilerplate lines and preserve meaningful content
        deduped: list[str] = []
        seen: set[str] = set()
        for blk in self._blocks:
            key = blk.lower()[:120]
            if key in seen and not blk.startswith("|"):
                continue
            seen.add(key)
            deduped.append(blk)
        return {
            "title": title,
            "published_date": self.published_date,
            "meta_desc": self.meta_desc,
            "text": "\n\n".join(deduped).strip(),
        }


def _extract_json_ld_summary(raw_html: str) -> str:
    """Extract compact structured facts from <script type='application/ld+json'> blocks."""
    blocks = re.findall(r'(?is)<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', raw_html)
    facts: list[str] = []
    for raw in blocks[:4]:
        try:
            obj = json.loads(raw.strip())
        except Exception:
            continue
        items = obj if isinstance(obj, list) else (obj.get("@graph") if isinstance(obj, dict) and isinstance(obj.get("@graph"), list) else [obj])
        for it in items:
            if not isinstance(it, dict):
                continue
            parts: list[str] = []
            for key in ("name", "headline", "datePublished", "dateModified", "description"):
                val = it.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(f"{key}: {val.strip()[:220]}")
            offers = it.get("offers")
            if isinstance(offers, dict):
                price = offers.get("price")
                curr = offers.get("priceCurrency", "")
                avail = str(offers.get("availability", "")).rsplit("/", 1)[-1]
                if price is not None:
                    parts.append(f"price: {curr} {price} ({avail})".strip())
            rating = it.get("aggregateRating")
            if isinstance(rating, dict) and rating.get("ratingValue"):
                parts.append(f"rating: {rating.get('ratingValue')}/{rating.get('bestRating', 5)} ({rating.get('ratingCount', '')} reviews)")
            if parts:
                facts.append(" | ".join(parts))
    return "\n".join(facts[:3])[:700]


def clean_scraped_page_text(text: str) -> str:
    """Remove Wikipedia/MediaWiki UI chrome, hidden categories, and [edit] markers from scraped text."""
    s = str(text or "")
    # Cut off Wikipedia trailing Hidden categories / stub footer
    s = re.split(r"\n\s*Hidden categories\s*:", s, maxsplit=1, flags=re.IGNORECASE)[0]
    noise_lines = (
        r"^\s*Jump to content\s*$",
        r"^\s*From Wikipedia,\s*the free encyclopedia\s*$",
        r"^\s*\[edit\]\s*$",
        r"^\s*Add topic\s*$",
        r"^\s*-?\s*Articles with short description\s*$",
        r"^\s*-?\s*Short description is different from Wikidata\s*$",
        r"^\s*Several terms redirect here\.?\s*For other uses.*$",
        r"^\s*Main article:.*$",
        r"^\s*\[Structured Metadata\]\s*$",
    )
    for pat in noise_lines:
        s = re.sub(pat, "", s, flags=re.IGNORECASE | re.MULTILINE)
    s = re.sub(r"\[\s*edit\s*\]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def extract_clean_page(raw_html: str, url: str = "") -> dict[str, str]:
    """Extract clean article/table text, title, date, and JSON-LD facts from raw HTML."""
    # Optional trafilatura fast-path if installed in the user's Python environment
    traf_text = ""
    try:
        import trafilatura  # type: ignore
        traf_text = (trafilatura.extract(raw_html, include_tables=True, include_comments=False) or "").strip()
    except Exception:
        traf_text = ""

    parser = _ReadabilityHTMLParser()
    try:
        parser.feed(raw_html)
        parsed = parser.get_result()
    except Exception:
        parsed = {"title": url, "published_date": "", "meta_desc": "", "text": _strip_html(raw_html)}

    best_text = traf_text if len(traf_text) >= max(240, int(len(parsed["text"]) * 0.6)) else parsed["text"]
    if len(best_text) < 120 and parsed.get("meta_desc"):
        best_text = f"{parsed['meta_desc']}\n\n{best_text}".strip()

    json_ld = _extract_json_ld_summary(raw_html)
    best_text = clean_scraped_page_text(best_text)
    if json_ld and "wikipedia.org" not in (url or "").lower():
        best_text = f"[Structured Metadata]\n{json_ld}\n\n{best_text}".strip()

    return {
        "title": parsed.get("title") or url,
        "published_date": parsed.get("published_date", ""),
        "text": best_text,
    }


def rank_page_passages(
    text: str,
    query: str,
    max_chars: int = 1600,
    chunk_size: int = 620,
    overlap: int = 110,
    neural_scorer: Callable[[str, str], float] | None = None,
) -> str:
    """In-memory Chunk-and-Rerank: extracts the highest-relevance passages from anywhere in a long page."""
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean

    # Split preserving paragraph/table boundaries where possible
    chunks: list[str] = []
    start = 0
    n = len(clean)
    while start < n and len(chunks) < 40:
        end = min(n, start + chunk_size)
        if end < n:
            nl = clean.rfind("\n", start + int(chunk_size * 0.55), end)
            if nl > start:
                end = nl
        seg = clean[start:end].strip()
        if seg:
            chunks.append(seg)
        if end >= n:
            break
        start = max(end - overlap, start + 1)

    if not chunks:
        return clean[:max_chars]

    q_terms = [t.lower() for t in _WORD_RE.findall(query) if t.lower() not in _STOPWORDS]
    if not q_terms:
        return clean[:max_chars]

    # Fast BM25-like lexical scoring across chunks
    doc_freq: dict[str, int] = {}
    chunk_tokens: list[list[str]] = []
    for ch in chunks:
        toks = [t.lower() for t in _WORD_RE.findall(ch)]
        chunk_tokens.append(toks)
        for unique_t in set(toks):
            doc_freq[unique_t] = doc_freq.get(unique_t, 0) + 1

    avg_len = max(1.0, sum(len(t) for t in chunk_tokens) / len(chunk_tokens))
    scored: list[tuple[float, int, str]] = []
    for idx, (ch, toks) in enumerate(zip(chunks, chunk_tokens)):
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        score = 0.0
        dl = len(toks)
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f > 0:
                idf = math.log(1.0 + (len(chunks) - doc_freq.get(qt, 0) + 0.5) / (doc_freq.get(qt, 0) + 0.5))
                score += idf * ((f * 2.2) / (f + 1.2 * (1.0 - 0.75 + 0.75 * dl / avg_len)))
        # Mild bonus for tables/numbers & intro chunk
        if "| --- |" in ch:
            score += 0.45
        if idx == 0:
            score += 0.25
        if neural_scorer is not None:
            try:
                score += 0.35 * float(neural_scorer(query, ch[:400]))
            except Exception:
                pass
        scored.append((score, idx, ch))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected: list[tuple[int, str]] = []
    used = 0
    for _, idx, ch in scored:
        if used + len(ch) + 6 > max_chars and selected:
            continue
        selected.append((idx, ch))
        used += len(ch) + 6
        if used >= max_chars * 0.92:
            break
    # Preserve reading order of top passages
    selected.sort(key=lambda x: x[0])
    return "\n...\n".join(ch for _, ch in selected)[:max_chars]


def _deg_to_compass(deg: float | int | None) -> str:
    if deg is None:
        return ""
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((float(deg) + 11.25) // 22.5) % 16]


def _extract_weather_location(query: str) -> str:
    """Delegate to the deterministic Cognitive Gate multi-preposition location extractor."""
    return extract_location_robust(query)


class _WebCacheStore:
    """Tiny short-TTL SQLite cache for search results & scraped pages (instant follow-ups)."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (DATA_DIR / "web_cache.db")
        self._lock = threading.Lock()
        self._ready = False

    def _ensure(self) -> None:
        if self._ready:
            return
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS web_cache ("
                    "cache_key TEXT PRIMARY KEY, kind TEXT NOT NULL, payload_json TEXT NOT NULL, expires_at REAL NOT NULL)"
                )
            self._ready = True
        except Exception:
            pass

    def get(self, kind: str, key: str) -> Any | None:
        with self._lock:
            self._ensure()
            if not self._ready:
                return None
            h = hashlib.sha256(f"{kind}:{key}".encode("utf-8")).hexdigest()
            try:
                with sqlite3.connect(str(self.db_path)) as conn:
                    row = conn.execute("SELECT payload_json, expires_at FROM web_cache WHERE cache_key = ?", (h,)).fetchone()
                    if row and float(row[1]) > time.time():
                        return json.loads(row[0])
            except Exception:
                return None
        return None

    def put(self, kind: str, key: str, payload: Any, ttl_sec: int = 1200) -> None:
        if ttl_sec <= 0:
            return
        with self._lock:
            self._ensure()
            if not self._ready:
                return
            h = hashlib.sha256(f"{kind}:{key}".encode("utf-8")).hexdigest()
            now = time.time()
            try:
                with sqlite3.connect(str(self.db_path)) as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO web_cache (cache_key, kind, payload_json, expires_at) VALUES (?, ?, ?, ?)",
                        (h, kind, json.dumps(payload, ensure_ascii=False), now + ttl_sec),
                    )
                    conn.execute("DELETE FROM web_cache WHERE expires_at < ?", (now,))
                    conn.commit()
            except Exception:
                pass


class WebGateway:
    def __init__(self, guardrails: GuardrailEngine, cache_path: Path | None = None) -> None:
        self.guardrails = guardrails
        self.cache = _WebCacheStore(cache_path)

    def _assert_allowed(self, internet_cfg: dict[str, Any], url: str | None = None) -> None:
        if not internet_cfg.get("enabled", False):
            raise InternetDisabledError(
                "Internet access is currently DISABLED in jelSI Settings (Offline Mode). "
                "Switch to Online Mode to allow live web lookups."
            )
        if url:
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme not in ("http", "https"):
                raise DomainBlockedError(f"Unsupported URL scheme: {parsed.scheme}")
            host = (parsed.hostname or "").lower()
            if not host:
                raise DomainBlockedError("Invalid URL hostname")

            blocked = [d.strip().lower() for d in internet_cfg.get("blocked_domains", []) if d.strip()]
            for b in blocked:
                if host == b or host.endswith("." + b):
                    raise DomainBlockedError(f"Domain '{host}' is blocked by user settings.")

            allowed = [d.strip().lower() for d in internet_cfg.get("allowed_domains", []) if d.strip()]
            if allowed and not any(host == a or host.endswith("." + a) for a in allowed):
                raise DomainBlockedError(f"Domain '{host}' is not on the user's allowed domains list.")

    def _http_get_text(
        self,
        url: str,
        timeout: int = 12,
        user_agent: str = _BROWSER_UA,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        req_headers = {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(url, headers=req_headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            ctype = resp.headers.get("Content-Type", "text/plain")
            raw = resp.read(768_000).decode("utf-8", errors="ignore")
            return status, ctype, raw

    def _http_post_json(
        self,
        url: str,
        payload: dict[str, Any],
        timeout: int = 12,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        req_headers = {"User-Agent": _APP_UA, "Content-Type": "application/json", "Accept": "application/json"}
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=req_headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            data = json.loads(resp.read(768_000).decode("utf-8", errors="ignore"))
            return status, data

    def _render_js_page_offscreen(self, url: str, timeout_sec: float = 6.5) -> str:
        """Isolated cookie-less PySide6 QtWebEngine fallback for JS-only SPA pages (zero extra install)."""
        if getattr(sys, "frozen", False):
            return ""
        helper = (
            "import os, sys, json\n"
            "os.environ['QTWEBENGINE_DISABLE_SANDBOX'] = '1'\n"
            "os.environ['QTWEBENGINE_CHROMIUM_FLAGS'] = '--no-sandbox --disable-gpu'\n"
            "from PySide6.QtCore import Qt, QTimer, QUrl\n"
            "from PySide6.QtWidgets import QApplication\n"
            "from PySide6.QtWebEngineCore import QWebEngineProfile\n"
            "from PySide6.QtWebEngineWidgets import QWebEngineView\n"
            "app = QApplication([])\n"
            "prof = QWebEngineProfile()\n"
            "prof.setHttpCacheType(QWebEngineProfile.HttpCacheType.MemoryHttpCache)\n"
            "prof.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies)\n"
            "view = QWebEngineView()\n"
            "view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)\n"
            "out = {'html': ''}\n"
            "def grab():\n"
            "    view.page().toHtml(lambda h: (out.__setitem__('html', h or ''), app.quit()))\n"
            "view.loadFinished.connect(lambda _ok: QTimer.singleShot(1400, grab))\n"
            "view.load(QUrl(sys.argv[1]))\n"
            "view.show()\n"
            "QTimer.singleShot(5200, grab)\n"
            "app.exec()\n"
            "sys.stdout.write(out['html'][:500000])\n"
        )
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", helper, url],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                creationflags=creation_flags,
            )
            if proc.returncode == 0 and len(proc.stdout or "") > 300:
                return proc.stdout
        except Exception:
            pass
        return ""

    # --- Tier 1 Structured Domain APIs (Zero Key) ---

    def _fetch_noaa_nws_forecast(
        self,
        lat: float,
        lon: float,
        place_label: str,
        internet_cfg: dict[str, Any],
    ) -> dict[str, str] | None:
        """Official NOAA National Weather Service fallback/supplement for US locations (api.weather.gov, zero API key)."""
        if not (17.0 <= lat <= 72.0 and -180.0 <= lon <= -64.0):
            return None
        pts_url = f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}"
        noaa_headers = {"Accept": "application/geo+json"}
        try:
            self._assert_allowed(internet_cfg, pts_url)
            st, _, pts_raw = self._http_get_text(pts_url, timeout=8, user_agent="jelSI/1.0 (local-desktop)", headers=noaa_headers)
            if st != 200:
                return None
            props = json.loads(pts_raw).get("properties") or {}
            fc_url = str(props.get("forecast") or "").strip()
            if not fc_url:
                return None
            self._assert_allowed(internet_cfg, fc_url)
            st2, _, fc_raw = self._http_get_text(fc_url, timeout=8, user_agent="jelSI/1.0 (local-desktop)", headers=noaa_headers)
            if st2 != 200:
                return None
            periods = (json.loads(fc_raw).get("properties") or {}).get("periods") or []
            if not periods:
                return None
            lines = [f"Official NOAA National Weather Service Forecast — {place_label} ({lat:.2f}, {lon:.2f}):"]
            for p in periods[:10]:
                lines.append(
                    f"  - {p.get('name', 'Period')}: {p.get('temperature')}°{p.get('temperatureUnit', 'F')}, "
                    f"Wind {p.get('windSpeed', '?')} {p.get('windDirection', '')}, "
                    f"{p.get('shortForecast', '')} — {str(p.get('detailedForecast', ''))[:240]}"
                )
            return {
                "title": f"Official NOAA NWS Forecast — {place_label} (weather.gov)",
                "url": fc_url,
                "snippet": "\n".join(lines)[:2600],
            }
        except Exception:
            return None

    _noaa_tide_stations_cache: list[dict[str, Any]] | None = None

    def _fetch_open_meteo_historical(
        self,
        lat: float,
        lon: float,
        place_label: str,
        target_dates: list[str],
        past_years: list[int],
        internet_cfg: dict[str, Any],
    ) -> dict[str, str] | None:
        """Fetch verified historical daily temperatures & wind for matching calendar dates via Open-Meteo Archive API (zero key)."""
        if not target_dates or not past_years:
            return None
        from datetime import date as _date
        lines = [f"Official Historical Weather Archive — {place_label} (Open-Meteo ERA5/Archive):"]
        any_rows = False
        for yr in past_years[:4]:
            try:
                mapped: list[str] = []
                for iso in target_dates:
                    d = _date.fromisoformat(iso)
                    day_clamped = min(d.day, 28 if d.month == 2 else d.day)
                    mapped.append(f"{yr:04d}-{d.month:02d}-{day_clamped:02d}")
                s_iso, e_iso = min(mapped), max(mapped)
                arc_url = (
                    f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
                    f"&start_date={s_iso}&end_date={e_iso}"
                    "&daily=temperature_2m_max,temperature_2m_min,temperature_2m_mean,wind_speed_10m_max"
                    "&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=auto"
                )
                self._assert_allowed(internet_cfg, arc_url)
                st, _, raw = self._http_get_text(arc_url, timeout=8)
                if st != 200:
                    continue
                daily = (json.loads(raw) or {}).get("daily") or {}
                d_times = daily.get("time") or []
                d_hi = daily.get("temperature_2m_max") or []
                d_lo = daily.get("temperature_2m_min") or []
                d_mean = daily.get("temperature_2m_mean") or []
                d_wind = daily.get("wind_speed_10m_max") or []
                for i, dt_str in enumerate(d_times):
                    hi_v = d_hi[i] if i < len(d_hi) else None
                    lo_v = d_lo[i] if i < len(d_lo) else None
                    mn_v = d_mean[i] if i < len(d_mean) else None
                    wd_v = d_wind[i] if i < len(d_wind) else None
                    if hi_v is not None or mn_v is not None:
                        any_rows = True
                        lines.append(
                            f"  - {dt_str} ({yr}): Mean {mn_v}°F, High {hi_v}°F / Low {lo_v}°F, Max Wind {wd_v} mph"
                        )
            except Exception:
                continue
        if not any_rows:
            return None
        return {
            "title": f"Historical Weather Archive ({', '.join(str(y) for y in past_years[:4])}) — {place_label} (Open-Meteo)",
            "url": "https://open-meteo.com/en/docs/historical-weather-api",
            "snippet": "\n".join(lines)[:2400],
        }

    def _fetch_noaa_tides(
        self,
        lat: float,
        lon: float,
        place_label: str,
        date_ranges: list[tuple[str, str, str]],
        internet_cfg: dict[str, Any],
    ) -> dict[str, str] | None:
        """Fetch official NOAA CO-OPS High/Low Tide levels (ft MLLW) for US coastal locations (zero API key)."""
        if not (17.0 <= lat <= 72.0 and -180.0 <= lon <= -64.0) or not date_ranges:
            return None
        import math
        try:
            stations = WebGateway._noaa_tide_stations_cache
            if stations is None:
                st_url = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=tidepredictions"
                self._assert_allowed(internet_cfg, st_url)
                req = urllib.request.Request(st_url, headers={"User-Agent": "jelSI/1.0 (local-desktop)"})
                with urllib.request.urlopen(req, timeout=12) as resp:
                    raw = resp.read(3_500_000).decode("utf-8", errors="ignore")
                stations = (json.loads(raw) or {}).get("stations") or []
                WebGateway._noaa_tide_stations_cache = stations

            best_st: dict[str, Any] | None = None
            best_km = 130.0
            lat1 = math.radians(lat)
            for s in stations:
                try:
                    slat = float(s.get("lat"))
                    slon = float(s.get("lng"))
                except (TypeError, ValueError):
                    continue
                dlat = math.radians(slat - lat)
                dlon = math.radians(slon - lon)
                a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(math.radians(slat)) * math.sin(dlon / 2) ** 2
                km = 6371.0 * 2 * math.asin(min(1.0, math.sqrt(a)))
                if km < best_km:
                    best_km = km
                    best_st = s
            if not best_st:
                return None

            sid = str(best_st.get("id") or "")
            sname = str(best_st.get("name") or sid)
            sstate = str(best_st.get("state") or "")
            lines = [
                f"Official NOAA CO-OPS High/Low Tides — Station {sid} ({sname}, {sstate}; {best_km:.1f} km from {place_label}, Datum: MLLW ft):"
            ]
            any_rows = False
            for label, s_iso, e_iso in date_ranges[:5]:
                b_dt = s_iso.replace("-", "")
                e_dt = e_iso.replace("-", "")
                t_url = (
                    "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
                    f"?product=predictions&datum=MLLW&station={sid}&time_zone=lst_ldt"
                    f"&units=english&interval=hilo&format=json&begin_date={b_dt}&end_date={e_dt}"
                )
                try:
                    self._assert_allowed(internet_cfg, t_url)
                    sc, _, traw = self._http_get_text(t_url, timeout=8, user_agent="jelSI/1.0 (local-desktop)")
                    if sc != 200:
                        continue
                    preds = (json.loads(traw) or {}).get("predictions") or []
                    if not preds:
                        continue
                    highs = [float(p["v"]) for p in preds if str(p.get("type", "")).upper() == "H" and p.get("v") is not None]
                    lows = [float(p["v"]) for p in preds if str(p.get("type", "")).upper() == "L" and p.get("v") is not None]
                    if highs or lows:
                        any_rows = True
                        hi_max = f"{max(highs):.2f} ft" if highs else "N/A"
                        hi_avg = f"{(sum(highs)/len(highs)):.2f} ft" if highs else "N/A"
                        lo_min = f"{min(lows):.2f} ft" if lows else "N/A"
                        lo_avg = f"{(sum(lows)/len(lows)):.2f} ft" if lows else "N/A"
                        lines.append(
                            f"  - {label} ({s_iso} to {e_iso}): High Tide max {hi_max} (avg {hi_avg}) | Low Tide min {lo_min} (avg {lo_avg})"
                        )
                except Exception:
                    continue
            if not any_rows:
                return None
            return {
                "title": f"Official NOAA CO-OPS Tide Levels — {sname}, {sstate} (Station {sid})",
                "url": f"https://tidesandcurrents.noaa.gov/noaatidepredictions.html?id={sid}",
                "snippet": "\n".join(lines)[:2400],
            }
        except Exception:
            return None

    def _fetch_open_meteo(self, query: str, internet_cfg: dict[str, Any]) -> list[dict[str, str]]:
        """Fetch live weather + optional marine surf conditions from official zero-key Open-Meteo APIs."""
        if not _WEATHER_RE.search(query):
            return []
        loc = _extract_weather_location(query)
        if not loc or len(loc) < 2:
            return []

        city_q = loc
        region_hint = ""
        if "," in loc:
            parts = [p.strip() for p in loc.split(",", 1)]
            city_q = parts[0]
            r_raw = parts[1].upper()
            region_hint = _US_STATES.get(r_raw, parts[1]).lower()
        else:
            m_st = re.match(r"^(.+?)\s+([A-Za-z]{2})$", loc)
            if m_st and m_st.group(2).upper() in _US_STATES:
                city_q = m_st.group(1).strip()
                region_hint = _US_STATES[m_st.group(2).upper()].lower()

        candidates_try = [city_q]
        if loc != city_q:
            candidates_try.append(loc)
        c_words = city_q.split()
        if len(c_words) >= 3:
            candidates_try.append(" ".join(c_words[:-1]))

        hits: list[dict[str, Any]] = []
        for q_try in candidates_try:
            geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote_plus(q_try)}&count=8&language=en&format=json"
            try:
                self._assert_allowed(internet_cfg, geo_url)
                _, _, geo_raw = self._http_get_text(geo_url, timeout=8)
                hits = json.loads(geo_raw).get("results") or []
                if hits:
                    break
            except Exception:
                continue
        if not hits:
            return []

        place = hits[0]
        if region_hint:
            for h in hits:
                adm = str(h.get("admin1", "")).lower()
                cc = str(h.get("country", "")).lower()
                if region_hint in adm or region_hint in cc:
                    place = h
                    break
        lat, lon = place["latitude"], place["longitude"]
        place_label = ", ".join(p for p in [place.get("name"), place.get("admin1"), place.get("country")] if p)

        def _fmt_day(iso_date: str) -> str:
            try:
                from datetime import date as _date
                d = _date.fromisoformat(iso_date)
                return f"{d.strftime('%A')} {iso_date}"
            except Exception:
                return iso_date

        wants_hourly = bool(re.search(r"\b(hourly|hour by hour|by hour|morning|afternoon|evening)\b", query, re.IGNORECASE))
        day_m = re.search(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today)\b", query, re.IGNORECASE)
        target_day_word = day_m.group(1).lower() if day_m else ""

        def _pick_target_date(iso_dates: list[str]) -> str:
            if not iso_dates:
                return ""
            if target_day_word == "today" or not target_day_word:
                return iso_dates[0]
            if target_day_word == "tomorrow" and len(iso_dates) > 1:
                return iso_dates[1]
            for d_str in iso_dates:
                if _fmt_day(d_str).lower().startswith(target_day_word):
                    return d_str
            return iso_dates[0]

        out: list[dict[str, str]] = []
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m,wind_direction_10m"
            "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max,wind_direction_10m_dominant"
            + ("&hourly=temperature_2m,precipitation_probability,wind_speed_10m,wind_direction_10m" if wants_hourly else "")
            + "&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=auto&forecast_days=7"
        )
        try:
            self._assert_allowed(internet_cfg, wx_url)
            _, _, wx_raw = self._http_get_text(wx_url, timeout=8)
            wx = json.loads(wx_raw)
            cur = wx.get("current") or {}
            daily = wx.get("daily") or {}
            t_f = cur.get("temperature_2m")
            t_c = round((t_f - 32) * 5 / 9, 1) if isinstance(t_f, (int, float)) else None
            fl_f = cur.get("apparent_temperature")
            w_spd = cur.get("wind_speed_10m")
            w_dir = _deg_to_compass(cur.get("wind_direction_10m"))
            cond = _WMO_CODES.get(cur.get("weather_code"), f"Code {cur.get('weather_code')}")
            lines = [
                f"Location: {place_label} ({lat:.2f}, {lon:.2f})",
                f"Current Conditions ({cur.get('time', 'now')}): {cond}, {t_f}°F ({t_c}°C), feels like {fl_f}°F, "
                f"humidity {cur.get('relative_humidity_2m')}%, wind {w_spd} mph {w_dir}, precip {cur.get('precipitation')} mm.",
                "7-Day Weather Forecast:",
            ]
            dates = daily.get("time") or []
            hi = daily.get("temperature_2m_max") or []
            lo = daily.get("temperature_2m_min") or []
            pop = daily.get("precipitation_probability_max") or []
            wmax = daily.get("wind_speed_10m_max") or []
            wdd = daily.get("wind_direction_10m_dominant") or []
            dcodes = daily.get("weather_code") or []
            for i in range(min(7, len(dates))):
                dcond = _WMO_CODES.get(dcodes[i] if i < len(dcodes) else None, "")
                ddir = _deg_to_compass(wdd[i]) if i < len(wdd) else ""
                lines.append(
                    f"  - {_fmt_day(dates[i])}: {dcond}, High {hi[i]}°F / Low {lo[i]}°F, "
                    f"Rain {pop[i] if i < len(pop) else '?'}%, Wind {wmax[i] if i < len(wmax) else '?'} mph {ddir}"
                )
            if wants_hourly and wx.get("hourly"):
                hr = wx["hourly"]
                htimes = hr.get("time") or []
                htemp = hr.get("temperature_2m") or []
                hpop = hr.get("precipitation_probability") or []
                hwspd = hr.get("wind_speed_10m") or []
                hwdir = hr.get("wind_direction_10m") or []
                tdate = _pick_target_date(dates)
                if tdate:
                    lines.append(f"Hourly Weather Breakdown ({_fmt_day(tdate)}):")
                    for i, ts in enumerate(htimes):
                        if ts.startswith(tdate) and ts.endswith((":00",)) and int(ts[11:13]) % 3 == 0:
                            lines.append(
                                f"  - {ts[11:16]}: {htemp[i]}°F, Wind {hwspd[i]} mph {_deg_to_compass(hwdir[i])}, Rain {hpop[i]}%"
                            )
            out.append({"title": f"Live Weather Forecast — {place_label} (Open-Meteo)", "url": "https://open-meteo.com/", "snippet": "\n".join(lines)})
        except Exception:
            pass

        if _SURF_RE.search(query):
            marine_url = (
                f"https://marine-api.open-meteo.com/v1/marine?latitude={lat}&longitude={lon}"
                "&current=wave_height,wave_direction,wave_period,swell_wave_height,swell_wave_direction,swell_wave_period"
                "&daily=wave_height_max,wave_direction_dominant,wave_period_max,swell_wave_height_max,swell_wave_period_max"
                + ("&hourly=wave_height,wave_period,wave_direction,swell_wave_height,swell_wave_period" if wants_hourly else "")
                + "&length_unit=imperial&timezone=auto&forecast_days=7"
            )
            try:
                self._assert_allowed(internet_cfg, marine_url)
                _, _, m_raw = self._http_get_text(marine_url, timeout=8)
                mr = json.loads(m_raw)
                mc = mr.get("current") or {}
                md = mr.get("daily") or {}
                if mc.get("wave_height") is not None or (md.get("wave_height_max") and md["wave_height_max"][0] is not None):
                    mlines = [
                        f"Marine & Surf Forecast — {place_label} ({mc.get('time', 'now')}):",
                        f"  Current Waves: {mc.get('wave_height')} ft @ {mc.get('wave_period')}s from {_deg_to_compass(mc.get('wave_direction'))} "
                        f"| Primary Swell: {mc.get('swell_wave_height')} ft @ {mc.get('swell_wave_period')}s from {_deg_to_compass(mc.get('swell_wave_direction'))}",
                        "7-Day Marine Surf Outlook:",
                    ]
                    mdates = md.get("time") or []
                    mwh = md.get("wave_height_max") or []
                    mwd = md.get("wave_direction_dominant") or []
                    mwp = md.get("wave_period_max") or []
                    msw = md.get("swell_wave_height_max") or []
                    msp = md.get("swell_wave_period_max") or []
                    for i in range(min(7, len(mdates))):
                        mdir = _deg_to_compass(mwd[i]) if i < len(mwd) else ""
                        mlines.append(
                            f"  - {_fmt_day(mdates[i])}: Max wave {mwh[i]} ft @ {mwp[i] if i < len(mwp) else '?'}s from {mdir}, "
                            f"swell {msw[i] if i < len(msw) else '?'} ft @ {msp[i] if i < len(msp) else '?'}s"
                        )
                    if wants_hourly and mr.get("hourly"):
                        mh = mr["hourly"]
                        mht = mh.get("time") or []
                        mhwh = mh.get("wave_height") or []
                        mhwp = mh.get("wave_period") or []
                        mhwd = mh.get("wave_direction") or []
                        mhsw = mh.get("swell_wave_height") or []
                        tdate = _pick_target_date(mdates)
                        if tdate:
                            mlines.append(f"Hourly Surf Breakdown ({_fmt_day(tdate)}):")
                            for i, ts in enumerate(mht):
                                if ts.startswith(tdate) and int(ts[11:13]) % 2 == 0 and 6 <= int(ts[11:13]) <= 20:
                                    mlines.append(
                                        f"  - {ts[11:16]}: Waves {mhwh[i]} ft @ {mhwp[i]}s from {_deg_to_compass(mhwd[i])}, swell {mhsw[i]} ft"
                                    )
                    out.append({
                        "title": f"Live Marine & Surf Forecast — {place_label} (Open-Meteo Marine)",
                        "url": "https://open-meteo.com/en/docs/marine-weather-api",
                        "snippet": "\n".join(mlines),
                    })
            except Exception:
                pass

        # Official NOAA NWS supplement / fallback (authoritative coastal wind, fronts & weather modeling)
        if _SURF_RE.search(query) or len(out) < 2:
            noaa_hit = self._fetch_noaa_nws_forecast(lat, lon, place_label, internet_cfg)
            if noaa_hit:
                out.append(noaa_hit)

        # Resolve target calendar dates & any requested historical comparison years (e.g. 2024, 2025)
        from datetime import date as _date
        try:
            from .cognitive_gate import resolve_timeframe_dates as _resolve_tf
            tf_dates = (_resolve_tf(query) or {}).get("dates") or []
        except Exception:
            tf_dates = []
        today_dt = _date.today()
        target_dates = tf_dates or [today_dt.isoformat()]
        past_years = sorted({
            int(y)
            for y in re.findall(r"\b(19\d{2}|20\d{2})\b", query)
            if 1980 <= int(y) < today_dt.year
        })

        # Official Historical Weather Archive (Open-Meteo ERA5) for requested past years
        if past_years:
            hist_hit = self._fetch_open_meteo_historical(
                lat, lon, place_label, target_dates, past_years, internet_cfg
            )
            if hist_hit:
                out.append(hist_hit)

        # Official NOAA CO-OPS High/Low Tide Levels (current target dates + requested historical years)
        if _SURF_RE.search(query) or re.search(r"\btides?\b", query, re.IGNORECASE):
            tide_ranges: list[tuple[str, str, str]] = []
            for yr in past_years[:4]:
                try:
                    mapped = [
                        f"{yr:04d}-{_date.fromisoformat(d).month:02d}-{min(_date.fromisoformat(d).day, 28 if _date.fromisoformat(d).month == 2 else _date.fromisoformat(d).day):02d}"
                        for d in target_dates
                    ]
                    tide_ranges.append((f"{yr} Historical", min(mapped), max(mapped)))
                except Exception:
                    continue
            tide_ranges.append((f"{today_dt.year} Forecast", min(target_dates), max(target_dates)))
            tide_hit = self._fetch_noaa_tides(lat, lon, place_label, tide_ranges, internet_cfg)
            if tide_hit:
                out.append(tide_hit)

        return out

    def _fetch_fred_economics(self, query: str, internet_cfg: dict[str, Any]) -> list[dict[str, str]]:
        """Fetch official zero-key Federal Reserve (FRED) historical US economic time-series CSVs."""
        q = (query or "").strip()
        if not q:
            return []
        ql = q.lower()
        # Only trigger for US / general macroeconomic & historical salary/cost/housing/rate queries
        _ECON_CATALOG: list[tuple[str, str, str, str]] = [
            # (regex, fred_id, display_name, unit)
            (r"\b(salary|salaries|wage|wages|income|earnings|pay)\b", "A939RC0A052NBEA", "US Per-Capita Income ($)", "$"),
            (r"\b(median\s+household\s+income|household\s+income|median\s+income)\b", "MEHOINUSA646N", "US Median Household Income ($)", "$"),
            (r"\b(cost\s+of\s+living|cpi|inflation|consumer\s+price|living\s+cost)\b", "CPIAUCSL", "US Cost of Living CPI (idx)", "idx"),
            (r"\b(home\s+price|house\s+price|housing\s+price|housing\s+cost|real\s+estate\s+price)\b", "MSPUS", "US Median Home Sale Price ($)", "$"),
            (r"\b(unemployment|jobless)\b", "UNRATE", "US Unemployment Rate (%)", "%"),
            (r"\b(gdp|gross\s+domestic\s+product)\b", "GDP", "US Nominal GDP ($B)", "$B"),
            (r"\b(mortgage|30[- ]year\s+rate)\b", "MORTGAGE30US", "US 30-Year Fixed Mortgage Rate (%)", "%"),
            (r"\b(fed\s+funds|federal\s+funds|interest\s+rate)\b", "FEDFUNDS", "US Federal Funds Rate (%)", "%"),
        ]
        # Avoid false-positive triggers on non-US countries
        if re.search(r"\b(uk|united\s+kingdom|britain|canada|australia|germany|france|japan|china|india|europe|eu)\b", ql) and not re.search(r"\b(u\.?s\.?a?\.?|united\s+states|american?)\b", ql):
            return []

        matched: list[tuple[str, str, str]] = []
        seen_ids: set[str] = set()
        for pat, fid, name, unit in _ECON_CATALOG:
            if re.search(pat, ql, re.IGNORECASE) and fid not in seen_ids:
                matched.append((fid, name, unit))
                seen_ids.add(fid)
        if not matched:
            return []

        by_decade = bool(re.search(r"\b(decade|decades|100\s+years|century|50\s+years|1920|1930|1940|1950|1960)\b", ql))
        matched = matched[:3]  # Up to 3 parallel FRED series

        def _load_fred(fid: str) -> dict[int, list[float]]:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fid}"
            self._assert_allowed(internet_cfg, url)
            req = urllib.request.Request(url, headers={"User-Agent": "jelSI/1.0 (local-desktop)"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read(2_000_000).decode("utf-8", errors="ignore")
            by_yr: dict[int, list[float]] = {}
            for ln in raw.splitlines()[1:]:
                parts = ln.split(",")
                if len(parts) < 2 or not parts[0][:4].isdigit():
                    continue
                try:
                    val = float(parts[1])
                except ValueError:
                    continue
                yr = int(parts[0][:4])
                by_yr.setdefault(yr, []).append(val)
            return by_yr

        series_data: list[tuple[str, str, str, dict[int, float]]] = []
        with ThreadPoolExecutor(max_workers=len(matched)) as pool:
            futs = [(fid, name, unit, pool.submit(_load_fred, fid)) for fid, name, unit in matched]
            for fid, name, unit, fut in futs:
                try:
                    by_yr = fut.result()
                    if by_yr:
                        yr_avg = {y: round(sum(vs) / len(vs), 2) for y, vs in by_yr.items()}
                        series_data.append((fid, name, unit, yr_avg))
                except Exception:
                    continue

        if not series_data:
            return self._fetch_bls_economics(q, internet_cfg)

        all_years = sorted({y for _, _, _, d in series_data for y in d.keys()})
        if not all_years:
            return []

        if by_decade:
            decades = sorted({(y // 10) * 10 for y in all_years if y >= 1920})
            rows_md: list[str] = []
            hdr = "| Decade | " + " | ".join(name for _, name, _, _ in series_data) + " |"
            sep = "|---|" + "|".join("---" for _ in series_data) + "|"
            for dec in decades:
                vals_cells: list[str] = []
                any_val = False
                for _, _, unit, yr_map in series_data:
                    d_vals = [v for y, v in yr_map.items() if dec <= y < dec + 10]
                    if d_vals:
                        any_val = True
                        avg_v = sum(d_vals) / len(d_vals)
                        if unit == "$":
                            vals_cells.append(f"${avg_v:,.0f}")
                        elif unit in ("%", "idx"):
                            vals_cells.append(f"{avg_v:.1f}")
                        else:
                            vals_cells.append(f"{avg_v:,.1f}")
                    else:
                        vals_cells.append("N/A")
                if any_val:
                    rows_md.append(f"| {dec}s | " + " | ".join(vals_cells) + " |")
            table_txt = "\n".join([hdr, sep] + rows_md)
        else:
            recent_yrs = all_years[-12:]
            hdr = "| Year | " + " | ".join(name for _, name, _, _ in series_data) + " |"
            sep = "|---|" + "|".join("---" for _ in series_data) + "|"
            rows_md = []
            for y in recent_yrs:
                vals_cells = []
                for _, _, unit, yr_map in series_data:
                    v = yr_map.get(y)
                    if v is not None:
                        vals_cells.append(f"${v:,.0f}" if unit == "$" else (f"{v:.1f}" if unit in ("%", "idx") else f"{v:,.1f}"))
                    else:
                        vals_cells.append("N/A")
                rows_md.append(f"| {y} | " + " | ".join(vals_cells) + " |")
            table_txt = "\n".join([hdr, sep] + rows_md)

        fids_str = ", ".join(fid for fid, _, _, _ in series_data)
        snippet = (
            f"Official Federal Reserve Economic Data (FRED — Federal Reserve Bank of St. Louis; Series: {fids_str}):\n"
            f"Note: Use these EXACT verified government statistics verbatim. Do NOT alter or invent numbers for decades marked N/A.\n\n"
            f"{table_txt}"
        )
        return [{
            "title": f"Official Federal Reserve Economic Data (FRED: {fids_str})",
            "url": f"https://fred.stlouisfed.org/series/{series_data[0][0]}",
            "snippet": snippet[:2800],
        }]

    def _fetch_bls_economics(self, query: str, internet_cfg: dict[str, Any]) -> list[dict[str, str]]:
        """Fast zero-key fallback to official US Bureau of Labor Statistics Public API v2 (UNRATE, CPI, Wages)."""
        ql = (query or "").lower()
        bls_catalog = [
            (r"\b(unemployment|jobless)\b", "LNS14000000", "US Unemployment Rate (%)"),
            (r"\b(cost\s+of\s+living|cpi|inflation|consumer\s+price)\b", "CUSR0000SA0", "US Consumer Price Index CPI-U"),
            (r"\b(salary|salaries|wage|wages|income|earnings|hourly)\b", "CES0500000003", "US Avg Hourly Earnings ($)"),
        ]
        matched = [(sid, name) for pat, sid, name in bls_catalog if re.search(pat, ql, re.IGNORECASE)]
        if not matched:
            return []
        cur_yr = datetime.now().year
        start_yr = max(cur_yr - 8, 2018) if re.search(r"\b(2020|covid|pandemic|peak|history|historical|compare|last\s+\d+)\b", ql) else max(cur_yr - 2, 2023)
        out: list[dict[str, str]] = []
        for sid, name in matched[:2]:
            url = f"https://api.bls.gov/publicAPI/v2/timeseries/data/{sid}?startyear={start_yr}&endyear={cur_yr}"
            try:
                self._assert_allowed(internet_cfg, url)
                req = urllib.request.Request(url, headers={"User-Agent": "jelSI/1.3 (local-desktop)"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read(1_000_000).decode("utf-8", errors="ignore"))
                pts = (((data.get("Results") or {}).get("series") or [{}])[0].get("data") or [])
                if not pts:
                    continue
                latest = pts[0]
                lines = [
                    f"Official US Bureau of Labor Statistics ({sid}) — {name}",
                    f"Latest Published Value: {latest.get('periodName', '')} {latest.get('year', '')} = {latest.get('value', '')}",
                ]
                # Include peak/notable historical points if requested (e.g. 2020 COVID peak)
                by_yr: dict[str, list[tuple[str, float]]] = {}
                for p in pts:
                    try:
                        by_yr.setdefault(str(p.get("year", "")), []).append((str(p.get("periodName", "")), float(p.get("value"))))
                    except (TypeError, ValueError):
                        continue
                lines.append("\n| Year | Latest / Avg | Peak Month |")
                lines.append("|---|---|---|")
                for yr in sorted(by_yr.keys(), reverse=True)[:8]:
                    vals = by_yr[yr]
                    avg_v = round(sum(v for _, v in vals) / len(vals), 2)
                    pk_m, pk_v = max(vals, key=lambda x: x[1])
                    lines.append(f"| {yr} | {vals[0][0]}: {vals[0][1]} (avg {avg_v}) | {pk_m}: {pk_v} |")
                out.append({
                    "title": f"Official US Bureau of Labor Statistics — {name} ({sid})",
                    "url": f"https://data.bls.gov/timeseries/{sid}",
                    "snippet": "\n".join(lines)[:2400],
                    "corroboration_status": "official_gov_telemetry",
                })
            except Exception:
                continue
        return out

    def _fetch_nvd_cves(self, query: str, internet_cfg: dict[str, Any]) -> list[dict[str, str]]:
        """Zero-key official NIST NVD API v2 lookup for recent CVEs & security advisories."""
        ql = (query or "").lower()
        if not re.search(r"\b(cve|cves|vulnerabilit(?:y|ies)|security\s+advisor(?:y|ies)|zero[- ]day|flaws?\s+disclosed)\b", ql):
            return []
        # Extract target product/software token cleanly (strip generic security/question filler)
        _CVE_FILLER = {
            "what", "are", "the", "most", "recent", "latest", "newest", "new", "current", "security",
            "vulnerability", "vulnerabilities", "cve", "cves", "disclosed", "published", "for",
            "in", "on", "of", "about", "cite", "real", "urls", "url", "links", "sources",
            "advisory", "advisories", "flaws", "bugs", "known", "critical", "high", "list",
            "give", "me", "show", "find", "any", "or", "and", "with", "details", "summary",
            "cvss", "score", "scores", "nvd", "mitre", "severity", "impact", "patch", "patches",
            "fix", "fixes", "affected", "affecting", "impacting", "targeting", "hitting",
            "version", "versions", "mitigation", "remediation", "include", "including", "ids", "id",
            "report", "table", "chart", "explain", "tell", "please", "from", "last", "past",
        }
        # Structural product extraction: prefer explicit target right after "for/affecting/impacting/in <Product>"
        m_prod = re.search(
            r"\b(?:for|affecting|impacting|targeting|hitting|in)\s+([A-Za-z][A-Za-z0-9._+-]{1,32})(?:\s+([A-Za-z0-9._+-]{2,24}))?",
            query,
            re.IGNORECASE,
        )
        prod_cands: list[str] = []
        if m_prod:
            p1 = m_prod.group(1)
            if p1 and p1.lower() not in _CVE_FILLER:
                prod_cands.append(p1)
                p2 = m_prod.group(2)
                if p2 and p2.lower() not in _CVE_FILLER and not p2.lower().startswith(("with", "and", "or")):
                    prod_cands.append(p2)
        toks = prod_cands or [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9._+-]*", query) if t.lower() not in _CVE_FILLER and len(t) >= 2]
        if not toks:
            return []
        kw = " ".join(toks[:2])
        now_utc = datetime.now(timezone.utc)
        start_utc = now_utc - timedelta(days=115)
        params = urllib.parse.urlencode({
            "keywordSearch": kw,
            "pubStartDate": start_utc.strftime("%Y-%m-%dT00:00:00.000"),
            "pubEndDate": now_utc.strftime("%Y-%m-%dT23:59:59.000"),
            "resultsPerPage": "8",
        })
        url = f"https://services.nvd.nist.gov/rest/json/cves/2.0?{params}"
        try:
            self._assert_allowed(internet_cfg, url)
            req = urllib.request.Request(url, headers={"User-Agent": "jelSI/1.3 (local-desktop)"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read(1_500_000).decode("utf-8", errors="ignore"))
            vulns = data.get("vulnerabilities") or []
            if vulns:
                vulns = sorted(vulns, key=lambda v: str((v.get("cve") or {}).get("published", "")), reverse=True)[:6]
                lines = [f"Official NIST NVD CVE Records matching '{kw}' (last 115 days, verified live):"]
                for item in vulns:
                    cve = item.get("cve") or {}
                    cid = str(cve.get("id") or "").strip()
                    pub = str(cve.get("published") or "")[:10]
                    descs = cve.get("descriptions") or []
                    desc = next((str(d.get("value", "")) for d in descs if d.get("lang") == "en"), "")
                    metrics = cve.get("metrics") or {}
                    score = "N/A"
                    for mkey in ("cvssMetricV31", "cvssMetricV40", "cvssMetricV30", "cvssMetricV2"):
                        mlist = metrics.get(mkey) or []
                        if mlist and isinstance(mlist[0], dict):
                            cd = mlist[0].get("cvssData") or {}
                            if cd.get("baseScore") is not None:
                                score = f"{cd['baseScore']} ({cd.get('baseSeverity', '')})"
                                break
                    nvd_url = f"https://nvd.nist.gov/vuln/detail/{cid}"
                    lines.append(f"- **{cid}** (Published {pub}, CVSS: {score}): {desc[:260]} — {nvd_url}")
                return [{
                    "title": f"Official NIST NVD CVE Feed — {kw} ({len(vulns)} recent records)",
                    "url": f"https://nvd.nist.gov/vuln/search/results?query={urllib.parse.quote_plus(kw)}",
                    "snippet": "\n".join(lines)[:2800],
                    "corroboration_status": "official_gov_telemetry",
                }]
        except Exception:
            pass

        # Fast 0.3s fallback: Official GitHub Security Advisories Database (zero API key, live CVE + GHSA + CVSS)
        try:
            gh_pkg = toks[0].lower()
            gh_url = f"https://api.github.com/advisories?affects={urllib.parse.quote_plus(gh_pkg)}&per_page=6"
            self._assert_allowed(internet_cfg, gh_url)
            req = urllib.request.Request(
                gh_url,
                headers={"User-Agent": "jelSI/1.3 (local-desktop)", "Accept": "application/vnd.github+json"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                advs = json.loads(resp.read(1_000_000).decode("utf-8", errors="ignore"))
            if isinstance(advs, list) and advs:
                lines = [f"Official GitHub Security Advisory Database (GHSA / CVE) records affecting '{gh_pkg}' (verified live):"]
                for a in advs[:6]:
                    cve_id = str(a.get("cve_id") or a.get("ghsa_id") or "").strip()
                    ghsa_id = str(a.get("ghsa_id") or "").strip()
                    pub = str(a.get("published_at") or "")[:10]
                    sev = str(a.get("severity") or "unknown").upper()
                    cvss_sc = ((a.get("cvss") or {}).get("score"))
                    cvss_txt = f"{cvss_sc} ({sev})" if cvss_sc is not None else sev
                    summ = str(a.get("summary") or "").strip()[:220]
                    html_u = str(a.get("html_url") or f"https://github.com/advisories/{ghsa_id}")
                    nvd_u = f" | https://nvd.nist.gov/vuln/detail/{cve_id}" if cve_id.startswith("CVE-") else ""
                    lines.append(f"- **{cve_id}** ({ghsa_id}, Published {pub}, CVSS: {cvss_txt}): {summ} — {html_u}{nvd_u}")
                return [{
                    "title": f"Official GitHub Security Advisories (CVE/GHSA) — {gh_pkg} ({len(advs[:6])} recent records)",
                    "url": f"https://github.com/advisories?query={urllib.parse.quote_plus(gh_pkg)}",
                    "snippet": "\n".join(lines)[:2800],
                    "corroboration_status": "official_advisory_db",
                }]
        except Exception:
            pass
        return []

    @staticmethod
    def _distill_search_query(query: str) -> str:
        _ACTION_FILLER = {
            "create", "generate", "make", "build", "draw", "plot", "plotting", "show", "showing",
            "display", "displaying", "visualize", "visualizing", "illustrate", "illustrating",
            "depict", "depicting", "compare", "comparing", "chart", "charting", "graph", "table",
            "report", "pdf", "slide", "slides", "deck", "document", "spreadsheet", "excel",
            "powerpoint", "word", "please", "vs", "versus", "dollar", "amount",
        }
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9._'-]*", query)
        kept = [t for t in tokens if t.lower() not in _STOPWORDS and t.lower() not in _ACTION_FILLER]
        return " ".join(kept[:10]) if len(kept) >= 2 else query.strip()

    @classmethod
    def decompose_queries(cls, query: str) -> list[str]:
        """Decompose compound questions into 1-2 targeted search queries (<0.5ms deterministic)."""
        q = query.strip()
        if not q:
            return []
        # Split explicit comparison or dual-part queries ("compare X vs Y", "X and also Y")
        m_cmp = re.search(r"\bcompare\s+(.{3,50}?)\s+(?:vs\.?|versus|and|to)\s+(.{3,50})", q, re.IGNORECASE)
        if m_cmp:
            q1 = cls._distill_search_query(m_cmp.group(1))
            q2 = cls._distill_search_query(m_cmp.group(2))
            if q1 and q2 and q1.lower() != q2.lower():
                return [cls._distill_search_query(q), f"{q1} vs {q2}"][:2]
        distilled = cls._distill_search_query(q)
        return [distilled] if distilled else [q]

    # --- Tier 2 Optional Pro Search Providers (Brave, Tavily, SearXNG) ---

    def _search_brave_api(self, query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        api_key = str(internet_cfg.get("brave_api_key", "")).strip()
        if not api_key:
            return []
        url = f"https://api.search.brave.com/res/v1/web/search?q={urllib.parse.quote_plus(query)}&count={min(10, limit)}"
        self._assert_allowed(internet_cfg, url)
        status, _, body = self._http_get_text(
            url,
            timeout=10,
            user_agent=_APP_UA,
            headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        )
        if status != 200:
            return []
        data = json.loads(body)
        out: list[dict[str, str]] = []
        for item in (data.get("web", {}).get("results") or [])[:limit]:
            u = str(item.get("url", "")).strip()
            t = str(item.get("title", "")).strip()
            desc = str(item.get("description", "")).strip()
            extra = " ".join(item.get("extra_snippets") or [])[:700]
            if not u or not t:
                continue
            try:
                self._assert_allowed(internet_cfg, u)
            except DomainBlockedError:
                continue
            snip = f"{desc}\n{extra}".strip() if extra else desc
            out.append({"title": t, "url": u, "snippet": snip[:1400]})
        return out

    def _search_tavily_api(self, query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        api_key = str(internet_cfg.get("tavily_api_key", "")).strip()
        if not api_key:
            return []
        url = "https://api.tavily.com/search"
        self._assert_allowed(internet_cfg, url)
        status, data = self._http_post_json(
            url,
            {"api_key": api_key, "query": query, "max_results": min(8, limit), "include_answer": False, "search_depth": "basic"},
            timeout=12,
        )
        if status != 200:
            return []
        out: list[dict[str, str]] = []
        for item in (data.get("results") or [])[:limit]:
            u = str(item.get("url", "")).strip()
            t = str(item.get("title", "")).strip()
            content = str(item.get("content", "")).strip()
            if not u or not t:
                continue
            try:
                self._assert_allowed(internet_cfg, u)
            except DomainBlockedError:
                continue
            out.append({"title": t, "url": u, "snippet": content[:1500]})
        return out

    def _search_searxng(self, query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        base = str(internet_cfg.get("searxng_url", "")).strip().rstrip("/")
        if not base:
            return []
        url = f"{base}/search?q={urllib.parse.quote_plus(query)}&format=json&language=en"
        # Allow local SearXNG explicitly configured by user even if localhost is in default blocked_domains
        if not internet_cfg.get("enabled", False):
            raise InternetDisabledError("Internet access is disabled.")
        status, _, body = self._http_get_text(url, timeout=10, user_agent=_APP_UA)
        if status != 200:
            return []
        data = json.loads(body)
        out: list[dict[str, str]] = []
        for item in (data.get("results") or [])[:limit]:
            u = str(item.get("url", "")).strip()
            t = str(item.get("title", "")).strip()
            snip = str(item.get("content", "")).strip()
            if not u or not t:
                continue
            try:
                self._assert_allowed(internet_cfg, u)
            except DomainBlockedError:
                continue
            out.append({"title": t, "url": u, "snippet": snip[:1200]})
        return out

    # --- Tier 1 Zero-Key Providers (arXiv, StackExchange/GitHub, Google News, Wikipedia, DDG, Bing) ---

    def _search_arxiv(self, query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        q = self._distill_search_query(query)
        url = f"https://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote_plus(q)}&start=0&max_results={min(3, limit)}"
        self._assert_allowed(internet_cfg, url)
        status, _, body = self._http_get_text(url, timeout=10, user_agent=_APP_UA)
        if status != 200 or "<entry>" not in body:
            return []
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(body)
        out: list[dict[str, str]] = []
        for entry in root.findall("atom:entry", ns)[:limit]:
            title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
            summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
            link = (entry.findtext("atom:id", "", ns) or "").strip()
            pub = (entry.findtext("atom:published", "", ns) or "")[:10]
            if title and link:
                out.append({"title": f"{title} (arXiv {pub})", "url": link, "snippet": summary[:1100]})
        return out

    def _search_stackexchange(self, query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        q = self._distill_search_query(query)
        url = (
            f"https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance"
            f"&q={urllib.parse.quote_plus(q)}&accepted=True&site=stackoverflow&pagesize={min(3, limit)}"
        )
        self._assert_allowed(internet_cfg, url)
        status, _, body = self._http_get_text(url, timeout=8, user_agent=_APP_UA)
        if status != 200:
            return []
        data = json.loads(body)
        out: list[dict[str, str]] = []
        for item in (data.get("items") or [])[:limit]:
            title = html.unescape(str(item.get("title", "")).strip())
            link = str(item.get("link", "")).strip()
            tags = ", ".join(item.get("tags") or [])
            score = item.get("score", 0)
            if title and link:
                out.append({
                    "title": f"{title} (StackOverflow, score {score})",
                    "url": link,
                    "snippet": f"Tags: {tags}. Accepted answer available ({item.get('answer_count', 0)} answers).",
                })
        return out

    def _search_bing_rss(self, clean_query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        bing_q = self._distill_search_query(clean_query)
        rss_url = f"https://www.bing.com/search?q={urllib.parse.quote_plus(bing_q)}&format=rss"
        self._assert_allowed(internet_cfg, rss_url)
        status, _, body = self._http_get_text(rss_url, timeout=12)
        if status != 200 or "<item>" not in body:
            return []
        results: list[dict[str, str]] = []
        root = ET.fromstring(body)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            url = (item.findtext("link") or "").strip()
            desc = _strip_html(item.findtext("description") or "")
            pub = (item.findtext("pubDate") or "").strip()
            if not url or not title:
                continue
            try:
                self._assert_allowed(internet_cfg, url)
            except DomainBlockedError:
                continue
            snippet = f"{desc} ({pub})" if pub and pub not in desc else desc
            results.append({"title": title, "url": url, "snippet": snippet})
            if len(results) >= limit:
                break
        return results

    def _search_google_news_rss(self, clean_query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        rss_url = (
            f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(clean_query)}"
            "&hl=en-US&gl=US&ceid=US:en"
        )
        self._assert_allowed(internet_cfg, rss_url)
        status, _, body = self._http_get_text(rss_url, timeout=10)
        if status != 200 or "<item>" not in body:
            return []
        results: list[dict[str, str]] = []
        root = ET.fromstring(body)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            url = (item.findtext("link") or "").strip()
            desc = _strip_html(item.findtext("description") or "")
            pub = (item.findtext("pubDate") or "").strip()
            if not url or not title:
                continue
            try:
                self._assert_allowed(internet_cfg, url)
            except DomainBlockedError:
                continue
            snippet = f"{desc} ({pub})" if pub and pub not in desc else (desc or title)
            results.append({"title": title, "url": url, "snippet": snippet})
            if len(results) >= limit:
                break
        return results

    def _search_duckduckgo_html(self, clean_query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        search_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(clean_query)}"
        self._assert_allowed(internet_cfg, search_url)
        status, _, body = self._http_get_text(search_url, timeout=12)
        if status != 200:
            return []
        results: list[dict[str, str]] = []
        link_pattern = re.compile(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
        snippet_pattern = re.compile(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>', re.IGNORECASE | re.DOTALL)
        links = link_pattern.findall(body)
        snippets = snippet_pattern.findall(body)
        for idx, (href, raw_title) in enumerate(links):
            url = html.unescape(href)
            if "uddg=" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                if "uddg" in qs:
                    url = qs["uddg"][0]
            try:
                self._assert_allowed(internet_cfg, url)
            except DomainBlockedError:
                continue
            title = _strip_html(raw_title)
            snip = _strip_html(snippets[idx][0] or snippets[idx][1]) if idx < len(snippets) else ""
            results.append({"title": title, "url": url, "snippet": snip})
            if len(results) >= limit:
                break
        return results

    def _search_wikipedia(self, clean_query: str, internet_cfg: dict[str, Any], limit: int) -> list[dict[str, str]]:
        q_distilled = self._distill_search_query(clean_query)
        wiki_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
            f"&srlimit={min(3, limit)}&srsearch={urllib.parse.quote_plus(q_distilled)}"
        )
        self._assert_allowed(internet_cfg, wiki_url)
        status, _, raw = self._http_get_text(wiki_url, timeout=10, user_agent=_APP_UA)
        if status != 200:
            return []
        data = json.loads(raw)
        hits = (data.get("query", {}).get("search") or [])[:limit]
        if not hits:
            return []
        titles_param = "|".join(h.get("title", "") for h in hits if h.get("title"))
        extracts_by_title: dict[str, str] = {}
        if titles_param:
            try:
                ext_url = (
                    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1"
                    f"&exchars=1100&format=json&titles={urllib.parse.quote(titles_param)}"
                )
                self._assert_allowed(internet_cfg, ext_url)
                es, _, eraw = self._http_get_text(ext_url, timeout=8, user_agent=_APP_UA)
                if es == 200:
                    pages = json.loads(eraw).get("query", {}).get("pages") or {}
                    for p in pages.values():
                        if p.get("title") and p.get("extract"):
                            extracts_by_title[p["title"]] = str(p["extract"]).strip()[:1150]
            except Exception:
                pass
        out: list[dict[str, str]] = []
        for hit in hits:
            title = hit.get("title", "")
            snip = extracts_by_title.get(title) or _strip_html(hit.get("snippet", ""))
            url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            out.append({"title": f"{title} (Wikipedia)", "url": url, "snippet": snip})
        return out

    def fetch_wikipedia_clean_article(
        self,
        url_or_title: str,
        internet_cfg: dict[str, Any],
        max_chars: int = 5500,
    ) -> str:
        """Fetch clean full-body plain-text Wikipedia article via MediaWiki API (zero HTML/nav chrome)."""
        raw_t = (url_or_title or "").strip()
        if "/wiki/" in raw_t:
            raw_t = urllib.parse.unquote(raw_t.split("/wiki/", 1)[1].split("#", 1)[0].split("?", 1)[0])
        title = raw_t.replace("_", " ").strip()
        if not title:
            return ""
        api_url = (
            "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1"
            f"&exchars={int(max_chars)}&format=json&titles={urllib.parse.quote(title)}"
        )
        self._assert_allowed(internet_cfg, api_url)
        st, _, body = self._http_get_text(api_url, timeout=10, user_agent=_APP_UA)
        if st != 200:
            return ""
        pages = json.loads(body).get("query", {}).get("pages") or {}
        for p in pages.values():
            ext = str(p.get("extract") or "").strip()
            if ext:
                # Strip trailing See also / References boilerplate
                ext = re.split(r"\n==\s*(?:See also|References|External links|Further reading)\s*==", ext, maxsplit=1, flags=re.IGNORECASE)[0]
                return clean_scraped_page_text(ext)[:max_chars]
        return ""

    def search_academic(
        self,
        query: str,
        internet_cfg: dict[str, Any],
        guardrails_cfg: dict[str, Any],
        max_results: int = 6,
    ) -> list[dict[str, str]]:
        """Research-grade multi-source search for .kpkg authoring: arXiv papers + StackExchange + clean Wikipedia (NEVER News RSS)."""
        if not internet_cfg.get("enabled", False):
            raise InternetDisabledError("Internet access is disabled. Switch to Online Mode in Settings to search.")
        verdict = self.guardrails.check_input(query, guardrails_cfg)
        if not verdict.allowed:
            raise ValueError(verdict.reason or "Search query blocked by guardrails.")
        clean_q = self._distill_search_query(verdict.text)
        limit = max(2, min(10, int(max_results)))
        cache_key = f"academic|{clean_q.lower()}|{limit}"
        cached = self.cache.get("search", cache_key)
        if isinstance(cached, list) and cached:
            return cached[:limit]

        def _safe(fn, *args) -> list[dict[str, str]]:
            try:
                return fn(*args)
            except Exception:
                return []

        tasks = [
            (self._search_arxiv, clean_q, internet_cfg, 3),
            (self._search_wikipedia, clean_q, internet_cfg, 2),
            (self._search_stackexchange, clean_q, internet_cfg, 2),
        ]
        with ThreadPoolExecutor(max_workers=3) as pool:
            buckets = [f.result() for f in [pool.submit(_safe, fn, *args) for fn, *args in tasks]]

        arxiv_hits, wiki_hits, se_hits = buckets
        # Enrich Wikipedia hits with full clean technical extract (not just 1-paragraph intro!)
        for wh in wiki_hits[:1]:
            try:
                full_ext = self.fetch_wikipedia_clean_article(wh["url"], internet_cfg, max_chars=4200)
                if len(full_ext) > len(wh.get("snippet", "")) + 200:
                    wh["snippet"] = full_ext
            except Exception:
                pass

        blended = arxiv_hits + se_hits + wiki_hits
        seen: set[str] = set()
        out: list[dict[str, str]] = []
        for h in blended:
            u = h.get("url", "")
            if u and u not in seen:
                seen.add(u)
                out.append(h)
        final = out[:limit]
        if final:
            self.cache.put("search", cache_key, final, ttl_sec=max(600, int(internet_cfg.get("web_cache_ttl_min", 20)) * 120))
        return final

    def search(
        self,
        query: str,
        internet_cfg: dict[str, Any],
        guardrails_cfg: dict[str, Any],
        max_results: int | None = None,
        neural_scorer: Callable[[str, str], float] | None = None,
    ) -> list[dict[str, str]]:
        self._assert_allowed(internet_cfg)
        clean_query, _ = self.guardrails.sanitize_for_external(query, guardrails_cfg)
        limit = int(max_results or internet_cfg.get("max_results", 5))
        ttl_sec = int(internet_cfg.get("web_cache_ttl_min", 20)) * 60

        cached = self.cache.get("search", f"{clean_query.lower()}|{limit}")
        if isinstance(cached, list) and cached:
            return cached[:limit]

        search_deadline = time.time() + 12.0
        results: list[dict[str, str]] = []

        # 1. Live structured weather, marine surf & official NOAA NWS telemetry
        goal = analyze_prompt_goal(clean_query)
        meteo_hits: list[dict[str, str]] = []
        try:
            meteo_hits = self._fetch_open_meteo(clean_query, internet_cfg)
            results.extend(meteo_hits)
        except Exception:
            pass
        if meteo_hits and (not _SURF_RE.search(clean_query) or len(meteo_hits) >= 2):
            self.cache.put("search", f"{clean_query.lower()}|{limit}", results[:limit], ttl_sec=min(ttl_sec, 900))
            return results[:limit]

        # 1B. Live official Federal Reserve Economic Data (FRED) / BLS historical time-series (zero API key)
        try:
            fred_hits = self._fetch_fred_economics(clean_query, internet_cfg)
            if fred_hits:
                results.extend(fred_hits)
                self.cache.put("search", f"{clean_query.lower()}|{limit}", results[:limit], ttl_sec=min(ttl_sec, 1800))
                return results[:limit]
        except Exception:
            pass

        # 1C. Live official NIST NVD CVE records for software vulnerability/advisory queries (zero API key)
        try:
            nvd_hits = self._fetch_nvd_cves(clean_query, internet_cfg)
            if nvd_hits:
                results.extend(nvd_hits)
                self.cache.put("search", f"{clean_query.lower()}|{limit}", results[:limit], ttl_sec=min(ttl_sec, 1800))
                return results[:limit]
        except Exception:
            pass

        # 2. Pro Search Providers first if configured (Tavily -> Brave -> SearXNG)
        queries = self.decompose_queries(clean_query)
        primary_q = queries[0] if queries else clean_query
        pro_hits: list[dict[str, str]] = []
        for pro_fn in (self._search_tavily_api, self._search_brave_api, self._search_searxng):
            try:
                hits = pro_fn(primary_q, internet_cfg, limit)
                if hits:
                    pro_hits.extend(hits)
                    break
            except Exception:
                continue

        # 3. Parallel Zero-Key Multi-Source Search (News RSS + Wikipedia + specialized arXiv / StackOverflow)
        def _safe(fn, *args) -> list[dict[str, str]]:
            try:
                return fn(*args)
            except Exception:
                return []

        if not pro_hits:
            _is_stats_data = bool(re.search(
                r"\b(average|median|historical|by\s+decade|by\s+year|last\s+\d+\s+years|statistics|"
                r"census|bls|gdp|inflation|cpi|cost\s+of\s+living|salary|salaries|income|wages|"
                r"population|housing|chart|graph|data\s+table)\b",
                clean_query,
                re.IGNORECASE,
            ))
            tasks = [
                (self._search_google_news_rss, primary_q, internet_cfg, max(3, limit)),
                (self._search_wikipedia, clean_query, internet_cfg, 2),
            ]
            if _ARXIV_RE.search(clean_query):
                tasks.append((self._search_arxiv, clean_query, internet_cfg, 2))
            elif _CODE_DEV_RE.search(clean_query):
                tasks.append((self._search_stackexchange, clean_query, internet_cfg, 2))
            elif _is_stats_data:
                # News RSS only returns today's headlines — run general web search (DDG with Bing RSS fallback) in parallel!
                def _search_general_web(q_arg: str, ic_arg: dict[str, Any], lim_arg: int) -> list[dict[str, str]]:
                    ddg = _safe(self._search_duckduckgo_html, q_arg, ic_arg, lim_arg)
                    if len(ddg) >= 2:
                        return ddg
                    bing = _safe(self._search_bing_rss, q_arg, ic_arg, lim_arg)
                    return ddg + [b for b in bing if b.get("url") not in {d.get("url") for d in ddg}]
                tasks.append((_search_general_web, primary_q, internet_cfg, max(4, limit)))
            elif len(queries) > 1:
                tasks.append((self._search_google_news_rss, queries[1], internet_cfg, 2))

            with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futs = [pool.submit(_safe, fn, *args) for fn, *args in tasks]
                buckets = [f.result() for f in futs]

            news_hits = buckets[0]
            wiki_hits = buckets[1]
            extra_hits = buckets[2] if len(buckets) > 2 else []
            # Enrich top Wikipedia hit with full body text (beyond 1-paragraph intro) when time budget allows
            if wiki_hits and _is_stats_data and time.time() < (search_deadline - 2.0):
                try:
                    full_wiki = self.fetch_wikipedia_clean_article(wiki_hits[0]["url"], internet_cfg, max_chars=3200)
                    if len(full_wiki) > len(wiki_hits[0].get("snippet", "")) + 200:
                        wiki_hits[0]["snippet"] = full_wiki
                except Exception:
                    pass
            if _is_stats_data:
                blended = extra_hits[:4] + wiki_hits[:2] + news_hits[:1]
            else:
                blended = (extra_hits[:2] + news_hits[:3] + wiki_hits[:2]) if _NEWS_RE.search(clean_query) else (extra_hits[:2] + wiki_hits[:2] + news_hits[:3])
        else:
            blended = pro_hits

        seen_urls = {r["url"] for r in results}
        for hit in blended:
            if hit.get("url") and hit["url"] not in seen_urls:
                results.append(hit)
                seen_urls.add(hit["url"])

        # 4. Fallbacks if primary search yielded nothing (within wall-clock budget)
        if not results and time.time() < search_deadline:
            for fallback_fn in (self._search_duckduckgo_html, self._search_bing_rss):
                if time.time() >= search_deadline:
                    break
                try:
                    fb = fallback_fn(clean_query, internet_cfg, limit)
                    if fb:
                        results.extend(fb)
                        break
                except Exception:
                    continue

        final = results[:limit]

        # Cognitive Gate Stage 2: quarantine off-location / off-entity web results & escalate to location-locked NOAA search
        if goal.goal_type == "location_forecast" and goal.target_location:
            verified_hits, _rejected = filter_sources_by_goal(goal, results)
            if not verified_hits and time.time() < search_deadline:
                loc_q = f'"{goal.target_location}" NOAA marine wave wind forecast'
                try:
                    esc_hits = self._search_duckduckgo_html(loc_q, internet_cfg, limit) or self._search_bing_rss(loc_q, internet_cfg, limit)
                    verified_hits, _ = filter_sources_by_goal(goal, esc_hits)
                except Exception:
                    verified_hits = []
            final = verified_hits[:limit]

        # 5. Deep Hop-2 Readability Scraping + In-Memory Chunk-and-Rerank on direct pages (only if time budget remains)
        hops = int(internet_cfg.get("deep_research_hops", 2))
        if hops >= 2 and time.time() < (search_deadline - 1.5):
            def _enrich(item: dict[str, str]) -> None:
                url = item.get("url", "")
                if not url or "news.google.com/rss/articles" in url or "open-meteo.com" in url or "wikipedia.org" in url:
                    return
                if len(item.get("snippet", "")) >= 950:
                    return
                try:
                    page = self.fetch_url(url, internet_cfg, guardrails_cfg, query_hint=clean_query, neural_scorer=neural_scorer)
                    best_passages = page.get("ranked_excerpt") or page.get("text", "")[:1250]
                    if len(best_passages) >= 160 and not re.search(r"\b(enable javascript|access denied|captcha|robot check)\b", best_passages[:400], re.IGNORECASE):
                        date_tag = f" [Published: {page['published_date']}]" if page.get("published_date") else ""
                        base = item.get("snippet", "").strip()
                        item["snippet"] = (f"{base}{date_tag}\nRelevant page passages:\n{best_passages}" if base else best_passages)[:1650]
                except Exception:
                    pass

            scrape_targets = [
                it for it in final
                if it.get("url")
                and "news.google.com/rss/articles" not in it["url"]
                and "open-meteo.com" not in it["url"]
                and "wikipedia.org" not in it["url"]
            ][:3]
            if scrape_targets:
                with ThreadPoolExecutor(max_workers=len(scrape_targets)) as pool:
                    list(pool.map(_enrich, scrape_targets))

        if final:
            self.cache.put("search", f"{clean_query.lower()}|{limit}", final, ttl_sec=ttl_sec)
        return final

    def fetch_url(
        self,
        url: str,
        internet_cfg: dict[str, Any],
        guardrails_cfg: dict[str, Any],
        query_hint: str = "",
        neural_scorer: Callable[[str, str], float] | None = None,
    ) -> dict[str, Any]:
        self._assert_allowed(internet_cfg, url)
        ttl_sec = max(600, int(internet_cfg.get("web_cache_ttl_min", 20)) * 180)
        cached = self.cache.get("page", url)
        if isinstance(cached, dict) and cached.get("text"):
            out = dict(cached)
            if query_hint:
                out["ranked_excerpt"] = rank_page_passages(out["text"], query_hint, max_chars=1400, neural_scorer=neural_scorer)
            return out

        _, ctype, raw = self._http_get_text(url, timeout=16)
        max_chars = int(internet_cfg.get("max_page_chars", 12000))
        published_date = ""
        used_js_render = False

        if "html" in ctype.lower():
            extracted = extract_clean_page(raw, url=url)
            title = extracted["title"] or url
            text = extracted["text"]
            published_date = extracted.get("published_date", "")

            # Auto JS-rendered SPA fallback via bundled PySide6 QtWebEngine when static HTML is empty/SPA-gated
            if bool(internet_cfg.get("js_scrape_enabled", True)) and (len(text) < 280 or _SPA_HINT_RE.search(raw[:4000])):
                rendered_html = self._render_js_page_offscreen(url)
                if rendered_html:
                    js_ext = extract_clean_page(rendered_html, url=url)
                    if len(js_ext["text"]) > len(text) + 120:
                        text = js_ext["text"]
                        title = js_ext["title"] or title
                        published_date = js_ext.get("published_date") or published_date
                        used_js_render = True
            text = text[:max_chars]
        else:
            title = url
            text = raw[:max_chars]

        result: dict[str, Any] = {
            "url": url,
            "title": title,
            "content_type": ctype,
            "published_date": published_date,
            "used_js_render": used_js_render,
            "text": text,
        }
        if text:
            self.cache.put("page", url, result, ttl_sec=ttl_sec)
        if query_hint:
            result["ranked_excerpt"] = rank_page_passages(text, query_hint, max_chars=1400, neural_scorer=neural_scorer)
        return result
