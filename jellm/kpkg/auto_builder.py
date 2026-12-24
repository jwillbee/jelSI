"""Autonomous Knowledge Pack (.kpkg) Builder, Live-Chat Appender, Deepener & Chapter Inspector.

Enables jelSI to build genuinely useful, graduate/practitioner-grade .kpkg packs that measurably
improve RAG retrieval, neural reranking, and jelNet-v2 LoRA performance:
1. Strips meta-degree wrapper words ("PhD level", "curriculum") from search queries while raising rigor
2. Plans concrete technical subfields (banning fluff chapters like "History of X" or "What is a PhD")
3. Filters out low-signal noise (Google News RSS, generic degree pages) and fetches full authoritative text
4. Authors dense, structured reference chapters (Formal Definitions/Equations, Algorithms/Code,
   Tradeoffs/Failure Modes, Worked Expert Q&A) with an automatic Rigor Gate + Deepening Pass
5. Extracts structured Q&A pairs for progressive continual learning & realistic mastery exams
6. Supports iterative deepening (`deepen_kpkg`) and clean technical web refreshes
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..core.web_gateway import clean_scraped_page_text
from ..ml.grounding import extract_text_from_bytes
from ..paths import KPKG_DIR
from .package import compile_kpkg, verify_kpkg

_SKILL_INTENT_PATTERNS = [
    re.compile(
        r"\b(?:become|turn\s+yourself\s+into|make\s+yourself)\s+(?:a\s+|an\s+)?(?:world[- ]class\s+|top[- ]tier\s+|senior\s+|true\s+)?"
        r"(?:expert|specialist|master|authority|pro)\s+(?:in|at|on)\s+(.{3,90})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:build|create|make|generate|compile)\s+(?:a\s+|an\s+|me\s+a\s+)?(?:new\s+)?(?:\.kpkg|knowledge\s+pack|skill\s+pack|kpkg)\s+"
        r"(?:about|on|for|covering)\s+(.{3,90})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:learn\s+everything\s+(?:about|on)|master\s+the\s+topic\s+of|study\s+and\s+memorize)\s+(.{3,90})",
        re.IGNORECASE,
    ),
]

_READABLE_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".yaml", ".yml", ".toml",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".lua", ".luau", ".rs", ".go", ".java", ".c", ".cpp",
    ".h", ".cs", ".rb", ".php", ".sh", ".ps1", ".sql", ".html", ".htm", ".xml",
    ".pdf", ".docx", ".pptx", ".xlsx",
}

_LOW_SIGNAL_URL_PATTERNS = (
    "news.google.com/rss",
    "news.google.com/articles",
    "/wiki/doctor_of_philosophy",
    "/wiki/curriculum",
    "/wiki/master%27s_degree",
    "/wiki/bachelor%27s_degree",
    "/wiki/academic_degree",
    "/wiki/higher_education",
    "/wiki/university",
    "/wiki/graduate_school",
    "/wiki/postgraduate_education",
)

_FLUFF_TITLE_RE = re.compile(
    r"\b(history\s+of|current\s+trends|future\s+projections?|research\s+methodology|"
    r"academic\s+writing|introduction\s+to\s+.+\s+as\s+a\s+discipline|what\s+is\s+a\s+phd|"
    r"career\s+paths?|overview\s+and\s+history)\b",
    re.IGNORECASE,
)

_META_FILLER_LINE_RE = re.compile(
    r"^\s*\*?\s*(?:Author|Date|Last\s+Updated|Prepared\s+by)\s*:\s*.*$",
    re.IGNORECASE | re.MULTILINE,
)

_QA_PAIR_RE = re.compile(
    r"(?:\*\*Q(?:uestion)?\s*\d*:\*\*|###\s*Q(?:uestion)?\s*\d*:|Q\d*:)\s*(.+?)\n+"
    r"(?:\*\*A(?:nswer)?\s*\d*:\*\*|A\d*:)\s*(.+?)(?=\n+(?:\*\*Q(?:uestion)?\s*\d*:\*\*|###\s*Q(?:uestion)?\s*\d*:|Q\d*:|##\s)|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def slugify_pack_id(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (slug[:48].strip("-") or "custom-knowledge-pack")


def normalize_topic_and_rigor(topic: str, depth: str = "standard") -> dict[str, Any]:
    """Separate core technical subject from meta-degree wrapper words ('PhD level', 'curriculum') and detect rigor."""
    raw = (topic or "").strip()
    low = raw.lower()
    wants_mastery = bool(
        depth == "mastery"
        or re.search(r"\b(grandmaster|principal[- ]architect|complete\s+mastery|exhaustive|world[- ]class)\b", low)
    )
    wants_graduate = bool(
        wants_mastery
        or depth == "deep"
        or re.search(r"\b(ph\.?d\.?|doctoral|graduate|postdoc|mastery|research[- ]grade|expert|advanced|deep)\b", low)
    )
    # Strip meta-degree wrapper phrases ONLY for search queries & subfield planning (keep user's pack name clean)
    core = re.sub(
        r"\b(ph\.?d\.?[- ]?level|ph\.?d\.?|doctoral|graduate[- ]level|master'?s[- ]level|grandmaster|"
        r"curriculum|syllabus|course|study\s+guide|including\s+cutting[- ]edge(\s+theory)?|"
        r"cutting[- ]edge(\s+theory)?|and\s+future\s+projections?|complete\s+guide\s+to|"
        r"become\s+an?\s+expert\s+in|comprehensive|mastery)\b",
        " ",
        raw,
        flags=re.IGNORECASE,
    )
    core = re.sub(r"[\s,;:–—-]+", " ", core).strip(" .,:;-")
    if len(core) < 3:
        core = raw
    rigor_val = "mastery" if wants_mastery else ("graduate" if wants_graduate else "practitioner")
    eff_depth = "mastery" if depth == "mastery" else ("deep" if depth == "deep" else "standard")
    return {
        "raw_topic": raw,
        "core_subject": core,
        "rigor": rigor_val,
        "effective_depth": eff_depth,
    }


def extract_qa_pairs(text: str) -> list[dict[str, str]]:
    """Extract structured worked expert Q&A pairs from a chapter for progressive training & mastery evals."""
    pairs: list[dict[str, str]] = []
    for m in _QA_PAIR_RE.finditer(text or ""):
        q = re.sub(r"\s+", " ", m.group(1)).strip()
        a = m.group(2).strip()
        if len(q) >= 12 and len(a) >= 40:
            pairs.append({"question": q[:280], "answer": a[:1600]})
    return pairs


_SCRAPE_POLLUTION_RE = re.compile(
    r"(?:Jump to content|From Wikipedia,\s*the free encyclopedia|Hidden categories\s*:|"
    r"Articles with short description|Short description is different from Wikidata|"
    r"\[Primary Authoritative Source Extract\]|\[Structured Metadata\]|\[\s*edit\s*\]|"
    r"^\s*Add topic\s*$|news\.google\.com/rss|/wiki/Doctor_of_Philosophy|"
    r"USU Sets New Goals|cohort model for underrepresented PhD)",
    re.IGNORECASE | re.MULTILINE,
)


_OFFICIAL_DOC_DOMAINS = (
    "learn.microsoft.com",
    "docs.python.org",
    "developer.mozilla.org",
    "rfc-editor.org",
    "datatracker.ietf.org",
    "attack.mitre.org",
    "sigmahq.io",
    "yara.readthedocs.io",
    "csrc.nist.gov",
    "nvlpubs.nist.gov",
    "kubernetes.io",
    "docs.docker.com",
    "developer.hashicorp.com",
    "postgresql.org",
    "sqlite.org",
    "doc.rust-lang.org",
    "rust-lang.org",
    "go.dev",
    "pkg.go.dev",
    "docs.aws.amazon.com",
    "cloud.google.com",
    "github.com",
    "raw.githubusercontent.com",
    "kernel.org",
    "arxiv.org",
    "stanford.edu",
    "mit.edu",
    "berkeley.edu",
    "acm.org",
    "ieee.org",
    "wikipedia.org",
)

_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


def validate_chapter_code_blocks(text: str) -> dict[str, Any]:
    """Validate fenced code blocks (Python, JSON, YAML, SQL, KQL, Regex) in a chapter before compiling."""
    checked = 0
    passed = 0
    errors: list[dict[str, str]] = []
    for m in _CODE_FENCE_RE.finditer(text or ""):
        lang = (m.group(1) or "").strip().lower()
        code = (m.group(2) or "").strip()
        if len(code) < 8:
            continue
        if lang in ("python", "py", "python3"):
            checked += 1
            try:
                ast.parse(code)
                passed += 1
            except SyntaxError as exc:
                errors.append({"lang": lang, "error": f"Python syntax error line {exc.lineno}: {exc.msg}", "snippet": code[:160]})
        elif lang == "json":
            checked += 1
            try:
                json.loads(code)
                passed += 1
            except Exception as exc:
                errors.append({"lang": lang, "error": f"Invalid JSON: {exc}", "snippet": code[:160]})
        elif lang in ("yaml", "yml"):
            try:
                import yaml  # type: ignore
                checked += 1
                yaml.safe_load(code)
                passed += 1
            except ImportError:
                pass
            except Exception as exc:
                errors.append({"lang": lang, "error": f"Invalid YAML: {exc}", "snippet": code[:160]})
        elif lang in ("kql", "kusto"):
            checked += 1
            # Validate KQL structural sanity: balanced quotes/parens, no accidental SQL SELECT * FROM
            low_c = code.lower()
            if re.search(r"^\s*select\s+.+\s+from\s+", low_c, re.MULTILINE):
                errors.append({"lang": "kql", "error": "KQL block contains SQL 'SELECT ... FROM' syntax", "snippet": code[:160]})
            elif code.count("(") != code.count(")"):
                errors.append({"lang": "kql", "error": "Unbalanced parentheses in KQL query", "snippet": code[:160]})
            else:
                passed += 1
        elif lang in ("regex", "regexp"):
            checked += 1
            first_ln = code.splitlines()[0].strip()
            try:
                re.compile(first_ln)
                passed += 1
            except re.error as exc:
                errors.append({"lang": "regex", "error": f"Invalid regex: {exc}", "snippet": first_ln[:120]})
    return {
        "checked": checked,
        "passed": passed,
        "failed": len(errors),
        "errors": errors,
        "ok": len(errors) == 0,
    }


def _repair_broken_code_blocks(core: Any, chapter_text: str, validation: dict[str, Any]) -> str:
    """Fast 1-shot syntax repair for any code blocks that failed build-time validation."""
    if validation.get("ok") or not getattr(core, "engine", None) or not core.engine.is_running():
        return chapter_text
    err_lines = "\n".join(
        f"- [{e['lang']}] {e['error']} (snippet: {e['snippet']!r})"
        for e in validation.get("errors", [])[:4]
    )
    model_l = (core.engine.status().get("active_model") or "").lower()
    no_think = "\n/no_think" if ("qwen3" in model_l or "qwen-3" in model_l) else ""
    prompt = (
        "Fix ONLY the syntax errors in the fenced code blocks below. "
        "Keep all headings, tables, explanations, and **Q:**/**A:** pairs intact.\n"
        f"Detected syntax errors:\n{err_lines}\n\n"
        f"Chapter to repair:\n{chapter_text[:7500]}{no_think}"
    )
    repaired, err = _call_llm_safe(
        core,
        [
            {"role": "system", "content": "You are a strict syntax repair tool. Output the corrected Markdown chapter only."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=min(2400, max(1200, len(chapter_text) // 3)),
        temperature=0.1,
    )
    if not err and repaired and len(repaired) >= int(len(chapter_text) * 0.65):
        recheck = validate_chapter_code_blocks(repaired)
        if recheck["failed"] < validation["failed"]:
            return repaired
    return chapter_text


def _extract_verbatim_reference_blocks(raw_extract: str, max_chars: int = 2400) -> str:
    """Extract high-signal verbatim syntax tables, code snippets, and operator lines from official docs."""
    if not raw_extract:
        return ""
    kept: list[str] = []
    total = 0
    for block in re.split(r"\n{2,}", raw_extract):
        b = block.strip()
        if len(b) < 35:
            continue
        is_high_signal = (
            "```" in b
            or ("|" in b and b.count("|") >= 3)
            or bool(re.search(r"(?:\|\s*(?:where|summarize|project|extend|join|mv-expand|make-series|parse|distinct|top|sort|order|union|render)\b|\bdef\s+\w+|\bclass\s+\w+|\bSELECT\b|--[a-z0-9-]+|\bSyntax\b|\bParameters\b|\bReturns\b)", b, re.IGNORECASE))
        )
        if is_high_signal:
            if total + len(b) + 2 > max_chars:
                break
            kept.append(b)
            total += len(b) + 2
    return "\n\n".join(kept)


def _harvest_seed_urls(
    core: Any,
    seed_urls: list[str],
    core_subject: str,
    inet_cfg: dict[str, Any],
    guard_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Directly ingest authoritative seed URLs / GitHub raw docs into verbatim primary-source chapters."""
    docs: list[dict[str, Any]] = []
    if not seed_urls or not hasattr(core.web, "fetch_url"):
        return docs
    for raw_u in seed_urls[:12]:
        u = str(raw_u or "").strip()
        if not u.startswith(("http://", "https://")):
            continue
        # Auto-convert GitHub blob URLs to raw.githubusercontent.com for clean Markdown/code ingestion
        if "github.com/" in u and "/blob/" in u:
            u = u.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
        try:
            page = core.web.fetch_url(u, inet_cfg, guard_cfg, query_hint=core_subject)
            body = clean_scraped_page_text(page.get("text") or page.get("ranked_excerpt") or "")
            if len(body) >= 120:
                title = str(page.get("title") or u.rsplit("/", 1)[-1] or "Primary Source").strip()[:100]
                docs.append({
                    "title": f"Primary Reference: {title}",
                    "source": f"seed-url:{u}",
                    "text": f"# {title}\n\nSource: {u}\n\n{body[:18000]}",
                })
        except Exception:
            continue
    return docs


def assess_chapter_rigor(text: str, key_concepts: list[str] | None = None) -> dict[str, Any]:
    """Honest chapter quality scorer (0..100). Validates code syntax & rejects scrape pollution/fluff."""
    s = (text or "").strip()
    score = 0
    reasons: list[str] = []

    # 0. Hard Scrape-Pollution Check (raw Wikipedia nav chrome, RSS clickbait, cut-off fragments)
    pollution_hits = _SCRAPE_POLLUTION_RE.findall(s)
    polluted = len(pollution_hits) > 0
    if polluted:
        reasons.append(f"raw web scrape / nav-chrome pollution ({pollution_hits[0][:40]})")

    # 1. Substantive length (0..20)
    n_chars = len(s)
    if n_chars >= 3000:
        score += 20
    elif n_chars >= 1800:
        score += 14
    elif n_chars >= 1000:
        score += 8
    else:
        reasons.append("too short for dense expert reference")

    # 2. Formalism / Math / Complexity / Quantitative or Exact Syntax rigor (0..25)
    has_complexity_or_math = bool(
        re.search(
            r"(?:O\([^)]+\)|Theta\(|Omega\(|\\frac|\\sum|\\forall|\\exists|<=|>=|\btheorem\b|\binvariant\b|\bproof\b|\bcomplexity\b|\bequation\b|\bquantifier\b|\|\s*(?:where|summarize|project|extend|join|mv-expand)\b|\b(?:syntax|operator|parameter|schema|specification)\b)",
            s,
            re.IGNORECASE,
        )
    )
    if has_complexity_or_math:
        score += 25
    else:
        reasons.append("missing formal definitions, exact syntax, or quantitative bounds")

    # 3. Concrete code / pseudocode / protocols / structured tables (0..25)
    has_concrete = bool(
        "```" in s
        or re.search(r"^\s*\|.+\|.+\|\s*$", s, re.MULTILINE)
        or re.search(r"\b(algorithm|pseudocode|protocol|state\s+machine|def\s+\w+|class\s+\w+)\b", s, re.IGNORECASE)
    )
    if has_concrete:
        score += 25
    else:
        reasons.append("missing concrete algorithms, code, or structured tradeoff tables")

    # 4. Worked Q&A + Concept coverage (0..30)
    qa = extract_qa_pairs(s)
    if len(qa) >= 2:
        score += 20
    elif len(qa) == 1:
        score += 10
    else:
        reasons.append("missing worked expert Q&A examples")

    if key_concepts:
        low_s = s.lower()
        hits = sum(1 for kc in key_concepts if kc.lower() in low_s)
        cov = hits / max(1, len(key_concepts))
        score += int(round(cov * 10))
        if cov < 0.4:
            reasons.append("low coverage of planned technical concepts")
    else:
        score += 10

    # 5. Executable code/syntax validation penalty
    code_val = validate_chapter_code_blocks(s)
    if code_val["failed"] > 0:
        score = max(0, score - min(24, code_val["failed"] * 12))
        reasons.append(f"{code_val['failed']} code block(s) failed syntax validation")

    # Penalty for generic textbook/degree meta-filler
    filler_hits = len(
        re.findall(
            r"(?:represents\s+the\s+highest\s+level\s+of\s+academic|is\s+a\s+multidisciplinary\s+field|"
            r"narrative\s+of\s+human\s+ingenuity|JELLM\s+Knowledge\s+Pack\s+Author|"
            r"at\s+a\s+pivotal\s+juncture|in\s+today'?s\s+rapidly\s+evolving)",
            s,
            re.IGNORECASE,
        )
    )
    score = max(0, min(100, score - filler_hits * 18))
    if filler_hits:
        reasons.append("contains generic encyclopedia meta-filler")

    if polluted:
        score = min(score, 15)

    needs_rewrite = polluted or score < 55 or len(qa) == 0
    return {
        "score": score,
        "char_count": n_chars,
        "qa_count": len(qa),
        "code_checked": code_val["checked"],
        "code_passed": code_val["passed"],
        "code_failed": code_val["failed"],
        "polluted": polluted,
        "needs_rewrite": needs_rewrite,
        "reasons": reasons,
    }


def _clean_chapter_boilerplate(text: str) -> str:
    cleaned = _META_FILLER_LINE_RE.sub("", text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _filter_authoritative_hits(
    hits: list[dict[str, str]],
    core_subject: str,
    focus_terms: list[str] | None = None,
) -> list[dict[str, str]]:
    """Reject Google News RSS blurbs, generic degree Wikipedia articles, and off-topic clickbait."""
    subj_tokens = {w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", f"{core_subject} {' '.join(focus_terms or [])}")}
    stop = {"the", "and", "for", "with", "from", "level", "phd", "curriculum", "guide", "modern", "advanced", "theory"}
    tech_tokens = subj_tokens - stop

    ranked: list[tuple[float, dict[str, str]]] = []
    seen_urls: set[str] = set()
    for h in hits or []:
        url = str(h.get("url") or "").strip()
        url_l = url.lower()
        if not url or url_l in seen_urls:
            continue
        if any(bad in url_l for bad in _LOW_SIGNAL_URL_PATTERNS):
            continue
        title = str(h.get("title") or "").strip()
        snip = str(h.get("snippet") or "").strip()
        blob_l = f"{title} {snip}".lower()
        if re.search(r"\b(underrepresented\s+phd|cohort\s+model|admissions|tuition|apply\s+now|university\s+sets\s+new\s+goals)\b", blob_l):
            continue
        overlap = sum(1 for tok in tech_tokens if tok in blob_l) if tech_tokens else 1
        if tech_tokens and overlap == 0:
            continue
        # Boost authoritative technical, standards & academic domains
        bonus = 0.0
        if any(dom in url_l for dom in _OFFICIAL_DOC_DOMAINS):
            bonus += 3.5
        if any(dom in url_l for dom in ("learn.microsoft.com", "docs.python.org", "rfc-editor.org", "attack.mitre.org", "csrc.nist.gov", "postgresql.org", "kubernetes.io", "developer.mozilla.org")):
            bonus += 1.5
        seen_urls.add(url_l)
        ranked.append((float(overlap) + bonus, h))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return [h for _, h in ranked]


def detect_skill_pack_intent(prompt: str) -> dict[str, Any] | None:
    """Fast <0.2ms detector for chat prompts asking jelSI to master a topic or build a .kpkg."""
    p = (prompt or "").strip()
    if len(p) < 10 or len(p) > 400:
        return None
    for rx in _SKILL_INTENT_PATTERNS:
        m = rx.search(p)
        if m:
            raw_topic = m.group(1).strip()
            raw_topic = re.sub(r"[.!?,;:\s]+$", "", raw_topic)
            raw_topic = re.sub(r"\s+(?:please|thanks|for me|right now)$", "", raw_topic, flags=re.IGNORECASE).strip()
            if len(raw_topic) >= 3:
                pack_name = raw_topic[0].upper() + raw_topic[1:] if raw_topic else "Custom Expertise"
                return {
                    "topic": raw_topic,
                    "pack_name": pack_name[:72],
                    "package_id": slugify_pack_id(raw_topic),
                }
    return None


def read_kpkg_chapters(kpkg_path: Path) -> dict[str, Any]:
    """Read manifest, grouped chapters, quality metrics, Q&A count, and sanity checks from a .kpkg cleanly."""
    verified = verify_kpkg(kpkg_path)
    manifest = verified["manifest"]
    chapters: list[dict[str, Any]] = []
    sanity_checks: list[dict[str, Any]] = []

    with zipfile.ZipFile(kpkg_path, "r") as zf:
        names = set(zf.namelist())
        if "knowledge/store.sqlite" in names:
            fd, tmp_name = tempfile.mkstemp(prefix="jellm_inspect_", suffix=".sqlite")
            tmp_db = Path(tmp_name)
            try:
                os.close(fd)
                tmp_db.write_bytes(zf.read("knowledge/store.sqlite"))
                conn = sqlite3.connect(str(tmp_db))
                try:
                    from ..core.memory_tier import decompress_chunk_text

                    try:
                        raw_rows = conn.execute("SELECT title, source, content, content_z FROM chunks ORDER BY id ASC").fetchall()
                        rows = [(r[0], r[1], decompress_chunk_text(r[3]) if r[3] else r[2]) for r in raw_rows]
                    except sqlite3.OperationalError:
                        rows = conn.execute("SELECT title, source, content FROM chunks ORDER BY id ASC").fetchall()
                finally:
                    conn.close()
            finally:
                tmp_db.unlink(missing_ok=True)

            grouped: dict[tuple[str, str], list[str]] = {}
            order: list[tuple[str, str]] = []
            for title, source, content in rows:
                t = str(title or "Untitled")
                s = str(source or "kpkg")
                body = re.sub(r"^\[Context:[^\]]+\]\s*", "", str(content or "")).strip()
                key = (t, s)
                if key not in grouped:
                    grouped[key] = []
                    order.append(key)
                if body:
                    grouped[key].append(body)

            for t, s in order:
                joined = "\n\n".join(grouped[(t, s)])
                rigor = assess_chapter_rigor(joined)
                chapters.append({
                    "title": t,
                    "source": s,
                    "text": joined,
                    "char_count": len(joined),
                    "qa_count": rigor["qa_count"],
                    "rigor_score": rigor["score"],
                })

        if "eval/sanity_checks.json" in names:
            try:
                raw_eval = json.loads(zf.read("eval/sanity_checks.json").decode("utf-8"))
                if isinstance(raw_eval, dict) and isinstance(raw_eval.get("checks"), list):
                    sanity_checks = raw_eval["checks"]
                elif isinstance(raw_eval, list):
                    sanity_checks = raw_eval
            except Exception:
                pass

    avg_rigor = round(sum(c["rigor_score"] for c in chapters) / max(1, len(chapters))) if chapters else 0
    total_qa = sum(c["qa_count"] for c in chapters)
    return {
        "filename": kpkg_path.name,
        "package_id": manifest.get("package_id", kpkg_path.stem),
        "name": manifest.get("name", kpkg_path.stem),
        "description": manifest.get("description", ""),
        "domain": manifest.get("domain", "general"),
        "privacy": manifest.get("privacy", "shareable"),
        "trigger_keywords": list(manifest.get("routing", {}).get("trigger_keywords", [])),
        "chapters": chapters,
        "sanity_checks": sanity_checks,
        "chunk_count": int(manifest.get("components", {}).get("rag", {}).get("chunk_count", 0)),
        "avg_rigor_score": avg_rigor,
        "qa_count": total_qa,
    }


def suggest_target_kpkgs(core: Any, prompt: str, answer: str = "") -> list[dict[str, Any]]:
    """Rank existing .kpkg packs by relevance to a chat turn so 'Save to Pack' suggests the best match."""
    query = f"{prompt} {answer[:300]}".strip()
    packs = [p for p in core.kpkg.list_packages() if not p.get("error")]
    if not packs:
        return []

    route = core.kpkg.route_and_retrieve(query, top_k=4, min_route_score=0.01)
    score_map = {m["package_id"]: float(m.get("score", 0.0)) for m in route.get("matched_packages", [])}

    q_words = {w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", query)}
    ranked: list[dict[str, Any]] = []
    for p in packs:
        pid = p.get("package_id", "")
        base = score_map.get(pid, 0.0)
        meta_words = {
            w.lower()
            for w in re.findall(
                r"[a-zA-Z0-9]{3,}",
                f"{p.get('name', '')} {p.get('domain', '')} {p.get('description', '')} {' '.join(p.get('trigger_keywords') or [])}",
            )
        }
        overlap = len(q_words & meta_words) / max(1, min(6, len(q_words)))
        combined = round(min(1.0, base * 0.7 + overlap * 0.5), 3)
        ranked.append({
            "filename": p["filename"],
            "package_id": pid,
            "name": p.get("name", pid),
            "domain": p.get("domain", "general"),
            "score": combined,
            "mounted": bool(p.get("mounted")),
        })
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked


def _extract_keywords(text: str, extra: list[str] | None = None, limit: int = 18) -> list[str]:
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "your", "into", "about", "what", "when",
        "where", "which", "how", "why", "are", "was", "were", "have", "has", "been", "will", "can",
        "not", "but", "use", "using", "used", "more", "most", "some", "also", "than", "then", "them",
        "their", "there", "these", "those", "only", "just", "very", "such", "each", "other", "over",
        "author", "date", "chapter", "section", "curriculum", "level", "phd", "including", "reimagined",
    }
    counts: dict[str, int] = {}
    for tok in re.findall(r"[a-zA-Z][a-zA-Z0-9._+-]{2,}", text or ""):
        low = tok.lower().strip("._-")
        if len(low) >= 3 and low not in stop:
            counts[low] = counts.get(low, 0) + 1
    out: list[str] = []
    for item in (extra or []):
        k = item.strip().lower()
        if k and k not in stop and k not in out:
            out.append(k)
    for k, _ in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        if k not in out:
            out.append(k)
        if len(out) >= limit:
            break
    return out[:limit]


def append_to_kpkg(
    core: Any,
    *,
    title: str,
    content: str,
    source: str = "chat",
    target_filename: str = "",
    create_new_name: str = "",
    domain: str = "general",
    extra_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Append a conversation answer / web finding into an existing .kpkg OR compile a new .kpkg, then mount & train."""
    clean_title = (title or "Saved Chat Knowledge").strip()[:120]
    clean_body = (content or "").strip()
    if len(clean_body) < 20:
        raise ValueError("Knowledge content must be at least 20 characters.")

    kpkg_dir = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR))
    kpkg_dir.mkdir(parents=True, exist_ok=True)
    if target_filename and not create_new_name:
        safe_fn = Path(target_filename).name
        target_path = kpkg_dir / safe_fn
        if not target_path.exists():
            raise ValueError(f"Knowledge Pack '{safe_fn}' not found.")

        existing = read_kpkg_chapters(target_path)
        docs = [{"title": c["title"], "source": c["source"], "text": c["text"]} for c in existing["chapters"]]
        norm_new = re.sub(r"\s+", " ", clean_body.lower())[:300]
        already = any(re.sub(r"\s+", " ", d["text"].lower())[:300] == norm_new for d in docs)
        if not already:
            docs.append({"title": clean_title, "source": source or "chat", "text": clean_body})

        kws = _extract_keywords(f"{clean_title} {clean_body[:600]}", extra=existing["trigger_keywords"] + (extra_keywords or []), limit=24)
        pid = existing["package_id"]
        name = existing["name"]
        desc = existing["description"]
        dom = existing["domain"]
        priv = existing["privacy"]
        checks = existing["sanity_checks"]
    else:
        name = (create_new_name or clean_title).strip()[:72]
        pid = slugify_pack_id(name)
        target_path = kpkg_dir / f"{pid}.kpkg"
        docs = [{"title": clean_title, "source": source or "chat", "text": clean_body}]
        kws = _extract_keywords(f"{name} {clean_title} {clean_body[:800]}", extra=extra_keywords or [name.lower()], limit=20)
        desc = f"Personal Knowledge Pack created from jelSI chat on {datetime.now().strftime('%Y-%m-%d')}."
        dom = (domain or "general").strip().lower()
        priv = "shareable"
        checks = []

    core.kpkg.unmount(pid)

    tmp_out = target_path.parent / f".tmp_{pid}_{os.getpid()}.kpkg"
    try:
        compile_kpkg(
            output_path=tmp_out,
            package_id=pid,
            name=name,
            description=desc,
            identity=core.identity,
            documents=docs,
            trigger_keywords=kws,
            sanity_checks=checks or None,
            domain=dom,
            privacy=priv,
        )
        tmp_out.replace(target_path)
    finally:
        tmp_out.unlink(missing_ok=True)

    train_res = core.apply_kpkg_training(target_path, force=True)
    return {
        "filename": target_path.name,
        "package_id": pid,
        "name": name,
        "chapter_count": len(docs),
        "added_title": clean_title,
        "trained": True,
        "training": train_res,
    }


def _domain_fallback_chapters(core_subject: str, n_chapters: int) -> list[dict[str, Any]]:
    """High-rigor domain-aware fallback curriculum (never meta-fluff like 'History of X' or 'What is a PhD')."""
    low = core_subject.lower()
    if any(k in low for k in ("computer science", "cs ", "computing", "algorithms and systems")):
        pool = [
            ("Computability, Complexity Theory & NP-Completeness",
             ["Turing machines", "Cook-Levin theorem", "P vs NP", "PSPACE", "Rice's theorem", "PCP theorem", "fine-grained complexity"],
             "Formal reductions, time/space hierarchy theorems, randomized classes (BPP/RP), approximation hardness, and undecidability proofs",
             ["Cook-Levin theorem NP-completeness reduction proof", "computational complexity hierarchy PSPACE BPP PCP theorem"]),
            ("Advanced Algorithms, Amortized Analysis & Randomized Data Structures",
             ["master theorem", "potential method", "dynamic programming", "max-flow min-cut", "FFT", "skip lists", "bloom filters", "treaps"],
             "Rigorous amortized bounds, network flow (Dinic/Edmonds-Karp), spectral graph algorithms, streaming/sketching (Count-Min, HyperLogLog), and LP duality",
             ["Dinic max-flow algorithm complexity proof", "amortized analysis potential method splay tree fibonacci heap"]),
            ("Formal Semantics, Type Systems & Programming Language Theory",
             ["lambda calculus", "Hindley-Milner", "System F", "dependent types", "Curry-Howard", "operational semantics", "linear types"],
             "Small-step/big-step semantics, soundness (progress & preservation), Hindley-Milner W inference, algebraic effects, ownership/borrow checking",
             ["Hindley-Milner type inference algorithm W soundness", "operational semantics progress preservation Curry-Howard"]),
            ("Compilers, SSA Intermediate Representations & Runtime Optimization",
             ["SSA form", "dominance frontiers", "register allocation", "graph coloring", "escape analysis", "LLVM IR", "garbage collection"],
             "CFG construction, Cytron SSA conversion, loop-invariant code motion, Chaitin-Briggs register allocation, generational/concurrent GC barriers",
             ["Static Single Assignment dominance frontier algorithm", "Chaitin register allocation graph coloring compiler optimization"]),
            ("Operating Systems, Virtual Memory & Lock-Free Concurrency",
             ["page tables", "TLB", "CAS", "memory ordering", "acquire-release", "RCU", "epoll", "io_uring", "futex"],
             "Multi-level paging & TLB shootdowns, C++11/hardware memory models (TSO vs ARM relaxed), Michael-Scott lock-free queues, ABA problem, scheduler fairness",
             ["CPU memory ordering TSO ARM acquire release barrier", "lock-free queue Michael Scott CAS ABA hazard pointers"]),
            ("Distributed Systems, Consensus & Fault Tolerance",
             ["FLP impossibility", "CAP theorem", "Lamport clocks", "vector clocks", "Paxos", "Raft", "PBFT", "linearizability", "CRDTs"],
             "Asynchronous consensus bounds, Raft/Multi-Paxos safety invariants, Byzantine quorums (3f+1), consistency hierarchy (linearizable vs causal vs eventual)",
             ["Raft consensus safety proof leader completeness log matching", "FLP impossibility Lamport vector clocks PBFT quorum"]),
            ("Database Internals, Storage Engines & Transaction Isolation",
             ["B+ tree", "LSM tree", "WAL", "ARIES recovery", "MVCC", "SSI", "2PL", "write skew", "columnar storage"],
             "Page layout & buffer pool pinning, LSM compaction amplification (size-tiered vs leveled), ARIES physiological undo/redo, snapshot isolation anomalies & SSI",
             ["ARIES database recovery protocol WAL analysis redo undo", "MVCC serializable snapshot isolation write skew LSM tree"]),
            ("Modern Cryptography, Lattice Schemes & Zero-Knowledge Proofs",
             ["AES-GCM", "ChaCha20-Poly1305", "Ed25519", "Diffie-Hellman", "ML-KEM", "LWE", "zk-SNARK", "Merkle trees"],
             "IND-CPA/IND-CCA2 security definitions, authenticated encryption nonce misuse, post-quantum Learning With Errors (ML-KEM/ML-DSA), Groth16/PLONK arithmetic circuits",
             ["Learning With Errors ML-KEM post-quantum cryptography", "zk-SNARK R1CS QAP polynomial commitment Groth16"]),
            ("Computer Architecture, Cache Coherence & GPU Execution Models",
             ["MESI protocol", "out-of-order execution", "Tomasulo", "branch prediction", "SIMD", "SIMT warps", "HBM bandwidth", "roofline model"],
             "Superscalar pipelines, speculative execution & Spectre/Meltdown side channels, directory-based cache coherence, GPU warp divergence & arithmetic intensity roofline",
             ["MESI MOESI cache coherence protocol Tomasulo algorithm", "GPU SIMT warp divergence roofline model memory bandwidth"]),
            ("Deep Learning Theory, Transformer Architecture & Systems ML",
             ["backpropagation", "Transformer attention", "FlashAttention", "RoPE", "KV cache", "AdamW", "scaling laws", "LoRA", "quantization"],
             "Scaled dot-product attention IO-awareness (SRAM tiling in FlashAttention), Chinchilla compute-optimal scaling, INT4/AWQ/GGUF quantization error bounds, distributed ZeRO/tensor parallelism",
             ["FlashAttention IO-aware exact attention SRAM tiling algorithm", "Chinchilla scaling laws Transformer KV cache LoRA math"]),
        ]
    else:
        pool = [
            (f"{core_subject}: Formal Definitions, Axioms & Core Theory",
             [core_subject, "definitions", "invariants", "axioms", "mathematical model"],
             f"Exact formal terminology, governing equations, theoretical invariants, and structural foundations of {core_subject}",
             [f"{core_subject} formal definition mathematical model theory", f"{core_subject} core principles invariants equations"]),
            (f"{core_subject}: Core Algorithms, Mechanisms & Internal Architecture",
             [core_subject, "architecture", "algorithms", "mechanisms", "data structures"],
             f"Internal mechanics, primary algorithms, canonical architectures, and quantitative complexity/efficiency bounds in {core_subject}",
             [f"{core_subject} architecture internal mechanics algorithm", f"{core_subject} complexity performance tradeoffs"]),
            (f"{core_subject}: Concrete Implementation Patterns & Specifications",
             [core_subject, "implementation", "code", "protocol", "specification"],
             f"Production-grade implementation blueprints, exact formulas/code, standards/specifications, and worked examples for {core_subject}",
             [f"{core_subject} specification reference implementation example", f"{core_subject} concrete code architecture pattern"]),
            (f"{core_subject}: Failure Modes, Edge Cases & Diagnostic Engineering",
             [core_subject, "failure modes", "edge cases", "debugging", "benchmarks"],
             f"Subtle failure modes, corner cases, anti-patterns, root-cause diagnostics, and measurable performance bottlenecks in {core_subject}",
             [f"{core_subject} common failure modes edge cases pitfalls", f"{core_subject} performance bottlenecks benchmarks analysis"]),
            (f"{core_subject}: Verification, Security & Hardening Protocols",
             [core_subject, "verification", "security", "testing", "formal methods"],
             f"Testing methodologies, formal verification/validation criteria, threat models, and reliability guarantees for {core_subject}",
             [f"{core_subject} security threat model verification testing", f"{core_subject} reliability invariants validation"]),
            (f"{core_subject}: Frontier Methods, Open Problems & SOTA Comparisons",
             [core_subject, "state of the art", "open problems", "tradeoffs", "research"],
             f"Cutting-edge peer-reviewed techniques, rigorous comparison matrices against classical baselines, and unresolved technical challenges in {core_subject}",
             [f"{core_subject} state of the art research methods comparison", f"{core_subject} open technical problems benchmarks"]),
            (f"{core_subject}: Systems Integration, Scaling & Resource Limits",
             [core_subject, "scaling", "memory", "latency", "distributed", "integration"],
             f"Scaling behavior under hardware/memory/network constraints, integration boundaries, and operational sizing equations for {core_subject}",
             [f"{core_subject} scaling limits latency memory optimization", f"{core_subject} production systems integration"]),
            (f"{core_subject}: Quantitative Modeling, Proofs & Sensitivity Analysis",
             [core_subject, "proofs", "derivation", "sensitivity", "bounds"],
             f"Step-by-step derivations, asymptotic/error bounds, parameter sensitivity, and formal proof techniques in {core_subject}",
             [f"{core_subject} derivation proof error bounds analysis", f"{core_subject} quantitative modeling parameters"]),
            (f"{core_subject}: Tooling Ecosystem, Standards & Interoperability",
             [core_subject, "standards", "formats", "interoperability", "specifications"],
             f"Canonical standards, wire/file formats, APIs, and cross-system interoperability rules in {core_subject}",
             [f"{core_subject} technical standard format specification", f"{core_subject} ecosystem architecture comparison"]),
            (f"{core_subject}: Graduate-Level Worked Problems & Diagnostic Q&A Bank",
             [core_subject, "worked problems", "proofs", "case studies", "synthesis"],
             f"Hard multi-step synthesis problems, exact proofs/calculations, and expert diagnostic Q&A spanning all subfields of {core_subject}",
             [f"{core_subject} graduate exam problems solutions", f"{core_subject} advanced case studies technical Q&A"]),
            (f"{core_subject}: Production Troubleshooting Playbooks & Root-Cause Trees",
             [core_subject, "troubleshooting", "diagnostics", "root cause", "incident response"],
             f"Step-by-step diagnostic decision trees, log/telemetry signatures, and remediation playbooks for real production incidents in {core_subject}",
             [f"{core_subject} production troubleshooting guide root cause", f"{core_subject} debugging diagnostics playbook"]),
            (f"{core_subject}: Performance Profiling, Memory & Throughput Optimization",
             [core_subject, "profiling", "optimization", "latency", "throughput", "tuning"],
             f"Low-level tuning knobs, bottleneck measurement, caching/batching patterns, and quantitative before/after benchmarks in {core_subject}",
             [f"{core_subject} performance optimization tuning benchmarks", f"{core_subject} latency memory optimization guide"]),
            (f"{core_subject}: Adversarial Edge Cases, Security Hardening & Compliance",
             [core_subject, "hardening", "adversarial", "bypass", "audit", "least privilege"],
             f"Subtle bypasses, injection/abuse vectors, defensive invariants, and production hardening checklists for {core_subject}",
             [f"{core_subject} security hardening best practices pitfalls", f"{core_subject} common vulnerabilities mitigations"]),
            (f"{core_subject}: Cross-Domain Synthesis & Principal-Architect Design Patterns",
             [core_subject, "architecture", "tradeoffs", "design patterns", "multi-system"],
             f"End-to-end principal-architect design recipes integrating {core_subject} with adjacent systems under strict reliability budgets",
             [f"{core_subject} reference architecture design patterns", f"{core_subject} enterprise scale best practices"]),
        ]

    return [
        {
            "title": title,
            "key_concepts": concepts,
            "focus": focus,
            "search_query": queries[0],
            "search_queries": queries,
        }
        for title, concepts, focus, queries in pool[:n_chapters]
    ]


def plan_kpkg_curriculum(
    core: Any,
    topic: str,
    depth: str = "standard",
) -> dict[str, Any]:
    """Design a rigorous, zero-fluff technical curriculum (6 modules standard, 10 modules deep/PhD)."""
    norm = normalize_topic_and_rigor(topic, depth=depth)
    clean_topic = norm["raw_topic"]
    core_subject = norm["core_subject"]
    rigor = norm["rigor"]
    if len(clean_topic) < 2:
        raise ValueError("Topic is required.")

    n_chapters = 14 if (depth == "mastery" or rigor == "mastery") else (10 if (depth == "deep" or rigor == "graduate") else 6)
    pack_name = clean_topic[0].upper() + clean_topic[1:] if clean_topic else "Custom Expertise"
    pkg_id = slugify_pack_id(clean_topic)

    # Try local LLM GBNF JSON curriculum architect when engine is running
    if core.engine.is_running():
        try:
            model_l = (core.engine.status().get("active_model") or "").lower()
            is_qwen3 = "qwen3" in model_l or "qwen-3" in model_l
            prompt_txt = (
                f"You are designing a rigorous {rigor}-level technical Knowledge Pack for an AI system to achieve true domain mastery in: '{core_subject}' (user title: '{clean_topic}').\n"
                f"Design EXACTLY {n_chapters} distinct, non-overlapping technical modules covering the hardest, most substantive sub-disciplines.\n"
                "STRICT RULES:\n"
                "1. FORBIDDEN module titles: 'History of...', 'Introduction to X as a Discipline', 'Current Trends', 'Future Projections', 'Research Methodology', 'Academic Writing', 'What is a PhD', 'Overview'.\n"
                "2. Every module MUST target concrete formalisms, theorems, algorithms, architectures, protocols, equations, or implementation internals.\n"
                "3. Each module MUST include 5-8 exact named `key_concepts` (specific theorems, algorithms, equations, specs) and 2 `search_queries` targeting technical documentation/papers (NEVER include words like 'PhD', 'curriculum', or 'trends' in search_queries).\n"
                "Return ONLY raw valid JSON matching this schema:\n"
                '{"pack_name": "...", "domain": "one-word-domain", "description": "1 concise technical sentence", '
                '"trigger_keywords": ["tech_kw1", "tech_kw2", ...], '
                '"chapters": [{"title": "Specific Technical Module", "key_concepts": ["concept1", "concept2", ...], "search_queries": ["specific technical query 1", "specific technical query 2"], "focus": "exact theorems, mechanisms, and tradeoffs to cover"}]}'
                + ("\n/no_think" if is_qwen3 else "")
            )
            res = core.engine.chat_completion(
                [
                    {"role": "system", "content": "You are jelSI's Graduate Technical Curriculum Architect. Output strict JSON only. Zero fluff."},
                    {"role": "user", "content": prompt_txt},
                ],
                temperature=0.2,
                max_tokens=1500,
                response_format={"type": "json_object"},
            )
            obj = json.loads((res.get("content") or "").strip())
            if isinstance(obj, dict) and isinstance(obj.get("chapters"), list) and len(obj["chapters"]) >= 3:
                chapters = []
                for ch in obj["chapters"][:n_chapters]:
                    if not isinstance(ch, dict) or not ch.get("title"):
                        continue
                    title_s = str(ch["title"]).strip()[:100]
                    if _FLUFF_TITLE_RE.search(title_s):
                        continue
                    kcs = [str(k).strip()[:60] for k in (ch.get("key_concepts") or []) if isinstance(k, str) and k.strip()][:8]
                    sqs = [str(q).strip()[:130] for q in (ch.get("search_queries") or []) if isinstance(q, str) and q.strip()][:2]
                    if not sqs:
                        raw_q = str(ch.get("search_query") or f"{core_subject} {title_s} {' '.join(kcs[:3])}").strip()[:130]
                        sqs = [raw_q]
                    # Strip meta-degree words from search queries so we never hit Wikipedia Doctor_of_Philosophy!
                    clean_sqs = [
                        re.sub(r"\b(ph\.?d\.?|doctoral|curriculum|trends\s+20\d\d)\b", "", q, flags=re.IGNORECASE).strip() or f"{core_subject} {title_s}"
                        for q in sqs
                    ]
                    chapters.append({
                        "title": title_s,
                        "key_concepts": kcs,
                        "search_query": clean_sqs[0],
                        "search_queries": clean_sqs,
                        "focus": str(ch.get("focus") or title_s).strip()[:240],
                    })
                if len(chapters) >= max(3, n_chapters // 2):
                    all_concepts = [kc for c in chapters for kc in c.get("key_concepts", [])]
                    return {
                        "topic": clean_topic,
                        "core_subject": core_subject,
                        "rigor": rigor,
                        "pack_name": str(obj.get("pack_name") or pack_name)[:72],
                        "package_id": pkg_id,
                        "domain": slugify_pack_id(str(obj.get("domain") or core_subject.split()[0]))[:24],
                        "description": str(obj.get("description") or f"Rigorous {rigor}-grade technical Knowledge Pack covering {core_subject}.")[:220],
                        "trigger_keywords": _extract_keywords(
                            f"{core_subject} {' '.join(all_concepts)}",
                            extra=[str(k) for k in (obj.get("trigger_keywords") or []) if isinstance(k, str)],
                            limit=22,
                        ),
                        "chapters": chapters,
                    }
        except Exception:
            pass

    # High-rigor deterministic fallback curriculum (works 100% offline even with engine stopped)
    chapters = _domain_fallback_chapters(core_subject, n_chapters)
    all_concepts = [kc for c in chapters for kc in c.get("key_concepts", [])]
    return {
        "topic": clean_topic,
        "core_subject": core_subject,
        "rigor": rigor,
        "pack_name": pack_name[:72],
        "package_id": pkg_id,
        "domain": slugify_pack_id(core_subject.split()[0])[:24],
        "description": f"Rigorous {rigor}-grade technical Knowledge Pack covering {core_subject} ({len(chapters)} deep modules + worked Q&A).",
        "trigger_keywords": _extract_keywords(f"{core_subject} {' '.join(all_concepts)}", extra=[core_subject.lower()], limit=22),
        "chapters": chapters,
    }


def _harvest_local_folder(folder_path: str, max_files: int = 120) -> list[dict[str, Any]]:
    root = Path(folder_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Local folder not found: {folder_path}")
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
    docs: list[dict[str, Any]] = []
    for fp in sorted(root.rglob("*")):
        if len(docs) >= max_files:
            break
        if any(part in skip_dirs for part in fp.parts):
            continue
        if not fp.is_file() or fp.suffix.lower() not in _READABLE_EXTS:
            continue
        if fp.stat().st_size > 2_048_000 or fp.stat().st_size == 0:
            continue
        try:
            text = extract_text_from_bytes(fp.name, fp.read_bytes())
            if len(text.strip()) >= 40:
                rel = fp.relative_to(root).as_posix()
                docs.append({"title": rel, "source": f"local:{rel}", "text": text[:60000]})
        except Exception:
            continue
    return docs


def _generate_sanity_checks(docs: list[dict[str, Any]], topic: str, max_checks: int = 8) -> list[dict[str, str]]:
    """Build real domain mastery checks prioritizing actual worked Q&A questions extracted from the chapters."""
    checks: list[dict[str, str]] = []
    # First pull genuine worked Q&A questions from chapters
    for doc in docs:
        if len(checks) >= max_checks:
            break
        for qa in extract_qa_pairs(doc.get("text", ""))[:1]:
            kws = _extract_keywords(qa["answer"], limit=6)
            target_kw = next((k for k in kws if len(k) >= 5 and k not in topic.lower()), (kws[0] if kws else ""))
            if target_kw:
                checks.append({"query": qa["question"], "expect_substring": target_kw})
                break
    # Fill remaining slots from chapter technical concepts
    for doc in docs:
        if len(checks) >= max_checks:
            break
        title = doc["title"]
        kws = _extract_keywords(doc["text"], limit=8)
        target_kw = next((k for k in kws if len(k) >= 5 and k not in topic.lower()), (kws[0] if kws else topic.split()[0].lower()))
        q = f"Explain the formal mechanisms, complexity, or key invariants of {title}."
        if not any(c["query"] == q for c in checks):
            checks.append({"query": q, "expect_substring": target_kw})
    return checks[:max_checks]


def _ensure_engine_awake(core: Any) -> bool:
    """Wake up configured local GGUF engine if installed so .kpkg authoring doesn't silently skip LLM synthesis."""
    eng = getattr(core, "engine", None)
    if not eng:
        return False
    if eng.is_running():
        return True
    try:
        active_gguf = str(core.config.section("model").get("active_gguf", "") or "").strip()
        if active_gguf and hasattr(core, "resolve_active_model_path"):
            mpath = core.resolve_active_model_path(active_gguf)
            if mpath and mpath.exists() and eng.find_binary():
                core.start_configured_engine()
                return bool(eng.is_running())
    except Exception:
        pass
    return False


_PRACTICAL_TECH_RE = re.compile(
    r"\b(?:kql|kusto|sql|postgres(?:ql)?|sqlite|mysql|splunk|spl|sentinel|defender|siem|soar|xdr|"
    r"python|javascript|typescript|rust|go|golang|c\+\+|java|csharp|powershell|bash|shell|"
    r"kubernetes|k8s|docker|terraform|ansible|aws|azure|gcp|linux|rhel|windows|networking|"
    r"regex|git|graphql|rest\s*api|apis?|yara|sigma|wireshark|nmap|firewall|cisco|nginx|react|fastapi)\b",
    re.IGNORECASE,
)


def is_practical_tech_domain(subject: str) -> bool:
    """Return True when the topic is a query language, coding, security ops, cloud, or engineering tool domain."""
    return bool(_PRACTICAL_TECH_RE.search(subject or ""))


def _research_chapter_academic(
    core: Any,
    ch: dict[str, Any],
    core_subject: str,
    inet_cfg: dict[str, Any],
    guard_cfg: dict[str, Any],
) -> tuple[list[dict[str, str]], str]:
    """Query arXiv + StackExchange + Wikipedia AND (for practical tech/query languages) official docs & syntax guides."""
    raw_hits: list[dict[str, str]] = []
    queries = ch.get("search_queries") or [ch.get("search_query") or f"{core_subject} {ch['title']}"]
    practical = is_practical_tech_domain(f"{core_subject} {ch.get('title', '')}")

    for q in queries[:2]:
        try:
            if hasattr(core.web, "search_academic"):
                raw_hits.extend(core.web.search_academic(str(q), inet_cfg, guard_cfg, max_results=5))
            else:
                raw_hits.extend(core.web.search(str(q), inet_cfg, guard_cfg, max_results=4))
        except Exception:
            continue

    # For practical tech domains (e.g. KQL, SQL, Sentinel, Python, K8s) OR sparse academic hits,
    # pull authoritative official documentation & syntax references directly!
    if inet_cfg.get("enabled", False) and (practical or len(raw_hits) < 2):
        doc_q = f"{core_subject} {ch.get('title', '')} documentation syntax examples"
        try:
            doc_hits = core.web.search(doc_q, inet_cfg, guard_cfg, max_results=5)
            raw_hits.extend(doc_hits)
        except Exception:
            pass

    filtered = _filter_authoritative_hits(
        raw_hits,
        core_subject,
        focus_terms=[ch.get("title", "")] + list(ch.get("key_concepts") or []),
    )
    # Build primary-source reference extract — fetch up to 3 full authoritative doc pages per module!
    extract_parts: list[str] = []
    fetched_pages = 0
    max_full_pages = 3 if practical else 2
    for h in filtered[:6]:
        url = str(h.get("url") or "")
        url_l = url.lower()
        clean_snip = clean_scraped_page_text(h.get("snippet", ""))
        if (
            fetched_pages < max_full_pages
            and inet_cfg.get("enabled", False)
            and any(dom in url_l for dom in _OFFICIAL_DOC_DOMAINS)
            and hasattr(core.web, "fetch_url")
        ):
            try:
                fetch_u = url
                if "github.com/" in fetch_u and "/blob/" in fetch_u:
                    fetch_u = fetch_u.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
                page = core.web.fetch_url(fetch_u, inet_cfg, guard_cfg, query_hint=f"{core_subject} {ch.get('title', '')}")
                rich = clean_scraped_page_text(page.get("ranked_excerpt") or page.get("text") or "")
                if len(rich) > len(clean_snip):
                    clean_snip = rich[:4000]
                    fetched_pages += 1
            except Exception:
                pass
        if clean_snip:
            extract_parts.append(f"### {h['title']} ({url})\n{clean_snip[:3800]}")
    return filtered[:6], "\n\n".join(extract_parts)[:12000]


def _call_llm_safe(
    core: Any,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.25,
) -> tuple[str, str]:
    """Call local llama-server with automatic context-safe retry; returns (content, error_str)."""
    try:
        res = core.engine.chat_completion(messages, temperature=temperature, max_tokens=max_tokens)
        out = _clean_chapter_boilerplate(res.get("content") or "")
        if out:
            return out, ""
        return "", "Empty response from local LLM"
    except Exception as first_exc:
        # Retry once with trimmed prompt & smaller max_tokens (prevents n_ctx overflow errors!)
        try:
            trimmed_msgs = [
                {
                    "role": m["role"],
                    "content": m["content"][:2200] if m["role"] == "user" else m["content"],
                }
                for m in messages
            ]
            res2 = core.engine.chat_completion(
                trimmed_msgs,
                temperature=temperature,
                max_tokens=max(550, min(900, max_tokens // 2)),
            )
            out2 = _clean_chapter_boilerplate(res2.get("content") or "")
            if out2:
                return out2, ""
            return "", f"Retry empty ({first_exc})"
        except Exception as second_exc:
            return "", f"{first_exc} | retry: {second_exc}"


def _author_dense_chapter(
    core: Any,
    *,
    topic: str,
    core_subject: str,
    rigor: str,
    chapter: dict[str, Any],
    web_hits: list[dict[str, str]],
    full_page_text: str,
    peer_connector_id: str,
    inet_cfg: dict[str, Any],
    guard_cfg: dict[str, Any],
    sources_used: list[str],
    warnings: list[str] | None = None,
) -> tuple[str, str]:
    """Context-safe 2-Pass chapter synthesis (Pass 1: Formal Theorems/Algorithms/Tradeoffs; Pass 2: Worked Graduate Q&A)."""
    ch_title = chapter["title"]
    ch_focus = chapter.get("focus", ch_title)
    key_concepts = [str(k) for k in (chapter.get("key_concepts") or []) if str(k).strip()]
    concepts_line = f"Named Concepts / Formalisms to Cover: {', '.join(key_concepts)}\n" if key_concepts else ""

    eng_status = core.engine.status() if (getattr(core, "engine", None) and hasattr(core.engine, "status")) else {}
    ctx_len = int(eng_status.get("n_ctx") or core.config.get().get("hardware", {}).get("context_length", 8192) or 8192)
    max_ref_chars = min(11500, max(2400, (ctx_len - 2600) * 2))
    clean_ref = clean_scraped_page_text(full_page_text)[:max_ref_chars]

    engine_ready = _ensure_engine_awake(core)
    model_l = (core.engine.status().get("active_model") or "").lower() if engine_ready else ""
    is_qwen3 = "qwen3" in model_l or "qwen-3" in model_l
    no_think = "\n/no_think" if is_qwen3 else ""
    pass1_toks = min(2200, max(1000, ctx_len // 4))
    pass2_toks = min(1500, max(750, ctx_len // 5))
    practical = is_practical_tech_domain(f"{core_subject} {ch_title}")

    if practical:
        pass1_prompt = (
            f"Write a DENSE, PRINCIPAL-ENGINEER / {rigor.upper()}-LEVEL grounding manual for an AI Knowledge Pack.\n"
            f"Subject: {core_subject} | Module: {ch_title}\n"
            f"Technical Focus: {ch_focus}\n"
            f"{concepts_line}\n"
            "STRICT RULES:\n"
            "- Ground EVERY operator name, flag, function signature, and syntax example in the Verified Official Docs below.\n"
            "- NEVER invent or guess operators, flags, or API names that do not exist. Zero generic intros, zero filler, zero placeholders.\n"
            "Write EXACTLY these 3 sections:\n"
            "## Core Mental Model & Complete Syntax Reference\n"
            "(Exact grammar, operators/functions/flags, data types, evaluation order, and a Markdown reference table listing each operator/parameter, behavior, and gotcha.)\n"
            "## Production-Grade Examples & Patterns\n"
            "(4 to 6 complete, copy-pasteable real-world queries/code blocks progressing from foundational -> intermediate -> advanced/optimization, with concise line-by-line notes.)\n"
            "## Pitfalls, Anti-Patterns & Debugging (Wrong vs. Right)\n"
            "(Markdown table of common mistakes, silent wrong-result traps, performance bottlenecks, and exact Wrong vs. Right fixes.)\n"
        )
    else:
        pass1_prompt = (
            f"Write a DENSE, {rigor.upper()}-LEVEL technical reference module for an AI Knowledge Pack.\n"
            f"Subject: {core_subject} | Module: {ch_title}\n"
            f"Technical Focus: {ch_focus}\n"
            f"{concepts_line}\n"
            "STRICT RULES: Zero author/date headers, zero Wikipedia-style intros ('X is a field that...'), zero filler.\n"
            "Write EXACTLY these 3 sections:\n"
            "## Formal Definitions, Equations & Theorems\n"
            "(Exact mathematical/formal notation, invariants, asymptotic complexity bounds O(...), and theorem proof sketches.)\n"
            "## Core Algorithms, Mechanisms & Concrete Code\n"
            "(Step-by-step algorithm/protocol mechanics, runnable Python or exact pseudocode block, and data/memory layouts.)\n"
            "## Tradeoffs, Failure Modes & Edge Cases\n"
            "(Markdown comparison table contrasting competing approaches, exact failure conditions, and subtle edge cases.)\n"
        )
    if clean_ref:
        pass1_prompt += f"\nVerified Official Docs / Technical Reference Material (ground exact syntax & cite URLs):\n{clean_ref}\n"

    chapter_text = ""
    chapter_source = "jellm:self-distill"

    # Option 1: Connected Frontier Peer AI distillation (optional 1-time consult -> own offline forever!)
    if peer_connector_id.strip():
        try:
            peer_res = core.llm_bridge.query_connector(
                peer_connector_id.strip(),
                [
                    {"role": "system", "content": "You are a Distinguished Professor & Principal Researcher writing a graduate technical handbook. Include exact theorems, code, tables, and 3 worked qualifying-exam Q&A pairs formatted with **Q:** and **A:**. Zero fluff."},
                    {"role": "user", "content": pass1_prompt + "\nAlso include:\n## Worked Expert Problems & Q&A\n3 hard graduate-level problems using exact `**Q:**` and `**A:**` format."},
                ],
                inet_cfg,
                guard_cfg,
                temperature=0.25,
                max_tokens=2000,
            )
            if peer_res.get("content"):
                chapter_text = _clean_chapter_boilerplate(peer_res["content"])
                chapter_source = f"peer:{peer_res.get('name', peer_connector_id)}"
                if f"peer_ai ({peer_res.get('name', peer_connector_id)})" not in sources_used:
                    sources_used.append(f"peer_ai ({peer_res.get('name', peer_connector_id)})")
        except Exception as pexc:
            if warnings is not None:
                warnings.append(f"Peer AI failed on '{ch_title}': {pexc}")

    # Option 2: Context-Safe 2-Pass Local LLM Authoring (Pass 1 Formal Core + Pass 2 Worked Graduate Q&A)
    if not chapter_text and engine_ready:
        core_body, err1 = _call_llm_safe(
            core,
            [
                {"role": "system", "content": "You are a PhD-level Technical Reference Author. Produce dense formal definitions, equations, concrete code, and comparison tables. Zero filler."},
                {"role": "user", "content": pass1_prompt + no_think},
            ],
            max_tokens=pass1_toks,
            temperature=0.25,
        )
        if err1 and warnings is not None:
            warnings.append(f"LLM Pass-1 warning on '{ch_title}': {err1}")

        if core_body:
            chapter_text = core_body
            chapter_source = f"academic+local:{web_hits[0]['url']}" if web_hits else "jellm:local-llm"

            # Dedicated Pass 2 (Mastery Tier Only): Deep Production Edge Cases, Performance Tuning & Failure Matrix
            if rigor == "mastery":
                mastery_prompt = (
                    f"Extend the reference module below to PRINCIPAL-ARCHITECT / GRANDMASTER depth.\n"
                    f"Subject: {core_subject} | Module: {ch_title}\n"
                    f"{concepts_line}"
                    "Write EXACTLY these 2 dense sections (zero fluff, zero repetition of basics):\n"
                    "## Deep Edge Cases, Corner Conditions & Silent Failure Modes\n"
                    "(Exact inputs/states that break naive implementations, subtle version/spec differences, and exact defensive patterns.)\n"
                    "## Performance Tuning, Complexity & Production Diagnostics\n"
                    "(Concrete optimization patterns, before/after runnable code or query rewrites, and a diagnostic triage table.)\n\n"
                    f"Existing module core:\n{core_body[:1800]}"
                    + no_think
                )
                deep_body, err_m = _call_llm_safe(
                    core,
                    [
                        {"role": "system", "content": "You are a Principal Systems Architect writing exhaustive production edge-case and optimization handbooks. Zero fluff."},
                        {"role": "user", "content": mastery_prompt},
                    ],
                    max_tokens=pass2_toks,
                    temperature=0.2,
                )
                if deep_body:
                    chapter_text = f"{chapter_text}\n\n{deep_body}"
                elif err_m and warnings is not None:
                    warnings.append(f"LLM Mastery Pass warning on '{ch_title}': {err_m}")

            # Dedicated Q&A Pass: Generate 5 hard diagnostic Q&A pairs for Mastery tier (3 for Standard/Deep)
            qa_n = 5 if rigor == "mastery" else 3
            pass2_prompt = (
                f"Write {qa_n} hard, non-trivial {rigor}-level worked problems and step-by-step solutions for:\n"
                f"Subject: {core_subject} | Module: {ch_title}\n"
                f"{concepts_line}"
                "Use THIS EXACT FORMAT for each item (do NOT deviate):\n"
                "**Q:** <specific hard technical question requiring derivation, exact syntax, debugging, or edge-case analysis>\n"
                "**A:** <complete, exact step-by-step derivation, runnable code/query, or proof>\n\n"
                f"Reference core summary:\n{core_body[:1600]}"
                + no_think
            )
            qa_body, err2 = _call_llm_safe(
                core,
                [
                    {"role": "system", "content": "You write rigorous principal-level qualifying-exam problems and complete exact derivations formatted strictly as **Q:** and **A:**."},
                    {"role": "user", "content": pass2_prompt},
                ],
                max_tokens=pass2_toks + (400 if rigor == "mastery" else 0),
                temperature=0.25,
            )
            if qa_body:
                chapter_text = f"{chapter_text}\n\n## Worked Expert Problems & Q&A\n\n{qa_body}"
            elif err2 and warnings is not None:
                warnings.append(f"LLM Q&A Pass-2 warning on '{ch_title}': {err2}")

    # Clean non-LLM fallback ONLY when no GGUF model is installed/running (NEVER dumps raw HTML nav chrome!)
    if not chapter_text:
        if warnings is not None and engine_ready:
            warnings.append(f"Local LLM failed to synthesize '{ch_title}'; used clean academic extract fallback.")
        kc_bullets = "\n".join(f"- **{kc}**: Named concept/formalism in {ch_title}." for kc in key_concepts) or f"- **{ch_focus}**"
        ref_sec = f"\n\n## Academic & Technical Extracts\n\n{clean_ref}" if clean_ref else ""
        chapter_text = (
            f"# {ch_title}\n\n"
            f"## Formal Scope & Key Concepts\n{ch_focus}\n\n{kc_bullets}"
            f"{ref_sec}\n\n"
            f"## Worked Expert Problems & Q&A\n\n"
            f"**Q:** What are the primary formal invariants, complexity tradeoffs, and failure modes of {ch_title} in {core_subject}?\n"
            f"**A:** Start a local GGUF model (or connect a Peer AI) and click **Audit & Refine** on this pack to synthesize full mathematical derivations, runnable code, and worked proofs covering: {', '.join(key_concepts) if key_concepts else ch_focus}."
        )
        chapter_source = f"academic-extract:{web_hits[0]['url']}" if web_hits else "jellm:offline-outline"

    # Preserve verbatim high-signal official syntax/code excerpts alongside synthesized guidance so 4B never paraphrases away exact syntax
    if chapter_text and clean_ref and practical:
        verbatim = _extract_verbatim_reference_blocks(clean_ref, max_chars=2200)
        if verbatim and len(verbatim) >= 120:
            chapter_text += f"\n\n## Verified Official Syntax & Reference Excerpts\n\n{verbatim}"

    # Build-time executable syntax validation & 1-shot auto-repair of broken code blocks
    if chapter_text and engine_ready:
        cval = validate_chapter_code_blocks(chapter_text)
        if not cval["ok"]:
            chapter_text = _repair_broken_code_blocks(core, chapter_text, cval)

    if web_hits and "http" not in chapter_text:
        refs = "\n".join(f"- {h['title']}: {h['url']}" for h in web_hits[:4])
        chapter_text += f"\n\n### Primary References\n{refs}"

    return chapter_text, chapter_source


def _try_mesh_author_chapter(
    core: Any,
    peer_id: str,
    *,
    core_subject: str,
    rigor: str,
    chapter: dict[str, Any],
    full_page_text: str,
) -> str:
    """Delegate a single chapter's synthesis to an online jelMesh peer (fails cleanly to '' on timeout/error)."""
    mesh = getattr(core, "mesh", None)
    if not mesh or not hasattr(mesh, "delegate_subquery"):
        return ""
    ch_title = chapter["title"]
    kcs = ", ".join(chapter.get("key_concepts") or [])
    prompt = (
        f"Author a dense, {rigor}-level technical reference module for a jelSI Knowledge Pack.\n"
        f"Subject: {core_subject} | Module: {ch_title}\n"
        f"Key Concepts: {kcs}\n"
        "Include: ## Core Mental Model & Complete Syntax Reference, ## Production-Grade Examples & Patterns, "
        "## Pitfalls & Anti-Patterns (Wrong vs. Right), and ## Worked Expert Problems & Q&A (3 **Q:**/**A:** pairs).\n"
    )
    if full_page_text:
        prompt += f"\nPrimary Official Docs Extract:\n{full_page_text[:4500]}\n"
    try:
        res = mesh.delegate_subquery(peer_id, prompt, timeout=120)
        if isinstance(res, dict):
            txt = _clean_chapter_boilerplate(str(res.get("response") or res.get("answer") or res.get("content") or ""))
            if len(txt) >= 600:
                return txt
    except Exception:
        pass
    return ""


def run_grounded_mastery_exam(
    core: Any,
    *,
    package_id: str,
    qa_items: list[dict[str, str]],
    use_llm: bool = True,
    max_questions: int = 5,
) -> dict[str, Any]:
    """True Grounded Mastery Exam: verifies BOTH retrieval recall AND (when engine awake) real LLM grounded answering."""
    items = qa_items[:max_questions]
    passed = 0
    missed: list[dict[str, str]] = []
    engine_ready = bool(use_llm and getattr(core, "engine", None) and core.engine.is_running())
    model_l = (core.engine.status().get("active_model") or "").lower() if engine_ready else ""
    no_think = "\n/no_think" if ("qwen3" in model_l or "qwen-3" in model_l) else ""

    for item in items:
        q = item["question"]
        expected_terms = [k for k in _extract_keywords(item["answer"], limit=6) if len(k) >= 4][:3]
        rr = core.kpkg.route_and_retrieve(q, top_k=4, allowed_package_ids=[package_id])
        hits = rr.get("hits", [])
        ctx_blob = " ".join(h["content"].lower() for h in hits)
        ret_matched = sum(1 for t in expected_terms if t in ctx_blob)
        retrieval_ok = bool(expected_terms and ret_matched >= max(1, len(expected_terms) - 1))

        if not retrieval_ok:
            missed.append(item)
            continue

        if engine_ready and hits:
            grounded_ctx = "\n\n".join(h["content"][:900] for h in hits[:3])
            ans, _err = _call_llm_safe(
                core,
                [
                    {"role": "system", "content": "Answer concisely using ONLY the provided reference excerpts. Include exact syntax/terms."},
                    {"role": "user", "content": f"Reference:\n{grounded_ctx}\n\nQuestion: {q}{no_think}"},
                ],
                max_tokens=260,
                temperature=0.1,
            )
            ans_low = (ans or "").lower()
            llm_matched = sum(1 for t in expected_terms if t in ans_low)
            if ans and llm_matched >= max(1, len(expected_terms) - 1):
                passed += 1
            else:
                missed.append(item)
        else:
            passed += 1

    return {
        "passed": passed,
        "total": len(items),
        "llm_verified": engine_ready,
        "missed": missed,
    }


def build_autonomous_kpkg(
    core: Any,
    *,
    topic: str,
    depth: str = "standard",
    use_web: bool = True,
    local_folder: str = "",
    seed_urls: list[str] | None = None,
    use_mesh: bool = True,
    peer_connector_id: str = "",
    custom_chapters: list[dict[str, Any]] | None = None,
    privacy: str = "shareable",
    on_progress: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """End-to-end rigorous .kpkg builder (Technical Curriculum -> Multi-Page Official Docs + Seed URLs ->
    Syntax-Validated Dense Chapter Synthesis (with optional jelMesh parallel sharding) ->
    Structure-Aware Signed .kpkg -> Grounded Mastery Exam)."""

    def _emit(stage: str, pct: int, msg: str) -> None:
        if on_progress:
            on_progress(stage, pct, msg)

    cfg = core.config.get()
    inet_cfg = cfg["internet"]
    guard_cfg = cfg["guardrails"]
    can_web = bool(use_web and inet_cfg.get("enabled", False))

    _emit("plan", 8, f"Designing rigorous technical curriculum for '{topic}'...")
    plan = plan_kpkg_curriculum(core, topic, depth=depth)
    if custom_chapters:
        plan["chapters"] = custom_chapters

    core_subject = plan.get("core_subject") or normalize_topic_and_rigor(topic, depth)["core_subject"]
    rigor = plan.get("rigor") or normalize_topic_and_rigor(topic, depth)["rigor"]
    chapters = plan["chapters"]
    documents: list[dict[str, Any]] = []
    sources_used: list[str] = []

    # 1. Local Folder Harvest (100% offline if provided)
    if local_folder.strip():
        _emit("harvest_local", 14, f"Reading local reference files from {local_folder}...")
        local_docs = _harvest_local_folder(local_folder.strip())
        documents.extend(local_docs)
        if local_docs:
            sources_used.append(f"local_folder ({len(local_docs)} files)")

    # 1b. Direct Seed URL / Official Docs / GitHub Raw Harvest
    if seed_urls and can_web:
        _emit("harvest_seeds", 18, f"Ingesting {len(seed_urls)} primary official documentation URL(s)...")
        seed_docs = _harvest_seed_urls(core, seed_urls, core_subject, inet_cfg, guard_cfg)
        documents.extend(seed_docs)
        if seed_docs:
            sources_used.append(f"seed_urls ({len(seed_docs)} primary docs)")

    # 2. High-Signal Multi-Page Official Docs & Academic Research (up to 3 full pages/module)
    web_by_chapter: dict[int, list[dict[str, str]]] = {}
    full_page_by_chapter: dict[int, str] = {}
    if can_web and chapters:
        _emit("harvest_web", 24, f"Deep-harvesting official docs, specs & technical references for {len(chapters)} modules...")

        def _fetch_ch(idx_ch: tuple[int, dict[str, Any]]) -> tuple[int, list[dict[str, str]], str]:
            idx, ch = idx_ch
            hits, extract = _research_chapter_academic(core, ch, core_subject, inet_cfg, guard_cfg)
            return idx, hits, extract

        with ThreadPoolExecutor(max_workers=min(4, len(chapters))) as pool:
            for idx, hits, full_txt in pool.map(_fetch_ch, enumerate(chapters)):
                if hits:
                    web_by_chapter[idx] = hits
                if full_txt:
                    full_page_by_chapter[idx] = full_txt
        if web_by_chapter:
            sources_used.append(f"official_docs_web ({sum(len(v) for v in web_by_chapter.values())} authoritative sources)")

    # 3. Chapter Synthesis (with optional jelMesh parallel sharding across online peers!)
    rigor_scores: list[int] = []
    warnings: list[str] = []
    total_qa = 0
    code_checked_total = 0
    code_passed_total = 0

    online_mesh_peers: list[str] = []
    if use_mesh and not peer_connector_id.strip() and getattr(core, "mesh", None) and hasattr(core.mesh, "list_peers"):
        try:
            for p in core.mesh.list_peers() or []:
                if p.get("online") and p.get("allow_delegation") and p.get("node_id"):
                    online_mesh_peers.append(str(p["node_id"]))
        except Exception:
            online_mesh_peers = []

    mesh_results: dict[int, tuple[str, str]] = {}
    if online_mesh_peers and len(chapters) >= 3:
        # Shard alternating chapters to online mesh peers while local node authors its share simultaneously!
        mesh_indices = [i for i in range(len(chapters)) if (i % (len(online_mesh_peers) + 1)) != 0]
        if mesh_indices:
            _emit("synthesize", 34, f"jelMesh parallel authoring: offloading {len(mesh_indices)}/{len(chapters)} modules across {len(online_mesh_peers)} online peer(s)...")
            sources_used.append(f"jelMesh ({len(online_mesh_peers)} peer(s))")

            def _run_peer_ch(idx: int) -> tuple[int, str, str]:
                pid_peer = online_mesh_peers[idx % len(online_mesh_peers)]
                txt = _try_mesh_author_chapter(
                    core,
                    pid_peer,
                    core_subject=core_subject,
                    rigor=rigor,
                    chapter=chapters[idx],
                    full_page_text=full_page_by_chapter.get(idx, ""),
                )
                return idx, txt, f"mesh:{pid_peer[:10]}"

            with ThreadPoolExecutor(max_workers=min(3, len(online_mesh_peers))) as mpool:
                futs = [mpool.submit(_run_peer_ch, i) for i in mesh_indices]
                # Author local chapters concurrently while peers work!
                local_indices = [i for i in range(len(chapters)) if i not in set(mesh_indices)]
                for pos, idx in enumerate(local_indices):
                    ch = chapters[idx]
                    pct = 36 + int(((pos + 1) / max(1, len(chapters))) * 40)
                    _emit("synthesize", pct, f"Authoring local module {idx + 1}/{len(chapters)}: {ch['title']}...")
                    ct, cs = _author_dense_chapter(
                        core,
                        topic=topic,
                        core_subject=core_subject,
                        rigor=rigor,
                        chapter=ch,
                        web_hits=web_by_chapter.get(idx, []),
                        full_page_text=full_page_by_chapter.get(idx, ""),
                        peer_connector_id=peer_connector_id,
                        inet_cfg=inet_cfg,
                        guard_cfg=guard_cfg,
                        sources_used=sources_used,
                        warnings=warnings,
                    )
                    mesh_results[idx] = (ct, cs)
                for fut in as_completed(futs):
                    try:
                        idx, txt, src = fut.result(timeout=130)
                        if txt:
                            mesh_results[idx] = (txt, src)
                    except Exception:
                        pass

    for idx, ch in enumerate(chapters):
        pct = 32 + int(((idx + 1) / max(1, len(chapters))) * 48)
        ch_title = ch["title"]
        if idx in mesh_results and mesh_results[idx][0]:
            chapter_text, chapter_source = mesh_results[idx]
        else:
            _emit("synthesize", pct, f"Authoring & syntax-validating module {idx + 1}/{len(chapters)}: {ch_title}...")
            chapter_text, chapter_source = _author_dense_chapter(
                core,
                topic=topic,
                core_subject=core_subject,
                rigor=rigor,
                chapter=ch,
                web_hits=web_by_chapter.get(idx, []),
                full_page_text=full_page_by_chapter.get(idx, ""),
                peer_connector_id=peer_connector_id,
                inet_cfg=inet_cfg,
                guard_cfg=guard_cfg,
                sources_used=sources_used,
                warnings=warnings,
            )
        if chapter_text:
            r_eval = assess_chapter_rigor(chapter_text, ch.get("key_concepts"))
            rigor_scores.append(r_eval["score"])
            total_qa += r_eval["qa_count"]
            code_checked_total += int(r_eval.get("code_checked", 0))
            code_passed_total += int(r_eval.get("code_passed", 0))
            documents.append({"title": ch_title, "source": chapter_source, "text": chapter_text})

    if not documents:
        raise ValueError("Could not gather any knowledge content. Enable Online Mode, start the local engine, or specify a local folder.")

    # 4. Generate real mastery checks (prioritizing worked Q&A) & compile Ed25519-signed .kpkg
    _emit("compile", 84, f"Compiling structure-aware & Ed25519-signed '{plan['pack_name']}' ({len(documents)} modules)...")
    checks = _generate_sanity_checks(documents, core_subject, max_checks=8)
    all_text_sample = " ".join(d["text"][:500] for d in documents[:10])
    final_kws = _extract_keywords(f"{core_subject} {all_text_sample}", extra=plan["trigger_keywords"], limit=24)

    kpkg_dir = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR))
    kpkg_dir.mkdir(parents=True, exist_ok=True)
    pid = plan["package_id"]
    out_path = kpkg_dir / f"{pid}.kpkg"
    core.kpkg.unmount(pid)

    tmp_out = out_path.parent / f".tmp_{pid}_{os.getpid()}.kpkg"
    try:
        compile_kpkg(
            output_path=tmp_out,
            package_id=pid,
            name=plan["pack_name"],
            description=plan["description"],
            identity=core.identity,
            documents=documents,
            trigger_keywords=final_kws,
            sanity_checks=checks,
            domain=plan["domain"],
            privacy=privacy,
        )
        tmp_out.replace(out_path)
    finally:
        tmp_out.unlink(missing_ok=True)

    # 5. Mount, Auto-Train Reranker + jelNet-v2 LoRA (including extracted expert Q&A!), & Run Grounded Mastery Exam
    _emit("train", 91, "Mounting pack & training local neural reranker + jelNet-v2 LoRA on modules & Q&A...")
    train_res = core.apply_kpkg_training(out_path, force=True)

    _emit("verify", 94, "Running grounded mastery verification exam...")
    passed_checks = 0
    for chk in checks:
        rr = core.kpkg.route_and_retrieve(chk["query"], top_k=4, allowed_package_ids=[pid])
        joined_hits = " ".join(h["content"].lower() for h in rr.get("hits", []))
        if chk["expect_substring"].lower() in joined_hits:
            passed_checks += 1

    # Grandmaster Mastery Tier: run real LLM grounded self-exam & auto-patch any blind spots before finishing!
    gaps_patched = 0
    if rigor == "mastery":
        qa_bank: list[dict[str, str]] = []
        for d in documents:
            qa_bank.extend(extract_qa_pairs(d["text"])[:2])
        if qa_bank:
            _emit("exam", 96, "Running Grandmaster live LLM grounded self-exam & auto-remediating gaps...")
            exam_res = run_grounded_mastery_exam(core, package_id=pid, qa_items=qa_bank, use_llm=True, max_questions=6)
            missed = exam_res.get("missed") or []
            if missed:
                gap_lines = [f"# {core_subject}: Grandmaster Self-Exam Gap Remediation\n"]
                for mq in missed[:4]:
                    gap_lines.append(f"**Q:** {mq['question']}\n**A:** {mq['answer']}\n")
                    gaps_patched += 1
                documents.append({
                    "title": f"{core_subject}: Grandmaster Gap Remediation",
                    "source": "jellm:mastery-exam-patch",
                    "text": "\n\n".join(gap_lines),
                })
                core.kpkg.unmount(pid)
                tmp_out2 = out_path.parent / f".tmp_{pid}_{os.getpid()}_m.kpkg"
                try:
                    compile_kpkg(
                        output_path=tmp_out2,
                        package_id=pid,
                        name=plan["pack_name"],
                        description=plan["description"],
                        identity=core.identity,
                        documents=documents,
                        trigger_keywords=final_kws,
                        sanity_checks=checks,
                        domain=plan["domain"],
                        privacy=privacy,
                    )
                    tmp_out2.replace(out_path)
                finally:
                    tmp_out2.unlink(missing_ok=True)
                train_res = core.apply_kpkg_training(out_path, force=True)

    avg_rigor = round(sum(rigor_scores) / max(1, len(rigor_scores))) if rigor_scores else 0
    code_badge = f" · Code {code_passed_total}/{code_checked_total}✓" if code_checked_total else ""
    patch_badge = f" · {gaps_patched} gap(s) auto-patched" if gaps_patched else ""
    _emit(
        "done",
        100,
        f"Knowledge Pack '{plan['pack_name']}' ready ({len(documents)} modules · Quality {avg_rigor}/100{code_badge}{patch_badge} · {passed_checks}/{len(checks)} mastery checks passed)!",
    )
    return {
        "filename": out_path.name,
        "package_id": pid,
        "name": plan["pack_name"],
        "domain": plan["domain"],
        "description": plan["description"],
        "chapter_count": len(documents),
        "avg_rigor_score": avg_rigor,
        "qa_count": total_qa,
        "code_checked": code_checked_total,
        "code_passed": code_passed_total,
        "warnings": warnings,
        "sources_used": sources_used or ["local_llm"],
        "mastery_passed": passed_checks,
        "mastery_total": len(checks),
        "training": train_res,
    }


def audit_and_refine_kpkg(
    core: Any,
    filename: str,
    *,
    peer_connector_id: str = "",
    on_progress: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Closed-Loop Self-Review & Auto-Heal Engine for an existing .kpkg:
    1. Audits every chapter for scrape pollution, fluff titles, bad sources (Doctor_of_Philosophy/RSS), and missing Q&A
    2. Purges poisoned/fluff chapters & rewrites weak modules via arXiv + 2-pass Formal + Graduate Q&A synthesis
    3. Runs a blind self-exam against the pack's own worked Q&A to find jelSI's remaining blind spots
    4. Synthesizes a targeted Gap-Remediation chapter for any missed exam items & retrains reranker + jelNet-v2 LoRA!"""
    def _emit(stage: str, pct: int, msg: str) -> None:
        if on_progress:
            on_progress(stage, pct, msg)

    kpkg_dir = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR))
    safe_fn = Path(filename).name
    target_path = kpkg_dir / safe_fn
    if not target_path.exists():
        raise ValueError(f"Knowledge Pack '{safe_fn}' not found.")

    _emit("audit", 8, f"Auditing '{safe_fn}' for scrape pollution, fluff, and missing formal rigor...")
    orig_bytes = target_path.read_bytes()
    existing = read_kpkg_chapters(target_path)
    rigor_before = int(existing.get("avg_rigor_score", 0))
    qa_before = int(existing.get("qa_count", 0))
    norm = normalize_topic_and_rigor(existing["name"], depth="deep")
    core_subject = norm["core_subject"]
    rigor = norm["rigor"]

    cfg = core.config.get()
    inet_cfg = cfg["internet"]
    guard_cfg = cfg["guardrails"]
    can_web = bool(inet_cfg.get("enabled", False))
    warnings: list[str] = []

    kept_docs: list[dict[str, Any]] = []
    purged_titles: list[str] = []
    weak_titles: list[str] = []

    for ch in existing["chapters"]:
        title = ch["title"]
        src_l = str(ch.get("source") or "").lower()
        r_chk = assess_chapter_rigor(ch["text"])
        is_bad_src = any(bad in src_l for bad in _LOW_SIGNAL_URL_PATTERNS) or "live web refresh" in title.lower()
        is_fluff = bool(_FLUFF_TITLE_RE.search(title))
        if is_bad_src or is_fluff or r_chk["polluted"]:
            purged_titles.append(title)
        elif r_chk["needs_rewrite"]:
            weak_titles.append(title)
        else:
            kept_docs.append({"title": title, "source": ch["source"], "text": ch["text"]})

    # Build replacement technical modules for purged/weak slots
    kept_titles_l = {d["title"].lower() for d in kept_docs}
    target_min_modules = max(6, min(10, len(existing["chapters"])))
    needed = max(len(weak_titles), target_min_modules - len(kept_docs))
    replacement_specs: list[dict[str, Any]] = []

    if needed > 0:
        _emit("plan", 18, f"Found {len(purged_titles)} polluted/fluff & {len(weak_titles)} weak chapter(s). Planning replacements...")
        # First keep legitimate technical titles that were merely weak/0-Q&A
        for wt in weak_titles:
            replacement_specs.append({
                "title": wt,
                "key_concepts": _extract_keywords(f"{core_subject} {wt}", limit=6),
                "focus": f"Rigorous formal theorems, algorithms, code, tradeoffs, and worked Q&A for {wt} in {core_subject}",
                "search_queries": [f"{core_subject} {wt} formal algorithm theorem", f"{wt} implementation analysis"],
            })
        # Fill remaining slots from high-rigor domain curriculum
        if len(replacement_specs) < needed:
            plan = plan_kpkg_curriculum(core, existing["name"], depth="deep")
            seen_t = set(kept_titles_l) | {s["title"].lower() for s in replacement_specs}
            for cand in plan["chapters"]:
                if cand["title"].lower() not in seen_t:
                    replacement_specs.append(cand)
                    seen_t.add(cand["title"].lower())
                if len(replacement_specs) >= needed:
                    break

    sources_used: list[str] = []
    upgraded_docs: list[dict[str, Any]] = list(kept_docs)
    for idx, spec in enumerate(replacement_specs):
        pct = 24 + int(((idx + 1) / max(1, len(replacement_specs))) * 48)
        _emit("rewrite", pct, f"Re-authoring module {idx + 1}/{len(replacement_specs)}: {spec['title']}...")
        hits: list[dict[str, str]] = []
        extract = ""
        if can_web:
            hits, extract = _research_chapter_academic(core, spec, core_subject, inet_cfg, guard_cfg)
        body, src = _author_dense_chapter(
            core,
            topic=existing["name"],
            core_subject=core_subject,
            rigor=rigor,
            chapter=spec,
            web_hits=hits,
            full_page_text=extract,
            peer_connector_id=peer_connector_id,
            inet_cfg=inet_cfg,
            guard_cfg=guard_cfg,
            sources_used=sources_used,
            warnings=warnings,
        )
        if body:
            upgraded_docs.append({"title": spec["title"], "source": src, "text": body})

    if not upgraded_docs:
        raise ValueError("Self-audit produced no valid chapters.")

    # Compile intermediate refined pack so we can run a REAL blind self-exam against its RAG index!
    pid = existing["package_id"]
    checks = _generate_sanity_checks(upgraded_docs, core_subject, max_checks=8)
    kws = _extract_keywords(
        f"{core_subject} {' '.join(d['text'][:450] for d in upgraded_docs[:10])}",
        extra=[k for k in existing["trigger_keywords"] if k not in ("phd", "curriculum", "author", "reimagined")],
        limit=24,
    )

    def _write_pack(docs_to_write: list[dict[str, Any]], checks_to_write: list[dict[str, str]]) -> None:
        core.kpkg.unmount(pid)
        tmp_out = target_path.parent / f".tmp_{pid}_{os.getpid()}.kpkg"
        try:
            compile_kpkg(
                output_path=tmp_out,
                package_id=pid,
                name=existing["name"],
                description=f"Self-audited & refined {rigor}-grade Knowledge Pack covering {core_subject} ({len(docs_to_write)} modules).",
                identity=core.identity,
                documents=docs_to_write,
                trigger_keywords=kws,
                sanity_checks=checks_to_write,
                domain=existing["domain"],
                privacy=existing["privacy"],
            )
            tmp_out.replace(target_path)
        finally:
            tmp_out.unlink(missing_ok=True)
        core.kpkg.mount_file(target_path)

    _emit("exam", 78, "Running blind qualifying self-exam to detect remaining knowledge gaps...")
    _write_pack(upgraded_docs, checks)

    # True Grounded Self-Exam: verifies BOTH retrieval recall AND live LLM grounded answering!
    qa_bank: list[dict[str, str]] = []
    for d in upgraded_docs:
        qa_bank.extend(extract_qa_pairs(d["text"])[:2])
    exam_res = run_grounded_mastery_exam(core, package_id=pid, qa_items=qa_bank, use_llm=True, max_questions=6)
    exam_items = qa_bank[:6]
    exam_passed = exam_res["passed"]
    missed_questions = exam_res["missed"]

    # Auto Gap-Patch: fetch fresh authoritative docs for missed questions & synthesize targeted remediation!
    gaps_patched = 0
    if missed_questions:
        _emit("patch", 86, f"Patching {len(missed_questions)} detected knowledge gap(s) from grounded self-exam...")
        gap_lines = [f"# {core_subject}: Grounded Self-Audit Gap Remediation\n"]
        for mq in missed_questions[:4]:
            extra_ref = ""
            if can_web:
                try:
                    g_hits, g_ext = _research_chapter_academic(
                        core,
                        {"title": mq["question"][:80], "key_concepts": _extract_keywords(mq["question"], limit=5), "search_queries": [f"{core_subject} {mq['question'][:90]}"]},
                        core_subject,
                        inet_cfg,
                        guard_cfg,
                    )
                    if g_ext:
                        extra_ref = f"\n\n_Verified Source Excerpt:_\n{_extract_verbatim_reference_blocks(g_ext, max_chars=700) or g_ext[:500]}"
                except Exception:
                    pass
            gap_lines.append(f"**Q:** {mq['question']}\n**A:** {mq['answer']}{extra_ref}\n")
            gaps_patched += 1
        upgraded_docs.append({
            "title": f"{core_subject}: Self-Audit Gap Remediation",
            "source": "jellm:self-audit-patch",
            "text": "\n\n".join(gap_lines),
        })
        checks = _generate_sanity_checks(upgraded_docs, core_subject, max_checks=8)
        _write_pack(upgraded_docs, checks)

    _emit("train", 93, "Retraining local neural reranker & jelNet-v2 LoRA on refined modules & Q&A...")
    after_info = read_kpkg_chapters(target_path)
    if after_info["avg_rigor_score"] < (rigor_before - 2) and not purged_titles:
        core.kpkg.unmount(pid)
        target_path.write_bytes(orig_bytes)
        core.kpkg.mount_file(target_path)
        warnings.append(
            f"Non-regression gate restored original pack because refined rigor ({after_info['avg_rigor_score']}) scored lower than baseline ({rigor_before})."
        )
        after_info = read_kpkg_chapters(target_path)
    train_res = core.apply_kpkg_training(target_path, force=True)

    _emit(
        "done",
        100,
        f"Refined '{existing['name']}': Rigor {rigor_before}→{after_info['avg_rigor_score']}/100 · Q&A {qa_before}→{after_info['qa_count']} · Purged {len(purged_titles)} polluted chapter(s)!",
    )
    return {
        "filename": target_path.name,
        "package_id": pid,
        "name": existing["name"],
        "rigor_before": rigor_before,
        "rigor_after": after_info["avg_rigor_score"],
        "qa_before": qa_before,
        "qa_after": after_info["qa_count"],
        "purged_titles": purged_titles,
        "upgraded_count": len(replacement_specs),
        "gaps_patched": gaps_patched,
        "exam_passed": exam_passed,
        "exam_total": len(exam_items),
        "chapter_count": len(upgraded_docs),
        "warnings": warnings,
        "training": train_res,
    }


def deepen_kpkg(
    core: Any,
    filename: str,
    focus_subtopic: str = "",
    *,
    num_modules: int = 3,
    rigor_level: str = "mastery",
    on_progress: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Progressively expand an existing .kpkg by authoring 3 new Mastery-grade technical modules with live progress & re-training."""
    def _emit(stage: str, pct: int, msg: str) -> None:
        if on_progress:
            on_progress(stage, pct, msg)

    kpkg_dir = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR))
    safe_fn = Path(filename).name
    target_path = kpkg_dir / safe_fn
    if not target_path.exists():
        raise ValueError(f"Knowledge Pack '{safe_fn}' not found.")

    _emit("plan", 8, f"Analyzing existing modules in '{safe_fn}' to plan {num_modules} new Mastery-level additions...")
    existing = read_kpkg_chapters(target_path)
    existing_titles = {c["title"].lower() for c in existing["chapters"]}
    norm = normalize_topic_and_rigor(existing["name"], depth="mastery")
    core_subject = focus_subtopic.strip() or norm["core_subject"]

    cfg = core.config.get()
    inet_cfg = cfg["internet"]
    guard_cfg = cfg["guardrails"]
    can_web = bool(inet_cfg.get("enabled", False))

    # Pick new Mastery-grade modules not already present in this pack
    plan = plan_kpkg_curriculum(core, f"Grandmaster {core_subject}", depth="mastery")
    new_modules = [c for c in plan["chapters"] if c["title"].lower() not in existing_titles][: max(1, min(5, int(num_modules)))]
    if not new_modules:
        new_modules = [{
            "title": f"{core_subject}: Principal-Architect Edge Cases, Diagnostics & Synthesis ({datetime.now().strftime('%Y-%m-%d')})",
            "key_concepts": existing["trigger_keywords"][:6],
            "focus": f"Deep formal derivations, production edge cases, failure modes, and worked diagnostic Q&A extending {existing['name']}",
            "search_queries": [f"{core_subject} advanced formal proofs algorithms", f"{core_subject} hard edge cases production troubleshooting"],
        }]

    docs = [{"title": c["title"], "source": c["source"], "text": c["text"]} for c in existing["chapters"]]
    sources_used: list[str] = []
    added_titles: list[str] = []
    warnings: list[str] = []
    total_new = len(new_modules)

    for idx, ch in enumerate(new_modules):
        base_pct = 16 + int((idx / max(1, total_new)) * 64)
        hits: list[dict[str, str]] = []
        full_txt = ""
        if can_web:
            _emit("harvest", base_pct, f"Harvesting official docs for new module {idx + 1}/{total_new}: {ch['title']}...")
            hits, full_txt = _research_chapter_academic(core, ch, core_subject, inet_cfg, guard_cfg)
        synth_pct = base_pct + int(32 / max(1, total_new))
        _emit("synthesize", min(82, synth_pct), f"Authoring & syntax-validating Mastery module {idx + 1}/{total_new}: {ch['title']}...")
        text, src = _author_dense_chapter(
            core,
            topic=existing["name"],
            core_subject=core_subject,
            rigor=rigor_level if rigor_level in ("practitioner", "graduate", "mastery") else "mastery",
            chapter=ch,
            web_hits=hits,
            full_page_text=full_txt,
            peer_connector_id="",
            inet_cfg=inet_cfg,
            guard_cfg=guard_cfg,
            sources_used=sources_used,
            warnings=warnings,
        )
        if text:
            docs.append({"title": ch["title"], "source": src, "text": text})
            added_titles.append(ch["title"])

    _emit("compile", 86, f"Compiling & Ed25519-signing expanded '{existing['name']}' ({len(docs)} modules)...")
    checks = _generate_sanity_checks(docs, core_subject, max_checks=8)
    kws = _extract_keywords(
        f"{core_subject} {' '.join(d['text'][:400] for d in docs[-3:])}",
        extra=existing["trigger_keywords"],
        limit=24,
    )
    pid = existing["package_id"]
    core.kpkg.unmount(pid)
    tmp_out = target_path.parent / f".tmp_{pid}_{os.getpid()}.kpkg"
    try:
        compile_kpkg(
            output_path=tmp_out,
            package_id=pid,
            name=existing["name"],
            description=existing["description"],
            identity=core.identity,
            documents=docs,
            trigger_keywords=kws,
            sanity_checks=checks,
            domain=existing["domain"],
            privacy=existing["privacy"],
        )
        tmp_out.replace(target_path)
    finally:
        tmp_out.unlink(missing_ok=True)

    _emit("train", 94, "Mounting expanded pack & retraining local neural reranker + jelNet-v2 LoRA...")
    train_res = core.apply_kpkg_training(target_path, force=True)
    updated_info = read_kpkg_chapters(target_path)
    _emit(
        "done",
        100,
        f"Deepened '{existing['name']}' to {len(docs)} modules (+{len(added_titles)} Mastery · Rigor {updated_info['avg_rigor_score']}/100 · {updated_info['qa_count']} Q&A)!",
    )
    return {
        "filename": target_path.name,
        "package_id": pid,
        "name": existing["name"],
        "chapter_count": len(docs),
        "added_titles": added_titles,
        "avg_rigor_score": updated_info["avg_rigor_score"],
        "qa_count": updated_info["qa_count"],
        "warnings": warnings,
        "trained": True,
        "training": train_res,
    }


def refresh_kpkg_from_web(core: Any, filename: str) -> dict[str, Any]:
    """Fetch authoritative technical updates for an existing .kpkg (filtered, never raw news clickbait) & synthesize."""
    cfg = core.config.get()
    inet_cfg = cfg["internet"]
    guard_cfg = cfg["guardrails"]
    if not inet_cfg.get("enabled", False):
        raise PermissionError("Online Mode must be ON to refresh a Knowledge Pack from the web.")

    kpkg_dir = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR))
    safe_fn = Path(filename).name
    target_path = kpkg_dir / safe_fn
    if not target_path.exists():
        raise ValueError(f"Knowledge Pack '{safe_fn}' not found.")

    info = read_kpkg_chapters(target_path)
    norm = normalize_topic_and_rigor(info["name"], depth="deep")
    core_subject = norm["core_subject"]
    top_kws = [k for k in (info.get("trigger_keywords") or []) if len(k) >= 4][:3]
    stamp = datetime.now().strftime("%Y-%m-%d")
    ch_spec = {
        "title": f"{core_subject}: Technical Update & Synthesis ({stamp})",
        "key_concepts": top_kws,
        "focus": f"Authoritative new technical developments, arXiv papers, specifications, and benchmarks for {core_subject}",
        "search_queries": [f"{core_subject} {' '.join(top_kws)} arXiv paper benchmark", f"{core_subject} specification architecture"],
    }
    hits, full_txt = _research_chapter_academic(core, ch_spec, core_subject, inet_cfg, guard_cfg)
    if not hits:
        raise ValueError(f"No authoritative academic/technical updates found for '{info['name']}'.")

    body, src = _author_dense_chapter(
        core,
        topic=info["name"],
        core_subject=core_subject,
        rigor=norm["rigor"],
        chapter=ch_spec,
        web_hits=hits[:4],
        full_page_text=full_txt,
        peer_connector_id="",
        inet_cfg=inet_cfg,
        guard_cfg=guard_cfg,
        sources_used=[],
    )
    return append_to_kpkg(
        core,
        title=ch_spec["title"],
        content=body,
        source=src,
        target_filename=safe_fn,
    )
