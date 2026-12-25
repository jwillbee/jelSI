"""Universal Deterministic Cognitive Control Gate for jelSI (jel Synaptic Intelligence).

Sits directly atop the local LLM and retrieval pipeline for ALL prompt types — not only
weather/location queries, but general factual lookups, technical research, coding, and
multi-step problem solving:
  1. Stage 1 — Goal & Constraint Contract (`analyze_prompt_goal`):
     Deterministically establishes what must be achieved before retrieval or inference:
     target entities/locations, calendar timeframes, required dimensions, and strict
     non-substitution rules.
  2. Stage 2 — Universal Evidence Relevance Gate & Multi-Strategy Fallback Escalator
     (`filter_sources_by_goal`, `escalate_retrieval_if_needed`):
     Verifies that retrieved sources actually cover the prompt's required entities/topic
     (quarantining off-entity noise such as Mission Beach / Curl Curl when asked about
     Virginia Beach, or unrelated articles on any general topic). When Plan A fails to
     yield entity-verified evidence, deterministically escalates to Plan B / Plan C
     (structured coordinate/NOAA modeling for location/marine, academic/arXiv/Wikipedia
     for technical/scientific topics, entity-locked alternative web engines + optional
     LLM proxy-query formulation for general queries).
  3. Stage 3 — Post-Generation Verification & Corrective Pass Gate
     (`verify_draft_against_goal`):
     Inspects the model's drafted answer against the Goal Contract and verified sources
     to catch wrong-entity substitutions, false refusals/punts when verified data IS
     available, or missed timeframe/constraints — triggering a targeted repair pass.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

_WEATHER_OR_SURF_RE = re.compile(
    r"\b(weather|forecast|temperature|temp|rain|snow|wind|humidity|uv\s+index|"
    r"surf(?:ing)?|swell|wave|waves|tide|tides|buoy|marine|rip\s+current|beach\s+conditions?)\b",
    re.IGNORECASE,
)

_SURF_MARINE_RE = re.compile(
    r"\b(surf(?:ing)?|swell|wave|waves|tide|tides|buoy|marine|beach\s+break|point\s+break|rip\s+current)\b",
    re.IGNORECASE,
)

_TECHNICAL_ACADEMIC_RE = re.compile(
    r"\b(algorithm|theorem|proof|paper|arxiv|rfc|specification|benchmark|latency|complexity|"
    r"compiler|kernel|cryptograph|encryption|post[- ]quantum|pqc|neural|transformer|llm|kubernetes|"
    r"rust|python|c\+\+|typescript|sql|database|consensus|raft|paxos|distributed)\b",
    re.IGNORECASE,
)

_TEMPORAL_START_RE = re.compile(
    r"^(?:this\s+coming|this|next|the\s+coming|the|upcoming|coming|on|over|during)?\s*"
    r"(?:weekend|week|today|tomorrow|tonight|morning|afternoon|evening|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d+\s+days?)\b",
    re.IGNORECASE,
)

_TEMPORAL_STRIP_RE = re.compile(
    r"\b(?:for\s+)?(?:this\s+coming|this|next|upcoming|coming|the\s+coming)\s+"
    r"(?:weekend|week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
    r"\b(?:for\s+)?(?:the\s+)?(?:next|past|last|coming|following)\s+\d+\s+(?:days?|weeks?|months?|years?|hours?)\b|"
    r"\b(?:today|tomorrow|tonight|right\s+now|currently|this\s+morning|this\s+afternoon|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)

_LEADING_FILLER_RE = re.compile(
    r"^(?:what'?s|what\s+is|what\s+are|how'?s|how\s+is|how\s+are|give\s+me|show\s+me|"
    r"tell\s+me|get|check|find|current|live|the|local|latest|today'?s|a|an)\s+",
    re.IGNORECASE,
)

_DOMAIN_WORDS_RE = re.compile(
    r"\b(?:weather|forecast|surf(?:ing)?|swell|wave|waves|tide|tides|marine|report|"
    r"conditions?|temperature|temps?|like|please|thanks?|going\s+to\s+be|looking)\b",
    re.IGNORECASE,
)

_GENERAL_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "into", "about", "what", "when",
    "where", "which", "how", "why", "who", "are", "was", "were", "have", "has", "been", "will",
    "can", "could", "should", "would", "not", "but", "use", "using", "used", "more", "most",
    "some", "also", "than", "then", "them", "their", "there", "these", "those", "only", "just",
    "very", "give", "show", "showing", "tell", "find", "check", "latest", "current", "today", "tomorrow",
    "weekend", "coming", "next", "week", "please", "thanks", "explain", "describe", "compare",
    "list", "help", "need", "want", "make", "create", "build", "generate", "draw", "plot", "display",
    "displaying", "visualizing", "illustrating", "plotting", "charting", "comparing", "depicting",
    "chart", "graph", "table", "report", "document", "slide", "slides", "deck", "spreadsheet",
    "decade", "decades", "year", "years", "last", "past", "over", "time", "versus", "data",
    "information", "results", "does", "did", "doing", "get",
}

_US_STATE_MAP = {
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

_FOREIGN_SURF_SPOTS = (
    "mission beach", "curl curl", "bondi", "byron bay", "snapper rocks", "bells beach",
    "pipeline", "waimea", "nazare", "hossegor", "uluwatu", "jeffreys bay", "trestles",
    "huntington beach", "malibu", "santa cruz", "mavericks", "rincon", "cocoa beach",
    "fletcher cove", "ocean beach", "pacific beach", "la jolla", "gold coast", "manly beach",
)


def extract_location_robust(query: str) -> str:
    """Accurately extract geographic location even when temporal phrases or trailing chart clauses appear."""
    q = re.sub(r"[?!]+$", "", (query or "").strip())
    if not q:
        return ""

    _NON_GEO_RE = re.compile(
        r"\b(?:high|low|heights?|values?|data|chart|graph|table|axis|series|results?|forecast|"
        r"years?|months?|weeks?|days?|hours?|metrics?|temperatures?|dates?|same|each|previous|historical|last|past|prior|"
        r"comparison|differences?|trends?|levels?|line|bar|plot|weather|surf)\b",
        re.IGNORECASE,
    )

    def _extract_from_clause(clause: str) -> list[str]:
        found: list[str] = []
        prep_matches = list(re.finditer(r"\b(?:in|for|at|near|around)\s+", clause, re.IGNORECASE))
        for idx, m in enumerate(prep_matches):
            start = m.end()
            end = prep_matches[idx + 1].start() if (idx + 1) < len(prep_matches) else len(clause)
            seg = clause[start:end]
            seg = re.split(
                r"[?!;\n]|\.\s+|\b(?:and\s+|then\s+|please\s+)?(?:generate|create|make|build|draw|plot|show|display|chart|graph|export|save|give\s+me)\b",
                seg,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            seg = seg.strip(" ,.;:-")
            if not seg:
                continue
            if _TEMPORAL_START_RE.match(seg):
                stripped_seg = _TEMPORAL_STRIP_RE.sub(" ", seg)
                stripped_seg = _DOMAIN_WORDS_RE.sub(" ", stripped_seg)
                stripped_seg = re.sub(r"\s+", " ", stripped_seg).strip(" ,.;:-")
                if len(stripped_seg) >= 3 and not _NON_GEO_RE.search(stripped_seg):
                    num_probe = re.sub(r"\b(?:and|or|to|through|vs)\b", " ", stripped_seg, flags=re.IGNORECASE)
                    if not re.fullmatch(r"[\d\s,\-]+", num_probe.strip()):
                        found.append(stripped_seg)
                continue
            cleaned = _TEMPORAL_STRIP_RE.sub(" ", seg)
            cleaned = _DOMAIN_WORDS_RE.sub(" ", cleaned)
            cleaned = re.sub(r"\b(?:and|the|to|be)\b$", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
            if not cleaned or _NON_GEO_RE.search(cleaned):
                continue
            # Reject year ranges like "2024 and 2025", "2023-2025", "2024, 2025"
            num_probe = re.sub(r"\b(?:and|or|to|through|vs|between)\b", " ", cleaned, flags=re.IGNORECASE)
            if re.fullmatch(r"[\d\s,\-/]+", num_probe.strip()):
                continue
            if len(cleaned) >= 2:
                found.append(cleaned)
        return found

    # Prefer a valid location found in the primary sentence before trailing chart/historical clauses
    clauses = [c.strip() for c in re.split(r"[?!;\n]+|\.\s+", q) if c.strip()]
    for clause in clauses:
        cands = _extract_from_clause(clause)
        if cands:
            return cands[-1][:64]

    cands = _extract_from_clause(q)
    if cands:
        return cands[0][:64]

    fallback = _TEMPORAL_STRIP_RE.sub(" ", q)
    for _ in range(3):
        fallback = _LEADING_FILLER_RE.sub("", fallback).strip()
    fallback = _DOMAIN_WORDS_RE.sub(" ", fallback)
    fallback = re.sub(r"\b(?:in|for|at|near|around|on|of)\b", " ", fallback, flags=re.IGNORECASE)
    fallback = re.sub(r"[?!.:;]+", " ", fallback)
    fallback = re.sub(r"\s+", " ", fallback).strip(" ,-")
    if _NON_GEO_RE.search(fallback) or re.search(r"\b(?:regenerate|create|generate|plot)\b", fallback, re.IGNORECASE):
        return ""
    return fallback[:64]


def extract_required_entities(prompt: str) -> list[str]:
    """Domain-agnostic extractor of mandatory entities/identifiers (quoted terms, capitalized names, versions, key nouns)."""
    entities: list[str] = []
    p = (prompt or "").strip()

    # 1. Explicitly quoted entities
    for qm in re.findall(r'["\']([^"\']{2,50})["\']', p):
        v = qm.strip().lower()
        if v and v not in entities:
            entities.append(v)

    # 2. Multi-word capitalized proper noun phrases (excluding sentence start word alone)
    for pm in re.findall(r"\b([A-Z][a-zA-Z0-9.+-]*(?:\s+[A-Z][a-zA-Z0-9.+-]*)+)\b", p):
        v = pm.strip().lower()
        if v and v not in entities and v not in _GENERAL_STOPWORDS:
            entities.append(v)

    # 3. Technical identifiers, versioned names, acronyms (e.g., PySide6, Qwen3, CUDA, RFC9110, AES-256)
    for tm in re.findall(r"\b(?:[A-Z]{2,}[0-9-]*|[A-Za-z]+\d+(?:\.\d+)*|[A-Za-z]+-[A-Za-z0-9]+)\b", p):
        v = tm.strip().lower()
        if len(v) >= 2 and v not in entities and v not in _GENERAL_STOPWORDS:
            entities.append(v)

    # 4. Distinctive lowercase content tokens if no strong proper/technical entities were found
    if not entities:
        toks = [t.lower() for t in re.findall(r"[a-zA-Z0-9]{4,}", p) if t.lower() not in _GENERAL_STOPWORDS]
        for t in toks[:4]:
            if t not in entities:
                entities.append(t)

    return entities[:6]


def resolve_timeframe_dates(query: str, today: date | None = None) -> dict[str, Any]:
    """Resolve natural timeframe phrases ('this coming weekend', 'tomorrow', 'Saturday') into ISO dates."""
    ref = today or datetime.now().date()
    ql = (query or "").lower()
    target_dates: list[str] = []
    label = ""

    if re.search(r"\b(?:this\s+coming\s+weekend|this\s+weekend|upcoming\s+weekend|coming\s+weekend|the\s+weekend)\b", ql):
        days_to_sat = (5 - ref.weekday()) % 7
        sat = ref + timedelta(days=days_to_sat)
        sun = sat + timedelta(days=1)
        target_dates = [sat.isoformat(), sun.isoformat()]
        label = f"Weekend ({sat.strftime('%A %b %d')} – {sun.strftime('%A %b %d, %Y')})"
    elif re.search(r"\bnext\s+weekend\b", ql):
        days_to_sat = ((5 - ref.weekday()) % 7) + 7
        sat = ref + timedelta(days=days_to_sat)
        sun = sat + timedelta(days=1)
        target_dates = [sat.isoformat(), sun.isoformat()]
        label = f"Next Weekend ({sat.strftime('%A %b %d')} – {sun.strftime('%A %b %d, %Y')})"
    elif re.search(r"\btomorrow\b", ql):
        tmr = ref + timedelta(days=1)
        target_dates = [tmr.isoformat()]
        label = tmr.strftime("%A %b %d, %Y")
    elif re.search(r"\btoday|tonight|right\s+now\b", ql):
        target_dates = [ref.isoformat()]
        label = ref.strftime("%A %b %d, %Y")
    else:
        day_names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for idx, dname in enumerate(day_names):
            if re.search(rf"\b{dname}\b", ql):
                delta = (idx - ref.weekday()) % 7
                d_obj = ref + timedelta(days=delta)
                target_dates.append(d_obj.isoformat())
        if target_dates:
            label = ", ".join(date.fromisoformat(d).strftime("%A %b %d") for d in target_dates)

    return {"label": label, "dates": target_dates, "today": ref.isoformat()}


_DELIVERABLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("whitepaper", re.compile(r"\b(?:white\s*paper|whitepaper|technical\s+paper|position\s+paper)\b", re.IGNORECASE)),
    ("presentation", re.compile(r"\b(?:slide\s*deck|pitch\s*deck|presentation|\d+\s*[-]?\s*slides?)\b", re.IGNORECASE)),
    ("technical_report", re.compile(r"\b(?:comprehensive\s+report|executive\s+report|deep[- ]dive|technical\s+brief|proposal|specification|study|documentation)\b", re.IGNORECASE)),
    ("comparison", re.compile(r"\b(?:compare|comparison|differences?\s+and\s+(?:key\s+)?advantages?|versus|\bvs\.?\b|outperform|competing\s+products?)\b", re.IGNORECASE)),
    ("architecture", re.compile(r"\b(?:architecture|system\s+design|functionality\s+and\s+architecture|workflow|topology|protocol)\b", re.IGNORECASE)),
    ("tutorial", re.compile(r"\b(?:step[- ]by[- ]step|tutorial|guide|walkthrough|how\s+to\s+build)\b", re.IGNORECASE)),
    ("code", re.compile(r"\b(?:write\s+(?:a\s+)?(?:script|function|class|module|program|app)|implement\s+|debug\s+|refactor\s+)\b", re.IGNORECASE)),
]


def extract_prompt_sub_requirements(prompt: str) -> list[str]:
    """Deterministically decompose multi-part prompts into explicit required topics/clauses."""
    p = (prompt or "").strip()
    if not p:
        return []
    reqs: list[str] = []

    # 1. Explicit numbered items (1. ... 2. ... 3. ...) or bullet lines inside <requirements>
    numbered = re.findall(r"(?:^|\n)\s*(?:\d+[.)]|[-*•])\s+([^\n]{8,220})", p)
    if len(numbered) >= 2:
        for item in numbered[:8]:
            clean = re.sub(r"</?[a-z_][^>]*>", "", item).strip(" .;-")
            if len(clean) >= 8 and clean not in reqs:
                reqs.append(clean)
        if len(reqs) >= 2:
            return reqs

    # 2. Multi-clause prose prompts (e.g., "explaining A, B, and exploring C")
    # Strip leading command wrapper ("Generate a 5-page whitepaper document, ...")
    body = re.sub(
        r"^(?:please\s+)?(?:generate|create|write|build|draft|prepare|produce|design|make)\s+(?:a\s+|an\s+|the\s+)?"
        r"(?:\d+\s*[-]?\s*(?:page|slide|section|chapter)s?\s+)?(?:white\s*paper|whitepaper|document|report|brief|presentation|slide\s*deck|article|essay|guide|overview)?\s*(?:document)?\s*[,:\-]?\s*",
        "",
        p,
        flags=re.IGNORECASE,
    ).strip()
    clauses = re.split(r"(?:,\s+and\s+|\s+and\s+(?:exploring|comparing|showing|highlighting|analyzing|discussing|covering|explaining|evaluating)\s+|,\s+|;\s+)", body, flags=re.IGNORECASE)
    for cl in clauses:
        clean = re.sub(r"^(?:explaining|exploring|comparing|showing|highlighting|analyzing|discussing|covering|evaluating|detailing|that\s+explains?|which\s+covers?|about|on|the)\s+", "", cl.strip(), flags=re.IGNORECASE)
        clean = re.sub(r"</?[a-z_][^>]*>", "", clean).strip(" .;-")
        if len(clean) >= 12 and clean.lower() not in {r.lower() for r in reqs}:
            reqs.append(clean[:180])
    return reqs[:6]


def filter_knowledge_hits_by_goal(
    prompt: str,
    hits: list[dict[str, Any]],
    *,
    min_overlap: int = 2,
) -> list[dict[str, Any]]:
    """Universal relevance gate preventing unrelated .kpkg / RAG chunks (e.g. Roblox/Compilers) from leaking into ANY prompt."""
    if not hits:
        return []
    extra_stops = _GENERAL_STOPWORDS | {
        "slide", "slides", "page", "pages", "whitepaper", "document", "report", "presentation",
        "deck", "chart", "charts", "graph", "graphs", "workflow", "diagram", "benefits", "features",
        "differences", "advantages", "industry", "space", "products", "competing", "functionality",
        "architecture", "generate", "explaining", "exploring", "overview", "summary", "future",
        "introducing", "introduction", "system", "model", "models",
    }
    q_tokens = {
        t.lower()
        for t in re.findall(r"[a-zA-Z0-9]{3,}", prompt or "")
        if t.lower() not in extra_stops
    }
    if not q_tokens:
        return []
    req_matches = min(min_overlap, len(q_tokens))
    kept: list[dict[str, Any]] = []
    for h in hits:
        blob = f"{h.get('doc_title', '')} {h.get('content', '')}".lower()
        overlap = sum(1 for tok in q_tokens if tok in blob)
        if overlap >= req_matches:
            kept.append(h)
    return kept


def detect_response_truncation(text: str) -> dict[str, Any]:
    """System-wide detector for mid-sentence, mid-table, or unclosed-code-block cutoffs."""
    raw = (text or "").strip()
    if not raw:
        return {"truncated": False, "reason": ""}

    # 1. Unclosed Markdown code fence (check regardless of length!)
    if raw.count("```") % 2 == 1:
        return {"truncated": True, "reason": "unclosed code block"}

    lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return {"truncated": False, "reason": ""}
    last = lines[-1].strip()

    # 2. Cut off inside a Markdown table (mismatched pipe count vs header row)
    if last.startswith("|"):
        tbl_lines = [ln.strip() for ln in lines[-12:] if ln.strip().startswith("|")]
        if len(tbl_lines) >= 2:
            hdr_pipes = tbl_lines[0].count("|")
            if last.count("|") < hdr_pipes or not last.endswith("|"):
                return {"truncated": True, "reason": "incomplete markdown table row"}

    if len(raw) < 120:
        return {"truncated": False, "reason": ""}

    # 3. Trailing dangling connector/preposition/article or mid-word/mid-bold cutoff
    if re.search(r"\b(?:and|or|but|with|for|of|to|in|on|by|from|over|into|using|including|such\s+as|local|the|a|an)$", last, re.IGNORECASE):
        return {"truncated": True, "reason": "ended mid-phrase"}
    if last.count("**") % 2 == 1:
        return {"truncated": True, "reason": "unclosed bold marker"}
    if re.search(r"[,;:\-\(]$", last) and not last.endswith("---"):
        return {"truncated": True, "reason": "ended mid-clause"}

    # 4. Response ending without terminal punctuation (allow headings, tables, code fences, emojis, and email sign-offs)
    _ends_emoji = bool(last) and ord(last[-1]) >= 0x2600
    _is_signoff = len(last) <= 32 and len(lines) >= 2 and bool(re.search(r"[,.!?]$", lines[-2].strip()))
    if len(raw) >= 180 and not last.startswith(("#", "|", "```")) and not _ends_emoji and not _is_signoff and not re.search(r"[.!?\"'\)\]\*`>]$", last):
        return {"truncated": True, "reason": "ended mid-sentence"}

    return {"truncated": False, "reason": ""}


@dataclass
class GoalContract:
    """Structured deterministic goal representation sitting atop the LLM for ALL prompts."""

    goal_type: str  # location_forecast | technical_research | general_lookup | longform_synthesis | general
    target_location: str = ""
    location_tokens: list[str] = field(default_factory=list)
    timeframe_label: str = ""
    target_dates: list[str] = field(default_factory=list)
    wants_marine_surf: bool = False
    is_technical: bool = False
    deliverable_kind: str = "general"
    requested_pages: int | None = None
    requested_slides: int | None = None
    sub_requirements: list[str] = field(default_factory=list)
    recommended_max_tokens: int = 1024
    required_entities: list[str] = field(default_factory=list)
    forbidden_substitutions: list[str] = field(default_factory=list)
    clarity_directive: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_type": self.goal_type,
            "target_location": self.target_location,
            "timeframe_label": self.timeframe_label,
            "target_dates": self.target_dates,
            "wants_marine_surf": self.wants_marine_surf,
            "is_technical": self.is_technical,
            "deliverable_kind": self.deliverable_kind,
            "requested_pages": self.requested_pages,
            "requested_slides": self.requested_slides,
            "sub_requirements": self.sub_requirements,
            "recommended_max_tokens": self.recommended_max_tokens,
            "required_entities": self.required_entities,
        }


def analyze_prompt_goal(prompt: str, today: date | None = None) -> GoalContract:
    """Stage 1 Gate: deterministically establish comprehension, format, sub-requirements & token budget for ANY prompt."""
    p = (prompt or "").strip()
    is_wx = bool(_WEATHER_OR_SURF_RE.search(p))
    is_surf = bool(_SURF_MARINE_RE.search(p))
    is_tech = bool(_TECHNICAL_ACADEMIC_RE.search(p))
    tf = resolve_timeframe_dates(p, today=today)

    # Detect deliverable genre, requested pages/slides, and explicit sub-requirements
    deliverable_kind = "general"
    for dkind, rx in _DELIVERABLE_PATTERNS:
        if rx.search(p):
            deliverable_kind = dkind
            break

    pg_m = re.search(r"\b(\d{1,2})\s*[-]?\s*pages?\b", p, re.IGNORECASE)
    requested_pages = max(2, min(12, int(pg_m.group(1)))) if pg_m else None
    sl_m = re.search(r"\b(\d{1,2})\s*[-]?\s*slides?\b", p, re.IGNORECASE)
    requested_slides = max(3, min(14, int(sl_m.group(1)))) if sl_m else None
    sub_reqs = extract_prompt_sub_requirements(p)

    # Dynamic token budget so long-form / multi-part answers never starve at 1024 tokens
    rec_tokens = 1024
    if deliverable_kind in ("whitepaper", "technical_report") or (requested_pages and requested_pages >= 3):
        rec_tokens = 2600
    elif deliverable_kind in ("presentation", "architecture", "comparison", "tutorial") or len(sub_reqs) >= 3:
        rec_tokens = 2048
    elif len(sub_reqs) == 2 or is_tech:
        rec_tokens = 1536

    if is_wx:
        loc = extract_location_robust(p)
        loc_clean = loc.lower().strip()
        tokens = [t for t in re.findall(r"[a-z0-9]{2,}", loc_clean) if t not in ("the", "of", "in", "at")]
        for tok in list(tokens):
            if tok.upper() in _US_STATE_MAP:
                tokens.append(_US_STATE_MAP[tok.upper()].lower())

        required = [loc_clean] if loc_clean else []
        forbidden = [spot for spot in _FOREIGN_SURF_SPOTS if spot not in loc_clean]
        tf_line = f"Target Timeframe: {tf['label']} ({', '.join(tf['dates'])})." if tf["label"] else "Target Timeframe: Current & upcoming forecast."
        surf_note = (
            "Synthesize an actionable surf forecast from verified marine swell (wave height, period, direction), "
            "wind speed/direction, and coastal weather modeling — deriving the prediction from meteorological/marine data "
            "even when a commercial surf blog is unavailable."
            if is_surf
            else "Report verified temperature, wind, precipitation, and conditions for the exact requested dates."
        )
        directive = (
            "[COGNITIVE GOAL CONTRACT — LOCATION & REAL-TIME FORECAST]\n"
            f"- Primary Objective: Answer accurately for **{loc or 'the requested location'}**.\n"
            f"- {tf_line}\n"
            f"- Analytical Method: {surf_note}\n"
            f"- HARD CONSTRAINT: NEVER substitute data from an unrelated city, beach, or region. "
            f"If direct reports are absent, reason explicitly from official meteorological/marine proxy data for {loc or 'the requested location'}."
        )
        return GoalContract(
            goal_type="location_forecast",
            target_location=loc,
            location_tokens=sorted(set(tokens)),
            timeframe_label=tf["label"],
            target_dates=tf["dates"],
            wants_marine_surf=is_surf,
            is_technical=is_tech,
            required_entities=required,
            forbidden_substitutions=forbidden,
            clarity_directive=directive,
        )

    entities = extract_required_entities(p)
    is_longform_doc = deliverable_kind in ("whitepaper", "technical_report", "presentation") or bool(requested_pages or requested_slides)
    goal_type = "longform_synthesis" if is_longform_doc else ("technical_research" if is_tech else "general_lookup")
    ent_str = ", ".join(entities) if entities else "the exact subject requested"
    tf_line = f"- Target Timeframe: {tf['label']} ({', '.join(tf['dates'])}).\n" if tf["label"] else ""

    format_rules = ""
    if deliverable_kind == "whitepaper":
        pg_hint = f"{requested_pages} substantive sections (~1 page each)" if requested_pages else "5 substantive sections"
        format_rules = (
            f"- Deliverable Format: Authoritative Technical Whitepaper structured into {pg_hint} using Markdown headings (`## 1. ...`, `## 2. ...`). "
            "Write deep, cohesive analytical prose paragraphs (NOT shallow slide bullets and NOT `<slide>` tags). "
            "Do NOT imitate the formatting style of earlier unrelated turns in conversation history.\n"
        )
    elif deliverable_kind == "technical_report":
        format_rules = (
            "- Deliverable Format: Structured executive technical report using clear `##` headings, analytical paragraphs, concrete metrics, and comparison tables where appropriate.\n"
        )
    elif deliverable_kind == "presentation":
        sl_hint = f"EXACTLY {requested_slides} slides" if requested_slides else "concise, well-paced slides"
        format_rules = f"- Deliverable Format: Structured slide outline ({sl_hint}) with crisp slide titles, takeaways, and comparison tables/visual recommendations.\n"
    elif deliverable_kind in ("comparison", "architecture"):
        format_rules = (
            "- Deliverable Format: Thorough technical breakdown with clear `##` headings, concrete mechanisms/trade-offs, and a structured Markdown comparison table.\n"
        )

    req_block = ""
    if sub_reqs:
        req_lines = "\n".join(f"  {i + 1}. {r}" for i, r in enumerate(sub_reqs))
        req_block = f"- MANDATORY SUB-REQUIREMENTS (address EVERY item thoroughly in full depth):\n{req_lines}\n"

    directive = (
        "[COGNITIVE GOAL & COMPREHENSION CONTRACT]\n"
        f"- Primary Objective: Directly, thoroughly, and accurately satisfy the user's request regarding: {ent_str}.\n"
        f"{tf_line}"
        f"{format_rules}"
        f"{req_block}"
        "- Verification & Grounding Rule: Ground claims strictly in verified facts matching the requested subject. "
        "NEVER substitute facts from an unrelated entity, location, product, or unrelated Knowledge Pack. "
        "Complete every section and table fully without cutting off mid-thought."
    )
    return GoalContract(
        goal_type=goal_type,
        timeframe_label=tf["label"],
        target_dates=tf["dates"],
        is_technical=is_tech,
        deliverable_kind=deliverable_kind,
        requested_pages=requested_pages,
        requested_slides=requested_slides,
        sub_requirements=sub_reqs,
        recommended_max_tokens=rec_tokens,
        required_entities=entities,
        clarity_directive=directive,
    )


def filter_sources_by_goal(
    goal: GoalContract,
    sources: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Stage 2 Gate: universal entity/topic relevance filter separating verified evidence from off-topic noise."""
    if not sources:
        return [], []

    if goal.goal_type == "location_forecast" and goal.target_location:
        loc_l = goal.target_location.lower()
        core_tokens = [t for t in re.findall(r"[a-z]{3,}", loc_l) if t not in ("beach", "city", "bay", "island", "north", "south", "east", "west")]
        if not core_tokens:
            core_tokens = [t for t in re.findall(r"[a-z]{3,}", loc_l)]
        verified: list[dict[str, str]] = []
        rejected: list[dict[str, str]] = []
        for src in sources:
            blob = f"{src.get('title', '')} {src.get('url', '')} {src.get('snippet', '')}".lower()
            is_structured = any(dom in str(src.get("url", "")).lower() for dom in ("open-meteo.com", "weather.gov", "ndbc.noaa.gov", "tidesandcurrents.noaa.gov", "fred.stlouisfed.org"))
            has_exact = loc_l in blob
            has_core = bool(core_tokens) and all(tok in blob for tok in core_tokens)
            if has_exact or has_core or (is_structured and any(tok in blob for tok in (core_tokens or [loc_l]))):
                verified.append(src)
            else:
                rejected.append(src)
        return verified, rejected

    # General domain entity-coverage gate: reject results with ZERO overlap with required entities
    if not goal.required_entities:
        return list(sources), []

    ent_tokens: list[str] = []
    for ent in goal.required_entities:
        ent_tokens.extend(t for t in re.findall(r"[a-z0-9]{3,}", ent.lower()) if t not in _GENERAL_STOPWORDS)
    ent_tokens = list(dict.fromkeys(ent_tokens))
    if not ent_tokens:
        return list(sources), []

    verified = []
    rejected = []
    for src in sources:
        url_l = str(src.get("url", "")).lower()
        is_tier1_api = any(dom in url_l for dom in ("fred.stlouisfed.org", "tidesandcurrents.noaa.gov", "weather.gov", "open-meteo.com"))
        blob = f"{src.get('title', '')} {url_l} {src.get('snippet', '')}".lower()
        if is_tier1_api or any(tok in blob for tok in ent_tokens):
            verified.append(src)
        else:
            rejected.append(src)
    return verified, rejected


def build_fallback_queries(goal: GoalContract, original_query: str) -> list[str]:
    """Generate deterministic Plan B / Plan C alternative queries when Plan A fails the Evidence Gate."""
    alts: list[str] = []
    if goal.goal_type == "location_forecast" and goal.target_location:
        loc = goal.target_location
        if goal.wants_marine_surf:
            alts.append(f'"{loc}" NOAA marine swell wave wind forecast')
            alts.append(f'"{loc}" coastal weather wind direction buoy observations')
        else:
            alts.append(f'"{loc}" NOAA national weather service forecast')
        return alts

    if goal.required_entities:
        quoted = " ".join(f'"{e}"' if " " in e else e for e in goal.required_entities[:2])
        if goal.is_technical:
            alts.append(f"{quoted} specification documentation benchmark")
            alts.append(f"{quoted} technical reference implementation")
        else:
            core_words = [w for w in re.findall(r"[a-zA-Z0-9]{4,}", original_query) if w.lower() not in _GENERAL_STOPWORDS]
            extra = " ".join(core_words[:3])
            alts.append(f"{quoted} {extra} official data".strip())
    return alts[:2]


def escalate_web_search(
    web_gateway: Any,
    query: str,
    goal: GoalContract,
    initial_sources: list[dict[str, str]],
    internet_cfg: dict[str, Any],
    guard_cfg: dict[str, Any],
    *,
    llm_engine: Any = None,
    neural_scorer: Any = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Universal Stage 2 Gate + Adaptive Multi-Strategy Fallback Escalator for ANY query type."""
    verified, rejected = filter_sources_by_goal(goal, initial_sources)
    trace: dict[str, Any] = {
        "goal_type": goal.goal_type,
        "required_entities": goal.required_entities,
        "initial_count": len(initial_sources),
        "rejected_irrelevant": len(rejected),
        "escalations": [],
    }

    if verified:
        trace["verified_count"] = len(verified)
        return verified, trace

    if not internet_cfg.get("enabled", False):
        trace["verified_count"] = 0
        return [], trace

    # Escalation 1: Academic/Technical primary sources when technical query got zero verified web hits
    if goal.is_technical and hasattr(web_gateway, "search_academic"):
        try:
            acad_hits = web_gateway.search_academic(query, internet_cfg, guard_cfg, max_results=5)
            v_acad, _ = filter_sources_by_goal(goal, acad_hits)
            trace["escalations"].append({"strategy": "academic_primary_sources", "found": len(v_acad)})
            if v_acad:
                trace["verified_count"] = len(v_acad)
                return v_acad[:5], trace
        except Exception:
            pass

    # Escalation 2: Deterministic alternative proxy/entity-locked queries
    for alt_q in build_fallback_queries(goal, query):
        try:
            alt_hits = web_gateway.search(alt_q, internet_cfg, guard_cfg, max_results=4, neural_scorer=neural_scorer)
            v_alt, _ = filter_sources_by_goal(goal, alt_hits)
            trace["escalations"].append({"strategy": f"fallback_query:{alt_q[:60]}", "found": len(v_alt)})
            if v_alt:
                trace["verified_count"] = len(v_alt)
                return v_alt[:5], trace
        except Exception:
            continue

    # Escalation 3: Ask the local LLM (if awake) for ONE creative alternative proxy-data query (general intelligence fallback!)
    if llm_engine and getattr(llm_engine, "is_running", lambda: False)():
        try:
            model_l = (llm_engine.status().get("active_model") or "").lower()
            no_think = "\n/no_think" if ("qwen3" in model_l or "qwen-3" in model_l) else ""
            alt_prompt = (
                f"Direct web search failed to find verified results for: '{query}'.\n"
                f"Required target entities: {goal.required_entities or ['same subject']}.\n"
                "Think of ONE smarter alternative primary/proxy data search query (e.g., official agency data, "
                "underlying meteorological/financial/technical source, or canonical documentation) that will answer this accurately.\n"
                "Return ONLY the raw search query string (4 to 10 words, no quotes or explanation)."
                + no_think
            )
            r = llm_engine.chat_completion(
                [
                    {"role": "system", "content": "Output ONE concise fallback web search query string only."},
                    {"role": "user", "content": alt_prompt},
                ],
                temperature=0.2,
                max_tokens=36,
            )
            llm_alt_q = re.sub(r'["\n\r]+', " ", str(r.get("content") or "")).strip()[:100]
            if llm_alt_q and len(llm_alt_q) >= 6:
                llm_hits = web_gateway.search(llm_alt_q, internet_cfg, guard_cfg, max_results=4, neural_scorer=neural_scorer)
                v_llm, _ = filter_sources_by_goal(goal, llm_hits)
                trace["escalations"].append({"strategy": f"llm_proxy_query:{llm_alt_q[:60]}", "found": len(v_llm)})
                if v_llm:
                    trace["verified_count"] = len(v_llm)
                    return v_llm[:5], trace
        except Exception:
            pass

    trace["verified_count"] = 0
    return [], trace


def _extract_source_domain(url: str) -> str:
    m = re.match(r"^https?://([^/?#]+)", str(url or "").strip(), re.IGNORECASE)
    if not m:
        return ""
    host = m.group(1).lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def _extract_salient_facts(text: str) -> list[str]:
    """Pull concrete verifiable claims (numbers+units, years/dates, versioned identifiers) from source text."""
    s = str(text or "")
    facts: list[str] = []
    for pat in (
        r"\b\d+(?:\.\d+)?\s*(?:%|ms|sec|s|GB|MB|KB|TB|ft|mph|kts?|knots?|°[CF]|GHz|MHz|tok/s|bits?)\b",
        r"\b(?:19|20)\d{2}(?:-\d{2}-\d{2})?\b",
        r"\b(?:FIPS\s*\d+|RFC\s*\d+|v\d+\.\d+(?:\.\d+)?)\b",
    ):
        for hit in re.findall(pat, s, flags=re.IGNORECASE):
            clean = hit.strip()
            if clean.lower() not in {f.lower() for f in facts}:
                facts.append(clean)
            if len(facts) >= 10:
                return facts
    return facts


def run_verified_research_pipeline(
    web_gateway: Any,
    query: str,
    goal: GoalContract,
    initial_sources: list[dict[str, str]],
    internet_cfg: dict[str, Any],
    guard_cfg: dict[str, Any],
    *,
    llm_engine: Any = None,
    neural_scorer: Any = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Multi-Step Research Pipeline: Search/Escalate -> Deep Read -> 2nd-Source Corroboration -> Provenance Tagging."""
    verified, trace = escalate_web_search(
        web_gateway,
        query,
        goal,
        initial_sources,
        internet_cfg,
        guard_cfg,
        llm_engine=llm_engine,
        neural_scorer=neural_scorer,
    )
    if not verified or not internet_cfg.get("enabled", False):
        trace["corroboration"] = {"distinct_domains": [], "corroborated": False, "corroborated_facts": []}
        return verified, trace

    # Step 2: Second-Source Corroboration Search if all hits came from only ONE domain
    domains_seen = {_extract_source_domain(s.get("url", "")) for s in verified if _extract_source_domain(s.get("url", ""))}
    if len(domains_seen) < 2 and hasattr(web_gateway, "search"):
        primary_dom = next(iter(domains_seen), "")
        ent_focus = " ".join(goal.required_entities[:2]) if goal.required_entities else query[:70]
        corr_q = f"{ent_focus} {goal.target_location}".strip() if goal.target_location else f"{ent_focus} independent verification data"
        try:
            extra_hits = web_gateway.search(corr_q, internet_cfg, guard_cfg, max_results=5, neural_scorer=neural_scorer)
            v_extra, _ = filter_sources_by_goal(goal, extra_hits)
            added_second = 0
            for eh in v_extra:
                eh_dom = _extract_source_domain(eh.get("url", ""))
                if eh_dom and eh_dom != primary_dom and all(eh.get("url") != x.get("url") for x in verified):
                    verified.append(eh)
                    domains_seen.add(eh_dom)
                    added_second += 1
                    if len(domains_seen) >= 3 or len(verified) >= 6:
                        break
            trace.setdefault("escalations", []).append({"strategy": "second_source_corroboration", "added_independent": added_second})
        except Exception:
            pass

    # Step 3: Deep Page Read on top 2 distinct domains when search snippets are thin (< 420 chars)
    if hasattr(web_gateway, "fetch_url") and int(internet_cfg.get("deep_research_hops", 2) or 1) >= 2:
        fetched_doms: set[str] = set()
        for src in verified[:4]:
            url = str(src.get("url", "")).strip()
            dom = _extract_source_domain(url)
            if not url or not dom or dom in fetched_doms:
                continue
            if len(str(src.get("snippet", ""))) < 420:
                try:
                    page = web_gateway.fetch_url(url, internet_cfg, guard_cfg, query_hint=query, neural_scorer=neural_scorer)
                    rich = str(page.get("ranked_excerpt") or page.get("text", "")[:1400]).strip()
                    if len(rich) > len(str(src.get("snippet", ""))):
                        src["snippet"] = rich[:1500]
                        fetched_doms.add(dom)
                except Exception:
                    pass
            if len(fetched_doms) >= 2:
                break

    # Step 4: Cross-check extracted facts across independent domains & tag provenance
    facts_by_domain: dict[str, set[str]] = {}
    for src in verified:
        dom = _extract_source_domain(src.get("url", "")) or f"src_{id(src)}"
        src["domain"] = dom
        s_facts = _extract_salient_facts(src.get("snippet", ""))
        src["extracted_facts"] = s_facts
        facts_by_domain.setdefault(dom, set()).update(f.lower() for f in s_facts)

    corroborated_facts: list[str] = []
    all_fact_lows = set().union(*facts_by_domain.values()) if facts_by_domain else set()
    for fl in sorted(all_fact_lows):
        supporting_doms = [d for d, fset in facts_by_domain.items() if fl in fset]
        if len(supporting_doms) >= 2:
            corroborated_facts.append(fl)

    multi_domain = len(domains_seen) >= 2
    for src in verified:
        src["corroboration_status"] = "corroborated_multi_source" if multi_domain else "single_source"

    trace["verified_count"] = len(verified)
    trace["corroboration"] = {
        "distinct_domains": sorted(domains_seen),
        "corroborated": multi_domain,
        "corroborated_facts": corroborated_facts[:8],
        "status": "corroborated_multi_source" if multi_domain else "single_source_uncorroborated",
    }
    return verified[:6], trace


def verify_draft_against_goal(
    goal: GoalContract,
    draft: str,
    verified_sources: list[dict[str, str]],
) -> dict[str, Any]:
    """Stage 3 Gate: universal post-generation verification catching wrong-entity drift, false punts & omissions."""
    d_low = (draft or "").lower()
    defects: list[str] = []

    # 1. Wrong-location / off-entity substitution check
    if goal.forbidden_substitutions:
        wrong_spots = [spot for spot in goal.forbidden_substitutions if spot in d_low]
        if wrong_spots:
            defects.append(f"substituted unrelated location(s): {', '.join(wrong_spots[:3])}")

    # 2. Universal false-punt check (claims data is missing when verified evidence IS right in context!)
    if verified_sources and re.search(
        r"\b(not\s+available\s+in\s+the\s+provided\s+data|no\s+(?:surf|weather|live)\s+data\s+(?:is\s+)?available|"
        r"cannot\s+provide\s+a\s+forecast|i\s+do\s+not\s+have\s+access\s+to\s+real[- ]time|"
        r"check\s+(?:surfline|a\s+dedicated\s+surf\s+forecasting))\b",
        d_low,
    ):
        defects.append("falsely punted despite verified live data in context")

    # 3. Requested timeframe coverage check (e.g., weekend = Saturday / Sunday)
    if goal.target_dates and len(goal.target_dates) == 2 and "weekend" in goal.timeframe_label.lower():
        if "saturday" not in d_low and "sunday" not in d_low:
            defects.append(f"omitted requested weekend dates ({goal.timeframe_label})")

    # 4. System-wide format-bleed check (e.g., user requested a whitepaper, model copied `<slide N:` from earlier turn)
    if goal.deliverable_kind == "whitepaper" and re.search(r"<\s*slide\s*\d+", d_low):
        defects.append("output used slide markup instead of whitepaper prose sections")

    # 5. System-wide sub-requirement coverage check (ensure multi-part prompts aren't half-answered!)
    if len(goal.sub_requirements) >= 2 and len(d_low) >= 40:
        req_token_sets = [
            {t for t in re.findall(r"[a-z0-9]{4,}", req.lower()) if t not in _GENERAL_STOPWORDS}
            for req in goal.sub_requirements
        ]
        # Exclude tokens shared across ALL sub-requirements (e.g., global subject name "jelsi") so we test each clause's distinctive requirement!
        shared_all = set.intersection(*req_token_sets) if all(req_token_sets) else set()
        missed_reqs: list[str] = []
        for req, tset in zip(goal.sub_requirements, req_token_sets):
            distinct = tset - shared_all
            check_set = distinct or tset
            if not check_set:
                continue
            if not any(t in d_low for t in check_set):
                missed_reqs.append(req[:64])
        if missed_reqs:
            defects.append(f"omitted required prompt topic(s): {'; '.join(missed_reqs[:2])}")

    trunc = detect_response_truncation(draft)
    cont_inst = (
        "Continue seamlessly from the EXACT point where your previous response cut off. "
        "Do NOT repeat any earlier text; finish the incomplete sentence, table, or remaining sections completely."
        if trunc["truncated"]
        else ""
    )

    if not defects:
        return {
            "ok": True,
            "defects": [],
            "repair_instruction": "",
            "truncated": trunc["truncated"],
            "truncation_reason": trunc["reason"],
            "continuation_instruction": cont_inst,
        }

    target_desc = goal.target_location or (", ".join(goal.required_entities) if goal.required_entities else "the user's request")
    repair = (
        f"CRITICAL COGNITIVE-GATE CORRECTION:\n"
        f"Your draft failed verification due to: {'; '.join(defects)}.\n"
        f"Rewrite or complete the response accurately for **{target_desc}**"
        + (f" covering **{goal.timeframe_label}**" if goal.timeframe_label else "")
        + ".\n"
        "- Address EVERY required topic from the user's prompt thoroughly and in the exact requested format.\n"
        "- Use ONLY verified evidence matching the requested subject; NEVER substitute unrelated locations, products, or packs."
    )
    return {
        "ok": False,
        "defects": defects,
        "repair_instruction": repair,
        "truncated": trunc["truncated"],
        "truncation_reason": trunc["reason"],
        "continuation_instruction": cont_inst,
    }


def verify_numeric_grounding(
    response_text: str,
    web_sources: list[dict[str, Any]] | None = None,
    citations: list[dict[str, Any]] | None = None,
    attachments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic universal verifier catching fabricated numeric tables & false 'verified sources' claims."""
    text = re.sub(r"^<think>[\s\S]*?</think>\s*", "", (response_text or ""), flags=re.IGNORECASE).strip()
    if not text:
        return {"ok": True, "grounded_ratio": 1.0, "table_numbers": 0, "is_fabricated_staircase": False, "false_source_claim": False, "warning": ""}

    # 1. Extract non-year numeric cells from Markdown tables
    table_nums: list[float] = []
    col_series: dict[int, list[float]] = {}
    for ln in text.splitlines():
        s = ln.strip()
        if not (s.startswith("|") and s.endswith("|")):
            continue
        if re.fullmatch(r"[\|\s:\-]+", s):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        for ci, cell in enumerate(cells):
            if ci == 0:
                continue
            for m_num in re.findall(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?", cell):
                try:
                    val = float(m_num.replace(",", ""))
                except ValueError:
                    continue
                # Skip historical calendar years (1700-2035) & day numbers (1-31) inside date columns
                if 1700 <= val <= 2035 and abs(val - round(val)) < 1e-6:
                    continue
                if re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", cell, re.IGNORECASE) and val <= 31:
                    continue
                table_nums.append(val)
                col_series.setdefault(ci, []).append(val)

    if len(table_nums) < 3:
        return {"ok": True, "grounded_ratio": 1.0, "table_numbers": len(table_nums), "is_fabricated_staircase": False, "false_source_claim": False, "warning": ""}

    # 2. Build corpus of all numeric values present in retrieved sources, knowledge packs, and attachments
    corpus_parts: list[str] = []
    for w in (web_sources or []):
        corpus_parts.append(str(w.get("snippet") or ""))
        corpus_parts.append(str(w.get("title") or ""))
    for c in (citations or []):
        corpus_parts.append(str(c.get("content") or c.get("snippet") or ""))
    for a in (attachments or []):
        corpus_parts.append(str(a.get("text_content") or ""))
    corpus = "\n".join(corpus_parts)

    source_nums: set[float] = set()
    for m in re.findall(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?", corpus):
        try:
            source_nums.add(float(m.replace(",", "")))
        except ValueError:
            pass

    grounded_cnt = 0
    for v in table_nums:
        if any(abs(v - sv) <= max(0.05, abs(v) * 0.015) for sv in source_nums):
            grounded_cnt += 1
    grounded_ratio = grounded_cnt / max(1, len(table_nums))

    # 3. Detect fabricated round-number staircases (e.g., 2000, 2500, 3000, 4000, 5000... 12000)
    is_staircase = False
    for vals in col_series.values():
        if len(vals) >= 6:
            monotonic = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)) or all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
            round_500 = sum(1 for v in vals if v >= 500 and abs(v % 500) < 1e-6) / len(vals)
            round_100 = sum(1 for v in vals if v >= 100 and abs(v % 100) < 1e-6) / len(vals)
            if monotonic and (round_500 >= 0.75 or (round_100 >= 0.85 and max(vals) >= 1000)):
                is_staircase = True
                break

    claims_verified = bool(re.search(
        r"\b(verified\s+(?:[\w&.\-]+\s+){0,6}sources?|bureau\s+of\s+labor\s+statistics|\bBLS\b|u\.?s\.?\s+census\s+bureau|"
        r"library\s+of\s+congress|official\s+(?:government\s+)?data|actual\s+historical\s+data)\b",
        text,
        re.IGNORECASE,
    ))
    false_source_claim = claims_verified and grounded_ratio < 0.25

    if grounded_ratio < 0.25 and (is_staircase or false_source_claim):
        warning = (
            "> **⚠️ Unverified / Estimated Figures Notice:** Live retrieval did not return a verified numeric table "
            "matching these figures, and the table below contains unverified rounded model estimates rather than official "
            "published statistics. Treat these numbers as illustrative placeholders only — attach a CSV/dataset or "
            "consult official BLS/Census tables for exact historical statistics."
        )
        return {
            "ok": False,
            "grounded_ratio": round(grounded_ratio, 3),
            "table_numbers": len(table_nums),
            "is_fabricated_staircase": is_staircase,
            "false_source_claim": false_source_claim,
            "warning": warning,
        }

    return {
        "ok": True,
        "grounded_ratio": round(grounded_ratio, 3),
        "table_numbers": len(table_nums),
        "is_fabricated_staircase": is_staircase,
        "false_source_claim": false_source_claim,
        "warning": "",
    }


@dataclass
class TurnIntent:
    """Unified stateful turn-intent decision shared by web search, thinking gate, and Document Studio.

    Replaces fragmented stateless per-turn regexes by inspecting both the current user message
    AND what the previous assistant turn just produced (tables, charts, timelines, PDFs, code).
    """

    mode: str = "DIRECT_LOCAL"  # DELIVERABLE_REVISION | TRANSFORM_EXISTING | DIRECT_LOCAL
    suppress_web: bool = False
    force_fast_think: bool = False
    target_format: str = ""  # chart | diagram | pdf | pptx | docx | xlsx | ""
    pull_prior_context: bool = False
    reason: str = ""


_REVISION_CUE_RE = re.compile(
    r"\b(x[- ]?axis|y[- ]?axis|axes|axis|label(?:s|ed|ing)?|legend|title|subtitle|color(?:s|ing)?|theme|"
    r"bar\s+chart|line\s+chart|pie\s+chart|donut|area\s+chart|scatter|horizontal|vertical|single[- ]line|"
    r"visual\s+timeline|timeline\s+(?:graphic|visual|diagram|chart)|column|series|variable|"
    r"remove|drop|exclude|move|put|add|change|switch|fix|update|adjust|redo|regenerate|instead|"
    r"didn'?t\s+need|did\s+not\s+need|don'?t\s+need|do\s+not\s+need|overlapping|cramped|slide|section|page|sheet)\b",
    re.IGNORECASE,
)

_FRESH_EXTERNAL_QUERY_RE = re.compile(
    r"\b(weather\s+in|forecast\s+for|stock\s+price|bitcoin\s+price|latest\s+news|who\s+won|search\s+the\s+web|look\s+up\s+online)\b",
    re.IGNORECASE,
)

_TRANSFORM_REF_RE = re.compile(
    r"\b(that|this|those|these|it|above|previous|prior|the\s+(?:events|battles|data|table|list|timeline|code|results|numbers|info|summary|report))\b",
    re.IGNORECASE,
)

_TRANSFORM_VERB_RE = re.compile(
    r"\b(turn|convert|make|create|generate|build|render|visualize|plot|draw|export|put|format|summarize|"
    r"shorten|rewrite|update|edit|add|remove|change|translate|extract|list\s+only|show\s+only)\b",
    re.IGNORECASE,
)


def classify_turn_intent(
    prompt: str,
    history: list[dict[str, Any]] | None = None,
    prev_asst_meta: dict[str, Any] | None = None,
) -> TurnIntent:
    """Classify the user's turn statefully so revisions & transformations of prior-turn data
    never trigger bogus web searches, never burn 4 minutes in <think>, and always re-render cleanly.
    """
    p = (prompt or "").strip()
    if not p:
        return TurnIntent()

    # Never suppress web if the user explicitly asks a brand-new external query
    if _FRESH_EXTERNAL_QUERY_RE.search(p):
        return TurnIntent(mode="DIRECT_LOCAL", suppress_web=False, reason="fresh_external_query")

    prev_doc = (prev_asst_meta or {}).get("generated_deliverable") if isinstance(prev_asst_meta, dict) else None
    hist = history or []
    has_prior_assistant = any(
        m.get("role") == "assistant" and len(str(m.get("content") or "")) >= 80
        for m in hist[-4:]
    )

    def _infer_requested_fmt(text: str, default_fmt: str = "") -> str:
        low = text.lower()
        if re.search(r"\b(visual\s+timeline|single[- ]line\s+timeline|timeline\s+(?:graphic|visual|diagram|infographic)|flowchart|sequence\s+diagram|architecture\s+diagram|org\s*chart|diagram)\b", low):
            return "diagram"
        if re.search(r"\b(bar\s+chart|line\s+chart|pie\s+chart|donut|area\s+chart|scatter|chart|graph|x[- ]?axis|y[- ]?axis)\b", low):
            return "chart"
        if re.search(r"\bpdf\b", low):
            return "pdf"
        if re.search(r"\b(pptx|powerpoint|slide\s*deck|slides|presentation)\b", low):
            return "pptx"
        if re.search(r"\b(docx|word\s+doc)\b", low):
            return "docx"
        if re.search(r"\b(xlsx|excel|spreadsheet)\b", low):
            return "xlsx"
        return default_fmt

    # 1. DELIVERABLE_REVISION: Previous turn produced a chart/diagram/doc and user is critiquing or adjusting it
    if isinstance(prev_doc, dict) and prev_doc.get("format") and _REVISION_CUE_RE.search(p):
        prev_fmt = str(prev_doc.get("format") or "").strip().lower()
        new_fmt = _infer_requested_fmt(p, default_fmt=prev_fmt)
        return TurnIntent(
            mode="DELIVERABLE_REVISION",
            suppress_web=True,
            force_fast_think=True,
            target_format=new_fmt,
            pull_prior_context=True,
            reason=f"revising prior {prev_fmt} deliverable -> {new_fmt}",
        )

    # 2. TRANSFORM_EXISTING: Prior assistant turn has substantive data/table/events and user asks to visualize/transform it
    if has_prior_assistant and _TRANSFORM_REF_RE.search(p) and _TRANSFORM_VERB_RE.search(p):
        new_fmt = _infer_requested_fmt(p, default_fmt="")
        return TurnIntent(
            mode="TRANSFORM_EXISTING",
            suppress_web=True,
            force_fast_think=True,
            target_format=new_fmt,
            pull_prior_context=True,
            reason=f"transforming prior-turn content ({new_fmt or 'text'})",
        )

    # 3. STATEFUL_FOLLOWUP_MATH: Multi-turn word problem / state mutation ("It rises 3°F per hour...", "Decommission Beta...")
    if has_prior_assistant and re.search(
        r"\b(?:it\s+(?:rises|drops|increases|decreases)|new\s+total|final\s+balance|how\s+many\s+\w+\s+(?:remain|left|now)|"
        r"decommission|remove\s+\d|add\s+\d|cut\s+\w+\s+by|transfer\s+\d|cancel\s+\w+|scale\s+this)\b",
        p,
        re.IGNORECASE,
    ):
        return TurnIntent(
            mode="DIRECT_LOCAL",
            suppress_web=True,
            force_fast_think=False,
            pull_prior_context=True,
            reason="stateful_followup_math_or_mutation",
        )

    return TurnIntent(mode="DIRECT_LOCAL", suppress_web=False, force_fast_think=False, reason="standard_turn")
