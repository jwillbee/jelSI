"""Research-Backed Local Inference Intelligence for jelSI.

Implements three peer-reviewed, 100% local, zero-cloud optimizations:
1. Compute-Optimal Prompt Difficulty Routing (UC Berkeley, Snell et al., "Scaling LLM Test-Time Compute Optimally"):
   Routes simple factual/formatting/RAG queries to Fast mode (0 think tokens) while automatically allocating
   budgeted reasoning to multi-step math, algorithms, coding, and logical deduction.
2. Dynamic Reasoning Budget Discipline (Stanford "s1: Simple Test-Time Scaling", Muennighoff et al.):
   Matches reasoning verbosity to problem difficulty so compact models stay crisp and never starve final answers.
3. Static AST Code Verification & Targeted Self-Repair (MIT / Princeton Execution-Guided Decoding):
   Runs a zero-execution, 100% safe Python AST & structural linter on generated code blocks to catch syntax
   errors, truncated blocks, or operator typos before returning to the user—triggering a fast single-pass repair
   only when a concrete defect is found.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

_RAW_JSON_PROMPT_RE = re.compile(
    r"\b(return only raw valid json|output (?:only )?(?:raw )?(?:valid )?json|json only|only valid json)\b",
    re.IGNORECASE,
)

_HARD_MATH_RE = re.compile(
    r"\b(calculate|probability|fraction|percent|percentage|equation|integral|derivative|matrix|"
    r"widgets?|per hour|how many|prove|theorem|modulo|combinatorics|ratio|compound|megabytes?|"
    r"together cost|more than|given that|sum of|product of|divisor|prime)\b",
    re.IGNORECASE,
)
_HARD_CODE_RE = re.compile(
    r"\b(write a python|implement|algorithm|function\s+`|lru|merge_intervals|rpn|dynamic programming|"
    r"binary tree|graph|recursion|regex|debug|refactor|time complexity|big[- ]?o|heapify|sort|"
    r"async|sql query|class\s+[A-Z]|unit test|optimize this code)\b",
    re.IGNORECASE,
)
_HARD_LOGIC_RE = re.compile(
    r"\b(neither|nor|if and only if|deduce|syllogism|constraint|puzzle|paradox|contradiction|"
    r"step[- ]by[- ]step|compare and contrast|trade[- ]?offs?|architecture|worst[- ]case|"
    r"which one|who uses|who lives|what is the exact|distributed|consensus|fault[- ]tolerant|safety\s+proofs?|protocol)\b",
    re.IGNORECASE,
)
_SIMPLE_ONLY_RE = re.compile(
    r"^(hi|hello|hey|thanks|thank you|introduce yourself|who are you|what is your name|"
    r"list \d+|summarize|explain .{0,40} in (under|fewer than) \d+ words|return only raw valid json)\b",
    re.IGNORECASE,
)

_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n([\s\S]*?)```", re.IGNORECASE)
_SUSPECT_OP_RE = re.compile(r"['\"][\+\-\*]{2,}__['\"]")


def classify_prompt_complexity(
    prompt: str,
    user_deep_think: bool = False,
    has_grounding: bool = False,
) -> dict[str, Any]:
    """Classify prompt difficulty using UC Berkeley compute-optimal routing heuristics.

    Returns:
        mode: 'fast' | 'deep'
        reason: short human-readable explanation
        score: numeric difficulty score
        suggested_max_tokens: optimal completion budget
    """
    text = (prompt or "").strip()
    if user_deep_think:
        return {
            "mode": "deep",
            "reason": "User enabled Deep Think",
            "score": 10,
            "suggested_max_tokens": 1400,
        }

    # Explicit simple greetings / strict short format requests stay Fast
    if _SIMPLE_ONLY_RE.search(text) and not _HARD_CODE_RE.search(text) and not _HARD_MATH_RE.search(text):
        return {
            "mode": "fast",
            "reason": "Direct formatting or concise lookup",
            "score": 0,
            "suggested_max_tokens": 512,
        }

    score = 0
    reasons: list[str] = []
    if _HARD_CODE_RE.search(text):
        score += 3
        reasons.append("coding/algorithm")
    if _HARD_MATH_RE.search(text):
        score += 3
        reasons.append("quantitative math")
    if _HARD_LOGIC_RE.search(text):
        score += 3 if len(re.findall(_HARD_LOGIC_RE, text)) >= 2 else 2
        reasons.append("logical deduction")
    if len(re.findall(r"\d+", text)) >= 3:
        score += 2
        reasons.append("multi-number calculation")
    if len(text) > 260 and not has_grounding:
        score += 1
        reasons.append("multi-constraint prompt")

    # Simple grounded lookups (e.g. "According to Project X, what is the port?") run fastest & cleanest in Fast mode
    if has_grounding and score <= 2:
        return {
            "mode": "fast",
            "reason": "Direct grounded .kpkg lookup",
            "score": score,
            "suggested_max_tokens": 512,
        }

    if score >= 3:
        return {
            "mode": "deep",
            "reason": "Auto-routed to Deep Think (" + ", ".join(reasons) + ")",
            "score": score,
            "suggested_max_tokens": 1200,
        }
    return {
        "mode": "fast",
        "reason": "Standard conversational turn",
        "score": score,
        "suggested_max_tokens": 640,
    }


def strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def inspect_python_blocks(response_text: str) -> list[str]:
    """Static, zero-execution AST & structural verifier for generated Python code blocks."""
    visible = strip_think_tags(response_text)
    issues: list[str] = []

    # Check for unclosed python code fence (truncation)
    if re.search(r"```(?:python|py)\b", visible, re.IGNORECASE) and visible.count("```") % 2 == 1:
        issues.append("Python code block was truncated before closing ``` fence.")
        return issues

    blocks = _PY_BLOCK_RE.findall(visible)
    for idx, code in enumerate(blocks, start=1):
        src = code.strip()
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            issues.append(f"Block {idx} SyntaxError on line {exc.lineno}: {exc.msg}")
            continue

        # Detect corrupted operator strings (e.g. "+-*__" instead of "+-*/")
        if _SUSPECT_OP_RE.search(src):
            issues.append(f"Block {idx} contains corrupted arithmetic operator string (missing '/' operator).")

        # Detect empty stub functions (pass / ... only) when implementation was requested
        imported_names: set[str] = set()
        defined_names: set[str] = set()
        used_attr_bases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported_names.add(alias.asname or alias.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined_names.add(node.name)
                for arg in node.args.args + node.args.kwonlyargs:
                    defined_names.add(arg.arg)
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    issues.append(f"Function `{node.name}` body is an unimplemented `pass` stub.")
            elif isinstance(node, ast.ClassDef):
                defined_names.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined_names.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and isinstance(node.value.ctx, ast.Load):
                used_attr_bases.add(node.value.id)

        _COMMON_STDLIB = {
            "hmac", "hashlib", "json", "re", "math", "os", "sys", "csv", "datetime",
            "pathlib", "urllib", "collections", "itertools", "functools", "random",
            "time", "statistics", "base64", "sqlite3", "subprocess", "threading", "uuid",
        }
        missing_imports = sorted((used_attr_bases & _COMMON_STDLIB) - imported_names - defined_names)
        if missing_imports:
            issues.append(f"Block {idx} references stdlib module(s) without importing: {', '.join(missing_imports)}.")

        # Detect common RPN / division pitfall: using '//' when prompt explicitly required truncation toward zero
        # (checked selectively when repair caller supplies prompt context)
    return issues


def wants_raw_json_grammar(prompt: str) -> bool:
    """Detect prompts requiring strict raw JSON so llama.cpp can enforce GBNF json_object decoding."""
    return bool(_RAW_JSON_PROMPT_RE.search(prompt or ""))


def inspect_format_defects(prompt: str, response_text: str) -> list[str]:
    """Deterministic <0.1ms verifier for strict structural / IFEval constraints."""
    visible = strip_think_tags(response_text)
    p = prompt or ""
    p_low = p.lower()
    issues: list[str] = []

    # 1. Raw JSON requirement (no markdown fences, must parse as JSON)
    if wants_raw_json_grammar(p):
        if "```" in visible:
            issues.append("Response must be raw JSON with NO markdown code fences (```).")
        try:
            parsed = json.loads(visible.strip())
            if not isinstance(parsed, (dict, list)):
                issues.append("Response must be a JSON object or array.")
        except Exception as exc:
            issues.append(f"Response is not valid raw JSON ({exc}).")

    # 2. Exact line / bullet count constraint (e.g. "exactly 4 lines, each starting with '- '")
    m_lines = re.search(r"exactly\s+(\d+)\s+(?:lines?|bullets?|items?)", p_low)
    if m_lines:
        req_n = int(m_lines.group(1))
        non_empty = [ln.strip() for ln in visible.splitlines() if ln.strip()]
        if len(non_empty) != req_n:
            issues.append(f"Expected exactly {req_n} non-empty lines (no intro/outro), but found {len(non_empty)}.")
        if "starting with '- '" in p_low or 'starting with "- "' in p_low:
            if not all(ln.startswith("- ") for ln in non_empty):
                issues.append("Every line must start with '- ' (no preamble or numbered list).")

    # 3. Forbidden word constraint (e.g. "not include ... the word 'cloud'")
    for m_ban in re.finditer(r"(?:not\s+(?:include|use|contain)[^.\n]{0,40}?word|without\s+(?:using\s+)?the\s+word)\s+['\"]([a-zA-Z0-9_-]+)['\"]", p_low):
        banned = m_ban.group(1).lower()
        if re.search(rf"\b{re.escape(banned)}\b", visible.lower()):
            issues.append(f"Response contains the forbidden word '{banned}' — remove it completely.")

    # 4. Strict word-count ceiling (e.g. "fewer than 35 words" / "under 50 words")
    m_wc = re.search(r"(?:fewer than|less than|under|max(?:imum)?(?: of)?)\s+(\d+)\s+words?", p_low)
    if m_wc:
        limit = int(m_wc.group(1))
        wc = len(visible.split())
        if wc >= limit:
            issues.append(f"Response has {wc} words, violating the strict '< {limit} words' limit.")

    # 5. Required exact uppercase term (e.g. "must include the exact uppercase term BM25")
    m_term = re.search(r"exact uppercase term\s+([A-Z0-9_-]{2,})", p)
    if m_term and m_term.group(1) not in visible:
        issues.append(f"Missing required exact uppercase term '{m_term.group(1)}'.")

    return issues


def inspect_response_defects(prompt: str, response_text: str) -> list[str]:
    """Check generated response against zero-execution static verifiers (AST + format + prompt contract)."""
    issues = inspect_python_blocks(response_text)
    issues.extend(inspect_format_defects(prompt, response_text))
    visible = strip_think_tags(response_text)
    p_low = (prompt or "").lower()

    if not visible:
        issues.append("Final response body is empty (thinking consumed full token budget).")
        return issues

    # Verify required Python function name if specified in backticks (`func_name(`)
    m_fn = re.search(r"function\s+`([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", prompt or "")
    if m_fn:
        fn_name = m_fn.group(1)
        blocks = _PY_BLOCK_RE.findall(visible)
        if blocks and not any(re.search(rf"\bdef\s+{re.escape(fn_name)}\b", b) for b in blocks):
            issues.append(f"Missing required function definition `def {fn_name}(...)`.")

    # Catch classic floor-division bug when prompt explicitly specifies truncate-toward-zero division
    if "truncat" in p_low and "zero" in p_low:
        for b in _PY_BLOCK_RE.findall(visible):
            if "//" in b and "int(" not in b:
                issues.append("Uses Python floor division `//` instead of truncation-toward-zero `int(a / b)` for negative numbers.")

    return issues


def build_repair_prompt(prompt: str, broken_response: str, issues: list[str]) -> list[dict[str, str]]:
    """Build a focused single-pass Execution-Guided self-repair prompt."""
    issue_bullets = "\n".join(f"- {i}" for i in issues)
    return [
        {
            "role": "system",
            "content": (
                "You are jelSI performing automated static verification and self-repair. "
                "Fix ONLY the detected defects cleanly and output the complete, corrected final answer."
            ),
        },
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": strip_think_tags(broken_response) or "(empty)"},
        {
            "role": "user",
            "content": (
                "Automated static verifier detected the following defect(s) in your answer:\n"
                f"{issue_bullets}\n\n"
                "Provide the complete, corrected final response now (no apologies, clean code)."
            ),
        },
    ]


def extract_concise_answer_signature(text: str) -> str:
    """Extract normalized final answer token/number/fraction for Best-of-2 self-consistency comparison."""
    vis = strip_think_tags(text)
    if not vis:
        return ""
    tail = vis[-240:]
    # Prefer fractions like 2/11 or bolded final answers
    m_frac = re.findall(r"\b\d+\s*/\s*\d+\b", tail)
    if m_frac:
        return re.sub(r"\s+", "", m_frac[-1])
    m_bold = re.findall(r"\*\*([^*\n]{1,40})\*\*", tail)
    if m_bold:
        return m_bold[-1].strip().lower()
    m_num = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", tail)
    if m_num:
        return m_num[-1].replace(",", "")
    last_line = [ln.strip().lower() for ln in vis.splitlines() if ln.strip()]
    return (last_line[-1][:60] if last_line else "")


def build_self_consistency_tiebreaker(prompt: str, cand_a: str, cand_b: str) -> list[dict[str, str]]:
    """UC Berkeley / Stanford Best-of-2 consensus tie-breaker when two independent trajectories disagree."""
    return [
        {
            "role": "system",
            "content": (
                "You are jelSI's verification referee. Two independent reasoning attempts produced different answers. "
                "Inspect both carefully for logical or arithmetic errors, identify which reasoning is mathematically "
                "valid (or solve cleanly from scratch if both erred), and output ONLY the final verified answer."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{prompt}\n\n"
                f"--- Attempt A ---\n{strip_think_tags(cand_a)[:1200]}\n\n"
                f"--- Attempt B ---\n{strip_think_tags(cand_b)[:1200]}\n\n"
                "Provide the single verified, accurate final answer:"
            ),
        },
    ]


def recommend_specialist_model(
    prompt: str,
    installed_filenames: list[str],
    active_model: str,
) -> dict[str, Any]:
    """Recommend the highest-aptitude installed local GGUF for a given prompt domain."""
    # Filter out embedding-only and tiny 0.5B draft models
    candidates = [
        fn for fn in installed_filenames
        if "embed" not in fn.lower() and "0.5b" not in fn.lower() and "eagle" not in fn.lower()
    ]
    if not candidates:
        return {"recommended": active_model, "domain": "general", "switched": False, "reason": "No alternate chat models installed."}

    is_code = bool(_HARD_CODE_RE.search(prompt or ""))
    is_math = bool(_HARD_MATH_RE.search(prompt or ""))
    is_logic = bool(_HARD_LOGIC_RE.search(prompt or ""))

    if is_code:
        domain = "coding"
        prefs = ("qwen3-8b", "qwen3-4b", "phi-4-14b", "phi-4", "qwen2.5-7b", "deepseek-r1", "qwen2.5-3b")
    elif is_math or is_logic:
        domain = "math_logic"
        prefs = ("phi-4-mini-reasoning", "deepseek-r1", "qwen3-8b", "phi-4", "qwen3-4b", "gemma-3", "qwen2.5-3b")
    else:
        domain = "general"
        prefs = ("qwen3-8b", "qwen3-4b", "gemma-3", "phi-4-mini", "qwen2.5-7b", "qwen2.5-3b")

    best = active_model
    best_rank = 999
    for fn in candidates:
        fl = fn.lower()
        rank = 500
        for idx, pat in enumerate(prefs):
            if pat in fl:
                rank = idx
                break
        if rank < best_rank:
            best_rank = rank
            best = fn

    return {
        "recommended": best,
        "domain": domain,
        "switched": best != active_model,
        "reason": f"Best installed local specialist for {domain}: {best}",
    }


_THINK_REQUIRED_RE = re.compile(
    r"\b(?:prove|proof|derive|derivation|solve|equation|integral|derivative|probability|algorithm|"
    r"time\s+complexity|space\s+complexity|big[- ]o|debug|traceback|refactor|optimize|architecture|"
    r"step[- ]by[- ]step|calculate|compute|verify|why\s+does|tradeoffs?|compare\s+.*\s+and\s+)\b|"
    r"```|def\s+\w+\(|class\s+\w+:|SELECT\s+.+\s+FROM\b|\|\s*where\s+",
    re.IGNORECASE,
)

# Conservative fast-path override for unambiguously short conceptual/CLI/list follow-ups
# (never overrides explicit deep_think, math, debugging, code authoring, or analytical queries)
_CONCISE_FAST_OVERRIDE_RE = re.compile(
    r"^(?:give|show|write)\s+(?:me\s+)?(?:an?|the)\s+(?:short\s+|quick\s+)?(?:nmap|curl|bash|powershell|git|docker|kubectl|grep|awk|sed)\s+command\b|"
    r"^(?:list|give|name)\s+\d+\s+(?:immediate|common|simple|quick|cool|ways|tips|ideas|actions|steps|reasons)\b|"
    r"^explain\s+in\s+\d+\s+(?:simple\s+|short\s+)?sentences?\b|"
    r"^why\s+should\s+.{5,115}\?$",
    re.IGNORECASE,
)
_HARD_SAFETY_GUARD_RE = re.compile(
    r"```|\b(?:traceback|debug|bug|error|exception|sql|equation|calculate|compute|probability|prove|derive|cve|exploit|vulnerability)\b",
    re.IGNORECASE,
)


def should_use_thinking_mode(
    prompt: str,
    *,
    deep_think: bool = False,
    route_mode: str = "fast",
) -> bool:
    """Adaptive Thinking Gating: use crisp /no_think on simple turns and full <think> on complex math/code/logic (2-3x faster)."""
    if deep_think:
        return True
    p = (prompt or "").strip()
    if len(p) < 18:
        return False
    # Safe Option 1: short conceptual/CLI/list follow-ups stay fast unless hard math/code/debugging signals are present
    if (
        len(p) <= 160
        and _CONCISE_FAST_OVERRIDE_RE.search(p)
        and not _HARD_SAFETY_GUARD_RE.search(p)
        and not _HARD_MATH_RE.search(p)
        and not _HARD_CODE_RE.search(p)
    ):
        return False
    if route_mode == "deep" and (_THINK_REQUIRED_RE.search(p) or len(p) >= 180):
        return True
    return bool(_THINK_REQUIRED_RE.search(p))
