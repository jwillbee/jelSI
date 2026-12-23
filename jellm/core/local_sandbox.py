"""Strictly Sandboxed Offline Math, Data, CSV/JSON & Python Verification Tool for jelSI.

Gives compact local models (3B-8B) an offline, deterministic calculator, data analyzer,
and code verification engine (100% local, zero network, zero filesystem access):
- Pure AST allowlist check BEFORE execution (blocks os, sys, subprocess, socket, open, eval, exec, dunders)
- Isolated subprocess (`python -I`) with stripped environment, hard timeout, and 6 KB output cap
- Exposes read-only conversation attachments via in-memory `ATTACHED_FILES` dict (passed safely via stdin JSON)
  so jelSI can run exact CSV/JSON/text analytics without ever granting filesystem `open()` access!
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from typing import Any

ALLOWED_MODULES = {
    "math",
    "fractions",
    "decimal",
    "statistics",
    "itertools",
    "functools",
    "collections",
    "re",
    "json",
    "datetime",
    "string",
    "operator",
    "bisect",
    "heapq",
    "csv",
    "io",
    "base64",
    "binascii",
    "hashlib",
    "hmac",
    "secrets",
    "struct",
    "uuid",
    "textwrap",
    "difflib",
    "calendar",
    "time",
    "random",
    "zlib",
}

FORBIDDEN_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "type",
    "super",
    "memoryview",
    "help",
}

_CALC_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n([\s\S]*?)```", re.IGNORECASE)
_UNCLOSED_CALC_RE = re.compile(r"```(?:python|py)\s*\n([\s\S]+)$", re.IGNORECASE)


class SandboxSecurityError(ValueError):
    """Raised when candidate verification code violates the offline AST allowlist."""


def validate_sandbox_ast(code: str) -> None:
    """Validate Python source against strict offline math/data/logic AST allowlist."""
    src = (code or "").strip()
    if not src:
        raise SandboxSecurityError("Empty verification script.")
    if len(src) > 6000:
        raise SandboxSecurityError("Verification script exceeds 6,000-character safety cap.")

    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"SyntaxError on line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    raise SandboxSecurityError(f"Import of '{alias.name}' is forbidden in local sandbox.")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_MODULES:
                raise SandboxSecurityError(f"Import from '{node.module}' is forbidden in local sandbox.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxSecurityError(f"Dunder/private attribute access '.{node.attr}' is forbidden.")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise SandboxSecurityError(f"Dunder identifier '{node.id}' is forbidden.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Call to '{node.func.id}()' is forbidden in local sandbox.")


def run_sandboxed_python(
    code: str,
    timeout_sec: float = 3.5,
    attached_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Safely execute AST-validated Python in an isolated subprocess with optional read-only ATTACHED_FILES."""
    src = (code or "").strip()
    m = _CALC_BLOCK_RE.search(src)
    if m:
        src = m.group(1).strip()
    else:
        m_open = _UNCLOSED_CALC_RE.search(src)
        if m_open:
            src = m_open.group(1).strip()

    try:
        validate_sandbox_ast(src)
    except SandboxSecurityError as exc:
        return {"ok": False, "stdout": "", "error": str(exc)}

    # Bound in-memory attachment payload safely (max 256 KB total)
    safe_files: dict[str, str] = {}
    if attached_files:
        budget = 256_000
        for fname, content in attached_files.items():
            if budget <= 0:
                break
            snippet = str(content or "")[:min(budget, 96_000)]
            safe_files[str(fname)] = snippet
            budget -= len(snippet)

    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        if getattr(sys, "frozen", False):
            # Frozen PyInstaller binary path: pass clean JSON envelope so ATTACHED_FILES isn't AST-checked
            envelope = json.dumps({"code": src, "attached_files": safe_files}, ensure_ascii=False)
            proc = subprocess.run(
                [sys.executable, "--sandbox-exec"],
                input=envelope,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                env={"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
                creationflags=creation_flags,
            )
        else:
            runner = (
                "import json as _j, sys as _s\n"
                "import csv, io, json, math, statistics, fractions, decimal, collections, itertools, re, datetime\n"
                "from io import StringIO\n"
                "from fractions import Fraction\n"
                "class _FileText(str):\n"
                "    def decode(self, *a, **kw): return str(self)\n"
                "_s.setrecursionlimit(250)\n"
                "_raw = _s.stdin.read()\n"
                "_parsed = _j.loads(_raw) if _raw.strip() else {}\n"
                "ATTACHED_FILES = {k: _FileText(v) for k, v in _parsed.items()}\n"
                "del _j, _s, _raw, _parsed\n"
                f"{src}\n"
            )
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-I", "-c", runner],
                input=json.dumps(safe_files, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                env={"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
                creationflags=creation_flags,
            )
        out = (proc.stdout or "").strip()[:6000]
        err = (proc.stderr or "").strip()[:1200]
        if proc.returncode == 0 and out:
            return {"ok": True, "stdout": out, "error": ""}
        return {"ok": False, "stdout": out, "error": err or f"No output (exit {proc.returncode})"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "error": f"Execution exceeded {timeout_sec}s safety timeout."}
    except Exception as exc:
        return {"ok": False, "stdout": "", "error": str(exc)}


def run_sandbox_with_repair(
    engine: Any,
    prompt: str,
    *,
    attached_files: dict[str, str] | None = None,
    is_qwen3: bool = False,
    max_tokens: int = 480,
) -> dict[str, Any]:
    """Generate, execute, and (if needed) self-repair a deterministic Python sandbox script (max 1 repair)."""
    att_names = list(attached_files.keys()) if attached_files else None
    calc_msgs = build_sandbox_code_prompt(prompt, att_names, attached_previews=attached_files or None)
    if is_qwen3:
        calc_msgs[-1]["content"] += "\n/no_think"

    c_res = engine.chat_completion(
        calc_msgs,
        temperature=0.1,
        top_p=0.9,
        max_tokens=max_tokens,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
    )
    code_reply = c_res.get("content", "")
    tps = float(c_res.get("tokens_per_sec", 0.0))
    sb = run_sandboxed_python(code_reply, timeout_sec=4.0, attached_files=attached_files)
    if sb.get("ok") and sb.get("stdout"):
        return {**sb, "tps": tps, "repaired": False}

    # Single error-guided repair pass (closes missing-import / syntax / column-key slips cleanly)
    repair_msgs = calc_msgs + [
        {"role": "assistant", "content": code_reply[:1200] or "(empty)"},
        {
            "role": "user",
            "content": (
                f"Your Python script failed with error: {sb.get('error', 'unknown error')}\n"
                "Fix the script and output ONLY a short, complete ```python ... ``` block that prints the exact answer."
                + ("\n/no_think" if is_qwen3 else "")
            ),
        },
    ]
    r_res = engine.chat_completion(
        repair_msgs,
        temperature=0.1,
        top_p=0.9,
        max_tokens=max_tokens,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
    )
    sb2 = run_sandboxed_python(r_res.get("content", ""), timeout_sec=4.0, attached_files=attached_files)
    return {**sb2, "tps": float(r_res.get("tokens_per_sec", tps) or tps), "repaired": True}


def needs_math_sandbox(prompt: str) -> bool:
    """Detect prompts where deterministic Python math/probability/combinatorics verification boosts accuracy."""
    p = (prompt or "").lower()
    # Exclude code/query/formula authoring & conceptual explanations (avoids wasteful 2-pass sandbox overhead!)
    if re.search(
        r"\b(write a (?:python|sql|kql|spl|excel|css|html|js|javascript|bash|regex|shell|powershell|formula|query)|"
        r"implement a? ?function|def\s+\w+|```python|css\s+grid|card\s+layout|"
        r"excel\s+formula|sql\s+query|kql\s+query|explain\s+(?:what|the\s+difference|how))\b",
        p,
    ):
        return False
    has_digit = bool(re.search(r"\d", p))
    triggers = (
        r"\bprobability\b",
        r"\breduced fraction\b",
        r"\bgiven that\b",
        r"\bhow many\b.*\b(hours?|dollars?|megabytes?|mb|gb|ways|combinations|permutations|widgets?)\b",
        r"\btogether cost\b",
        r"\bpercent(age)?\b|\d+%",
        r"\bexact (integer|number|value|probability|sum|product)\b",
        r"\bdice\b|\bcoin\b|\b(?:playing\s+cards?|deck\s+of\s+(?:52\s+)?cards?|draw(?:ing)?\s+(?:a\s+)?cards?)\b",
        r"\bcompound interest\b|\bmodulo\b|\bremainder\b|\bprime\b",
        r"\bstandard\s+deviation\b|\bvariance\b|\bmedian\s+of\b|\bmean\s+of\b|\baverage\s+of\b|\bfactorial\b|\bfibonacci\b",
        r"\b(?:new|final|updated|remaining)\s+(?:total|balance|reserve|count|amount|score|tonnage|duration|cost|price|free\s+space|ram|points?)\b",
        r"\bhow\s+many\b.{0,45}\b(?:remain|left|now|pending|total|needed|exist|in\s+total)\b",
        r"\b(?:rises|increases|drops|decreases)\b.{0,35}\bper\s+hour\b",
    )
    if any(re.search(t, p) for t in triggers):
        return True
    if has_digit and re.search(r"\bcalculate\b", p):
        return True
    return False


def build_sandbox_code_prompt(
    prompt: str,
    attached_filenames: list[str] | None = None,
    attached_previews: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Ask the local model to emit a short, deterministic Python script to compute the exact answer."""
    file_hint = ""
    if attached_filenames or attached_previews:
        names = list(attached_previews.keys()) if attached_previews else list(attached_filenames or [])
        file_hint = (
            f" Read-only conversation files are available in the pre-defined dict `ATTACHED_FILES` "
            f"with keys: {names}. Each value is ALREADY a plain Python `str` (do NOT call `.decode()`). "
            "Use `csv.DictReader(io.StringIO(ATTACHED_FILES[name]))` or `json.loads(ATTACHED_FILES[name])`—NEVER call `open()`."
        )
        if attached_previews:
            prev_lines = []
            for fn, content in list(attached_previews.items())[:3]:
                head = "\n".join(str(content or "").splitlines()[:4])[:320]
                prev_lines.append(f"Preview of ATTACHED_FILES[{fn!r}]:\n{head}")
            file_hint += "\n\n" + "\n\n".join(prev_lines)
    return [
        {
            "role": "system",
            "content": (
                "You are jelSI's local calculation & data analysis planner. Write ONLY a short, self-contained Python script "
                "(inside a ```python block) that computes the exact answer to the user's question and prints the exact result with `print(...)`. "
                "Use `fractions.Fraction` for exact fractions and `itertools.product` for finite sample spaces (like dice/coins). "
                "Only import from math, fractions, decimal, itertools, collections, statistics, csv, io, json, re, datetime."
                + file_hint
                + " No prose outside the code block."
            ),
        },
        {"role": "user", "content": prompt},
    ]
