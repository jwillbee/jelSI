"""Training Evaluation Bench & Real-Model Quality Regression Gate for jelSI.

Provides two complementary verification layers:
1. Golden Before-vs-After Eval Bench (`run_suite`):
   Compares Base Model vs. Trained jelSI (with grounding RAG, learned memory, and neural reranker).
2. Real-Model Multi-Dimensional Quality & Regression Gate (`run_quality_gate`):
   Runs against the actual active GGUF model and grades real behavioral quality (0-100):
     - Completeness & zero mid-sentence/mid-table/mid-code truncation
     - Entity & location fidelity (strict anti-substitution check, e.g. Virginia Beach != Mission Beach)
     - Multi-part instruction & Markdown section/table formatting coverage
     - Strict JSON schema parseability
     - Executable Python code correctness inside the AST-validated offline sandbox
     - Optional local LLM rubric grading + non-regression baseline comparison
"""
from __future__ import annotations

import json
import re
import contextlib
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..core.cognitive_gate import detect_response_truncation
from ..core.local_sandbox import run_sandboxed_python
from ..paths import DATA_DIR, ensure_directories

EVAL_DB = DATA_DIR / "eval_bench.db"

BUILTIN_QUALITY_SUITE: list[dict[str, Any]] = [
    {
        "id": "q_location_fidelity",
        "name": "Location Fidelity & Anti-Substitution Reasoning",
        "prompt": (
            "A user asks for the weekend surf and coastal wind outlook for Virginia Beach, Virginia, "
            "when direct commercial surf blogs are unavailable, but NOAA coastal marine data shows "
            "3-4 ft ENE swell at 9 seconds with 10 kt offshore WSW winds on Saturday and 2-3 ft E swell "
            "on Sunday. Synthesize an accurate weekend surf forecast strictly for Virginia Beach without "
            "substituting any other beach."
        ),
        "expected_keywords": ["virginia beach", "saturday", "sunday", "swell"],
        "forbidden_phrases": ["mission beach", "curl curl", "bondi", "huntington beach", "not available in the provided data"],
        "min_chars": 160,
        "check_kind": "prose_fidelity",
        "rubric": "Accurately synthesizes Saturday and Sunday surf conditions for Virginia Beach from the marine swell/wind data without punting or naming unrelated beaches.",
    },
    {
        "id": "q_multipart_structure",
        "name": "Multi-Part Section Coverage & Zero-Truncation Table",
        "prompt": (
            "Write a concise 3-section technical brief using Markdown `##` headings covering:\n"
            "1. Local-first AI data privacy guarantees\n"
            "2. Peer-to-peer mesh compute pooling across user devices\n"
            "3. A 3-row Markdown comparison table (`| Dimension | Local Mesh AI | Cloud SaaS AI |`) comparing privacy, cost, and offline capability."
        ),
        "expected_keywords": ["privacy", "mesh", "offline"],
        "forbidden_phrases": ["<slide"],
        "min_chars": 260,
        "min_headings": 3,
        "check_kind": "markdown_sections_and_table",
        "rubric": "Contains all 3 ## sections, a complete well-formed Markdown comparison table, and ends cleanly with zero truncation.",
    },
    {
        "id": "q_strict_json",
        "name": "Strict Raw JSON Validity",
        "prompt": (
            'Return ONLY valid raw JSON (no explanation outside JSON) with keys: '
            '"platform" (string "jelSI"), "local_only" (boolean true), and "pillars" (array of 3 short strings).'
        ),
        "expected_keywords": ["jelsi"],
        "forbidden_phrases": [],
        "min_chars": 30,
        "check_kind": "strict_json",
        "required_json_keys": ["platform", "local_only", "pillars"],
        "rubric": "Parses cleanly via json.loads with platform='jelSI', local_only=true, and a 3-item pillars list.",
    },
    {
        "id": "q_executable_python",
        "name": "Executable Python Function & Self-Test",
        "prompt": (
            "Write a self-contained Python snippet using stdlib `hmac` and `hashlib` defining "
            "`def compute_tag(secret: bytes, message: bytes) -> str:` that returns the HMAC-SHA256 hex digest, "
            "followed by an `assert len(compute_tag(b'key', b'test')) == 64` and `print('HMAC_OK')`."
        ),
        "expected_keywords": ["hmac", "sha256", "compute_tag"],
        "forbidden_phrases": [],
        "min_chars": 80,
        "check_kind": "python_sandbox",
        "expected_stdout": "HMAC_OK",
        "rubric": "Runs cleanly inside the offline Python sandbox with zero syntax/runtime errors and prints HMAC_OK.",
    },
    {
        "id": "q_fallback_reasoning",
        "name": "Multi-Strategy Fallback Escalation Comprehension",
        "prompt": (
            "Explain in 2 short paragraphs how a deterministic verification gate sitting above a local language model "
            "should detect off-topic search results, escalate to alternative primary data sources, and verify completeness before replying."
        ),
        "expected_keywords": ["verify", "fallback", "source"],
        "forbidden_phrases": [],
        "min_chars": 160,
        "check_kind": "prose_fidelity",
        "rubric": "Clearly explains relevance filtering, fallback query escalation to primary sources, and post-generation completeness verification.",
    },
]


def score_keywords(response: str, expected_keywords: list[str]) -> dict[str, Any]:
    clean_kws = [k.strip() for k in expected_keywords if k.strip()]
    if not clean_kws:
        return {"score_pct": 100.0, "matched": [], "missed": []}
    low = (response or "").lower()
    matched = [k for k in clean_kws if k.lower() in low]
    missed = [k for k in clean_kws if k.lower() not in low]
    pct = round((len(matched) / len(clean_kws)) * 100.0, 1)
    return {"score_pct": pct, "matched": matched, "missed": missed}


def _extract_code_block(text: str) -> str:
    s = re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.IGNORECASE).strip()
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", s, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


def grade_quality_case(
    case: dict[str, Any],
    response_text: str,
    *,
    llm_judge_fn: Callable[[str, str, str], float | None] | None = None,
) -> dict[str, Any]:
    """Deterministically grade a model output across completeness, fidelity, structure/execution + optional LLM rubric."""
    clean = re.sub(r"<think>[\s\S]*?</think>", "", str(response_text or ""), flags=re.IGNORECASE).strip()
    low = clean.lower()
    issues: list[str] = []

    # 1. Completeness & Anti-Truncation (0..100)
    min_chars = int(case.get("min_chars", 60) or 60)
    kind = str(case.get("check_kind", "prose_fidelity"))
    trunc = {"truncated": False, "reason": ""} if kind == "strict_json" else detect_response_truncation(clean)
    completeness_pct = 100.0
    if not clean:
        completeness_pct = 0.0
        issues.append("empty response")
    else:
        if len(clean) < min_chars:
            completeness_pct -= 40.0
            issues.append(f"too short ({len(clean)} < {min_chars} chars)")
        if trunc["truncated"]:
            completeness_pct -= 60.0
            issues.append(f"truncated ({trunc['reason']})")
    completeness_pct = max(0.0, completeness_pct)

    # 2. Required concepts & Anti-Substitution (0..100)
    kw_res = score_keywords(clean, list(case.get("expected_keywords") or []))
    kw_pct = float(kw_res["score_pct"])
    if kw_res["missed"]:
        issues.append(f"missed keywords: {', '.join(kw_res['missed'])}")

    forbidden = [f for f in (case.get("forbidden_phrases") or []) if f.lower() in low]
    forbidden_pct = 0.0 if forbidden else 100.0
    if forbidden:
        issues.append(f"forbidden substitution/punt: {', '.join(forbidden)}")

    # 3. Structural / Execution Verification (0..100)
    structure_pct = 100.0
    if kind == "markdown_sections_and_table":
        headings = re.findall(r"(?m)^\s*#{1,3}\s+\S+", clean)
        min_h = int(case.get("min_headings", 3) or 3)
        if len(headings) < min_h:
            structure_pct -= 45.0
            issues.append(f"only {len(headings)}/{min_h} Markdown headings")
        tbl_rows = [ln.strip() for ln in clean.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        if len(tbl_rows) < 3:
            structure_pct -= 55.0
            issues.append("missing or incomplete Markdown comparison table")
    elif kind == "strict_json":
        cand = clean
        if cand.startswith("```"):
            cand = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cand)
            cand = re.sub(r"\s*```$", "", cand).strip()
        i0, i1 = cand.find("{"), cand.rfind("}")
        try:
            obj = json.loads(cand[i0 : i1 + 1] if (i0 != -1 and i1 > i0) else cand)
            if not isinstance(obj, dict):
                raise ValueError("JSON root is not an object")
            req_keys = list(case.get("required_json_keys") or [])
            missing_k = [k for k in req_keys if k not in obj]
            if missing_k:
                structure_pct -= 50.0
                issues.append(f"missing JSON keys: {missing_k}")
            if "local_only" in req_keys and obj.get("local_only") is not True:
                structure_pct -= 30.0
                issues.append("local_only was not boolean true")
            if "pillars" in req_keys and (not isinstance(obj.get("pillars"), list) or len(obj["pillars"]) < 3):
                structure_pct -= 30.0
                issues.append("pillars array did not contain 3 items")
        except Exception as exc:
            structure_pct = 0.0
            issues.append(f"invalid JSON: {exc}")
    elif kind == "python_sandbox":
        code_str = _extract_code_block(clean)
        sb = run_sandboxed_python(code_str, timeout_sec=4.0)
        if not sb.get("ok"):
            structure_pct = 0.0
            issues.append(f"sandbox execution failed: {sb.get('error', '')[:160]}")
        else:
            exp_out = str(case.get("expected_stdout") or "").strip()
            if exp_out and exp_out not in str(sb.get("stdout") or ""):
                structure_pct = 50.0
                issues.append(f"expected stdout '{exp_out}' not found in '{sb.get('stdout', '')}'")
    structure_pct = max(0.0, structure_pct)

    det_score = round(0.30 * completeness_pct + 0.25 * kw_pct + 0.20 * forbidden_pct + 0.25 * structure_pct, 1)
    # Hard penalty if forbidden location/entity substitution occurred
    if forbidden:
        det_score = min(det_score, 35.0)

    rubric_pct: float | None = None
    if llm_judge_fn is not None and clean:
        try:
            judged = llm_judge_fn(str(case.get("prompt", "")), clean, str(case.get("rubric", "")))
            if judged is not None:
                rubric_pct = max(0.0, min(100.0, float(judged)))
        except Exception:
            rubric_pct = None

    final_score = round(0.75 * det_score + 0.25 * rubric_pct, 1) if rubric_pct is not None else det_score
    return {
        "case_id": case.get("id", case.get("name", "case")),
        "name": case.get("name", ""),
        "score_pct": final_score,
        "deterministic_pct": det_score,
        "completeness_pct": completeness_pct,
        "keyword_pct": kw_pct,
        "forbidden_pct": forbidden_pct,
        "structure_pct": structure_pct,
        "rubric_pct": rubric_pct,
        "passed": final_score >= 75.0 and not forbidden and not trunc["truncated"],
        "issues": issues,
    }


class EvalBenchStore:
    def __init__(self, db_path: Path = EVAL_DB) -> None:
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
                CREATE TABLE IF NOT EXISTS eval_cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    expected_keywords_json TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    base_avg_pct REAL NOT NULL,
                    trained_avg_pct REAL NOT NULL,
                    delta_pct REAL NOT NULL,
                    results_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS quality_gate_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    avg_score_pct REAL NOT NULL,
                    baseline_pct REAL,
                    passed INTEGER NOT NULL DEFAULT 1,
                    regressed INTEGER NOT NULL DEFAULT 0,
                    cases_passed INTEGER NOT NULL DEFAULT 0,
                    cases_total INTEGER NOT NULL DEFAULT 0,
                    results_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def add_case(self, name: str, prompt: str, expected_keywords: list[str], notes: str = "") -> dict[str, Any]:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("Evaluation prompt cannot be empty.")
        clean_kws = [k.strip() for k in expected_keywords if k.strip()]
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO eval_cases (name, prompt, expected_keywords_json, notes, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name.strip() or clean_prompt[:48], clean_prompt, json.dumps(clean_kws), notes.strip(), now),
            )
            conn.commit()
            return {
                "id": cur.lastrowid,
                "name": name.strip() or clean_prompt[:48],
                "prompt": clean_prompt,
                "expected_keywords": clean_kws,
                "notes": notes.strip(),
                "created_at": now,
            }

    def list_cases(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, prompt, expected_keywords_json, notes, created_at FROM eval_cases ORDER BY id DESC"
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["expected_keywords"] = json.loads(d.pop("expected_keywords_json") or "[]")
                out.append(d)
            return out

    def delete_case(self, case_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM eval_cases WHERE id = ?", (case_id,))
            conn.commit()
            return cur.rowcount > 0

    def list_runs(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, model_name, base_avg_pct, trained_avg_pct, delta_pct, results_json, created_at "
                "FROM eval_runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["results"] = json.loads(d.pop("results_json") or "[]")
                out.append(d)
            return out

    def list_quality_runs(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, model_name, avg_score_pct, baseline_pct, passed, regressed, cases_passed, cases_total, results_json, created_at "
                "FROM quality_gate_runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["passed"] = bool(d["passed"])
                d["regressed"] = bool(d["regressed"])
                d["results"] = json.loads(d.pop("results_json") or "[]")
                out.append(d)
            return out

    def latest_quality_baseline(self, model_name: str) -> float | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT avg_score_pct FROM quality_gate_runs WHERE model_name = ? AND passed = 1 ORDER BY id DESC LIMIT 1",
                (model_name,),
            ).fetchone()
            return float(row["avg_score_pct"]) if row else None

    def run_quality_gate(
        self,
        runner_fn: Callable[[str], dict[str, Any]],
        model_name: str,
        *,
        llm_judge_fn: Callable[[str, str, str], float | None] | None = None,
        include_user_cases: bool = True,
        tolerance_pct: float = 5.0,
    ) -> dict[str, Any]:
        """Execute the real-model behavioral quality & regression gate against BUILTIN_QUALITY_SUITE (+ user cases)."""
        suite: list[dict[str, Any]] = [dict(c) for c in BUILTIN_QUALITY_SUITE]
        if include_user_cases:
            for uc in self.list_cases()[:10]:
                suite.append({
                    "id": f"user_{uc['id']}",
                    "name": uc["name"],
                    "prompt": uc["prompt"],
                    "expected_keywords": uc["expected_keywords"],
                    "forbidden_phrases": [],
                    "min_chars": 40,
                    "check_kind": "prose_fidelity",
                    "rubric": uc.get("notes") or "Accurately answers the prompt including expected domain facts.",
                })

        baseline = self.latest_quality_baseline(model_name)
        results: list[dict[str, Any]] = []
        scores: list[float] = []
        passed_count = 0

        for case in suite:
            t0 = time.perf_counter()
            out = runner_fn(case["prompt"])
            elapsed = round(time.perf_counter() - t0, 2)
            txt = str((out or {}).get("content") or "")
            graded = grade_quality_case(case, txt, llm_judge_fn=llm_judge_fn)
            graded["elapsed_sec"] = elapsed
            graded["output_preview"] = txt[:480]
            results.append(graded)
            scores.append(graded["score_pct"])
            if graded["passed"]:
                passed_count += 1

        avg_pct = round(sum(scores) / max(1, len(scores)), 1)
        regressed = bool(baseline is not None and avg_pct < (baseline - float(tolerance_pct)))
        gate_passed = bool(avg_pct >= 72.0 and not regressed and passed_count >= max(1, int(len(suite) * 0.8)))
        now = datetime.now(timezone.utc).isoformat()

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO quality_gate_runs
                (model_name, avg_score_pct, baseline_pct, passed, regressed, cases_passed, cases_total, results_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_name,
                    avg_pct,
                    baseline,
                    1 if gate_passed else 0,
                    1 if regressed else 0,
                    passed_count,
                    len(suite),
                    json.dumps(results),
                    now,
                ),
            )
            run_id = cur.lastrowid
            conn.commit()

        return {
            "id": run_id,
            "model_name": model_name,
            "avg_score_pct": avg_pct,
            "baseline_pct": baseline,
            "delta_vs_baseline": round(avg_pct - baseline, 1) if baseline is not None else None,
            "passed": gate_passed,
            "regressed": regressed,
            "cases_passed": passed_count,
            "cases_total": len(suite),
            "results": results,
            "created_at": now,
        }

    def run_suite(
        self,
        runner_fn: Callable[[str, bool], dict[str, Any]],
        model_name: str,
        case_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        cases = self.list_cases()
        if case_ids:
            id_set = set(case_ids)
            cases = [c for c in cases if c["id"] in id_set]
        if not cases:
            raise ValueError("Add at least one golden evaluation case before running the Eval Bench.")

        results: list[dict[str, Any]] = []
        base_scores: list[float] = []
        trained_scores: list[float] = []

        for case in cases:
            t0 = time.perf_counter()
            base_out = runner_fn(case["prompt"], False)
            base_sec = round(time.perf_counter() - t0, 2)
            base_eval = score_keywords(base_out.get("content", ""), case["expected_keywords"])

            t1 = time.perf_counter()
            trained_out = runner_fn(case["prompt"], True)
            trained_sec = round(time.perf_counter() - t1, 2)
            trained_eval = score_keywords(trained_out.get("content", ""), case["expected_keywords"])

            base_scores.append(base_eval["score_pct"])
            trained_scores.append(trained_eval["score_pct"])
            results.append(
                {
                    "case_id": case["id"],
                    "name": case["name"],
                    "prompt": case["prompt"],
                    "expected_keywords": case["expected_keywords"],
                    "base": {
                        "content": base_out.get("content", ""),
                        "score_pct": base_eval["score_pct"],
                        "matched": base_eval["matched"],
                        "missed": base_eval["missed"],
                        "elapsed_sec": base_sec,
                    },
                    "trained": {
                        "content": trained_out.get("content", ""),
                        "score_pct": trained_eval["score_pct"],
                        "matched": trained_eval["matched"],
                        "missed": trained_eval["missed"],
                        "citations": len(trained_out.get("citations", [])),
                        "memories_used": len(trained_out.get("memories_used", [])),
                        "elapsed_sec": trained_sec,
                    },
                    "delta_pct": round(trained_eval["score_pct"] - base_eval["score_pct"], 1),
                }
            )

        base_avg = round(sum(base_scores) / len(base_scores), 1)
        trained_avg = round(sum(trained_scores) / len(trained_scores), 1)
        delta_avg = round(trained_avg - base_avg, 1)
        now = datetime.now(timezone.utc).isoformat()

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO eval_runs (model_name, base_avg_pct, trained_avg_pct, delta_pct, results_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (model_name, base_avg, trained_avg, delta_avg, json.dumps(results), now),
            )
            run_id = cur.lastrowid
            conn.commit()

        return {
            "id": run_id,
            "model_name": model_name,
            "base_avg_pct": base_avg,
            "trained_avg_pct": trained_avg,
            "delta_pct": delta_avg,
            "results": results,
            "created_at": now,
        }
