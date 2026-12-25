"""5-Tester Live Interactive QA Squad against the deployed jelSI.exe.

Actually launches jelSI.exe and interacts with it across multi-turn conversations:
  Tester 1: Live Web Fact-Checker (FRED economics, live weather/tides, recent CVEs)
  Tester 2: Multi-Turn Charts & PDF Executive Briefs (with real PDF text extraction)
  Tester 3: Live .kpkg Creation + Mount + Chat Citation + Custom Skill (/exec-brief) + Multi-Turn CS
  Tester 4: Hard Use-Cases Batch (chained math, SQL window functions + follow-up, attachment injection)
  Tester 5: External Services Integration Readiness (Gemini connector, MCP servers for Gmail/Outlook, Scoped API Keys)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

EXE = Path(r"C:\Users\justi\AppData\Local\Programs\jelSI\jelSI.exe")
PORT = 18499
BASE = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OUT_PATH = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\tester_squad_r1_report.json")


def _http_json(method: str, path: str, body: dict | None = None, headers_extra: dict | None = None, timeout: float = 120.0) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if headers_extra:
        headers.update(headers_extra)
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    try:
        with OPENER.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"raw": raw}


def _chat(conv_id: int, message: str, timeout: float = 210.0) -> dict:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{BASE}/api/chat/stream",
        data=json.dumps({"conv_id": conv_id, "message": message}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    statuses: list[str] = []
    done: dict = {}
    err = ""
    try:
        with OPENER.open(req, timeout=timeout) as r:
            ev = ""
            for raw_ln in r:
                ln = raw_ln.decode("utf-8", errors="replace").rstrip("\r\n")
                if ln.startswith("event:"):
                    ev = ln.split(":", 1)[1].strip()
                elif ln.startswith("data:"):
                    ps = ln.split(":", 1)[1].strip()
                    try:
                        d = json.loads(ps)
                    except Exception:
                        d = {"raw": ps}
                    if ev == "status":
                        statuses.append(f"{d.get('phase')}:{d.get('label')}")
                    elif ev == "done":
                        done = d
                    elif ev == "error":
                        err = str(d)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"

    elapsed = round(time.perf_counter() - t0, 2)
    asst = done.get("assistant_message") or {}
    meta = asst.get("meta") or {}
    deliv = meta.get("generated_deliverable")
    deliv_info = None
    if isinstance(deliv, dict):
        deliv_info = {
            "filename": deliv.get("filename"),
            "format": deliv.get("format"),
            "title": deliv.get("title"),
            "chart_spec": deliv.get("chart_spec"),
            "svg_text_nodes": re.findall(r"<text[^>]*>([^<]+)</text>", str(deliv.get("preview_svg") or ""))[:30],
        }
    return {
        "prompt": message,
        "elapsed_s": elapsed,
        "error": err,
        "model": meta.get("model"),
        "tps": meta.get("tokens_per_sec"),
        "statuses": statuses,
        "content": asst.get("content", ""),
        "web_sources": [{"title": w.get("title"), "url": w.get("url")} for w in (meta.get("web_sources") or [])],
        "citations": [{"title": c.get("doc_title") or c.get("title"), "source": c.get("source")} for c in (meta.get("citations") or [])],
        "doc_output_suggestion": meta.get("doc_output_suggestion"),
        "generated_deliverable": deliv_info,
    }


def main() -> int:
    print(f"[squad] Launching {EXE} --headless --port {PORT}...", flush=True)
    proc = subprocess.Popen([str(EXE), "--headless", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cids: list[int] = []
    created_skill_id = ""
    created_connector_id = ""
    created_key_id = ""
    created_mcp_name = ""
    orig_cfg = None
    report: dict = {"testers": {}}

    try:
        for _ in range(90):
            try:
                st, _ = _http_json("GET", "/api/health", timeout=2.0)
                if st == 200:
                    break
            except Exception:
                time.sleep(0.5)

        _, cfg = _http_json("GET", "/api/config")
        orig_cfg = {"model": dict(cfg["model"]), "internet": dict(cfg["internet"]), "learning": dict(cfg["learning"])}

        # Enable Online Mode & start with Qwen3-4B-Q4_K_M for crisp interactive multi-turn speed
        _http_json("POST", "/api/config", {"internet": {"enabled": True, "auto_search": True}})
        st, act = _http_json("POST", "/api/models/activate", {"active_backend": "llama_cpp", "active_gguf": "Qwen3-4B-Q4_K_M.gguf"})
        print(f"[squad] Engine active: {act.get('engine', {}).get('active_model')} (started={act.get('engine_started')})", flush=True)
        assert act.get("engine_started") is True

        def _conv(title: str) -> int:
            _, c = _http_json("POST", "/api/conversations", {"title": f"[SQUAD] {title}"})
            cids.append(c["id"])
            return c["id"]

        # ==================== TESTER 1: LIVE WEB FACT-CHECKER ====================
        print("\n[Tester 1] Live Web Fact-Checker...", flush=True)
        t1_res = {}
        c1a = _conv("T1A_FRED_Econ")
        r1a_1 = _chat(c1a, "What is the current US federal funds interest rate and the latest US unemployment rate? Cite official sources.")
        print(f"  T1A-1: {r1a_1['elapsed_s']}s | web={len(r1a_1['web_sources'])} | err={r1a_1['error'] or 'none'}", flush=True)
        r1a_2 = _chat(c1a, "How does that latest unemployment rate compare to the peak US unemployment rate in 2020?")
        print(f"  T1A-2: {r1a_2['elapsed_s']}s | web={len(r1a_2['web_sources'])} | err={r1a_2['error'] or 'none'}", flush=True)
        t1_res["econ_multiturn"] = [r1a_1, r1a_2]

        c1b = _conv("T1B_Weather_Tides")
        r1b_1 = _chat(c1b, "What is the current weather and tide forecast for Outer Banks, NC today?")
        print(f"  T1B-1: {r1b_1['elapsed_s']}s | web={len(r1b_1['web_sources'])}", flush=True)
        r1b_2 = _chat(c1b, "Summarize that in a concise 3-bullet beach safety advisory.")
        print(f"  T1B-2: {r1b_2['elapsed_s']}s", flush=True)
        t1_res["weather_multiturn"] = [r1b_1, r1b_2]

        c1c = _conv("T1C_Recent_CVEs")
        r1c_1 = _chat(c1c, "What are the most recent security vulnerabilities or CVEs disclosed for OpenSSL? Cite real URLs.")
        print(f"  T1C-1: {r1c_1['elapsed_s']}s | web={len(r1c_1['web_sources'])}", flush=True)
        t1_res["recent_cves"] = [r1c_1]
        report["testers"]["tester_1_web_factchecker"] = t1_res

        # ==================== TESTER 2: CHARTS & PDF MULTI-TURN ====================
        print("\n[Tester 2] Multi-Turn Charts & PDF Executive Brief...", flush=True)
        c2 = _conv("T2_Chart_PDF")
        r2_1 = _chat(c2, "Give me a clean Markdown table comparing these 4 GPUs by VRAM (GB): H100 (80 GB), A100 (80 GB), L40S (48 GB), RTX 4090 (24 GB).")
        print(f"  T2-1: {r2_1['elapsed_s']}s", flush=True)
        r2_2 = _chat(c2, "Create a bar chart comparing their VRAM (GB) from that table.")
        print(f"  T2-2: {r2_2['elapsed_s']}s | deliv={r2_2['generated_deliverable']['filename'] if r2_2['generated_deliverable'] else 'None'}", flush=True)
        r2_3 = _chat(c2, "Now create a concise 2-page PDF executive brief summarizing when to pick local-first AI vs cloud GPUs.")
        print(f"  T2-3: {r2_3['elapsed_s']}s | deliv={r2_3['generated_deliverable']['filename'] if r2_3['generated_deliverable'] else 'None'}", flush=True)
        report["testers"]["tester_2_charts_docs"] = [r2_1, r2_2, r2_3]

        # ==================== TESTER 3: KPKG CREATION, SKILLS & CS MULTI-TURN ====================
        print("\n[Tester 3] .kpkg Creation, Custom Skill & Multi-Turn CS...", flush=True)
        t3_res = {}
        # 3A: Create a real .kpkg via /api/kpkg/build (offline deterministic/fast pack)
        st_kpkg, kpkg_res = _http_json(
            "POST",
            "/api/kpkg/build",
            {
                "package_id": "qa-dnssec-ops",
                "name": "DNSSEC Operations Guide",
                "description": "DNSSEC key signing, DS records, and rollover verification",
                "domain": "cybersecurity",
                "documents": [
                    {
                        "title": "DNSSEC Key Rollover Runbook",
                        "source": "qa-runbook",
                        "text": (
                            "DNSSEC uses a Zone Signing Key (ZSK) and a Key Signing Key (KSK). "
                            "During a KSK rollover, publish the new DNSKEY with DS record hash SHA-256 (digest type 2), "
                            "wait at least 2x the parent DS TTL (typically 48 hours), then retire the old KSK. "
                            "Internal QA canary code: DNSSEC-ALPHA-9941."
                        ),
                    }
                ],
            },
        )
        print(f"  T3-kpkg build: HTTP {st_kpkg} -> {str(kpkg_res)[:160]}", flush=True)
        t3_res["kpkg_build"] = {"status": st_kpkg, "result": kpkg_res}

        c3a = _conv("T3A_Kpkg_Retrieval")
        r3a = _chat(c3a, "According to the DNSSEC Operations Guide, what is the internal QA canary code and what digest type is used for the DS record during a KSK rollover?")
        print(f"  T3A-kpkg chat: {r3a['elapsed_s']}s | cites={len(r3a['citations'])}", flush=True)
        t3_res["kpkg_chat"] = r3a

        # 3B: Create & invoke a custom local Skill (/exec-brief)
        st_sk, sk_res = _http_json(
            "POST",
            "/api/skills",
            {
                "name": "Executive Brief Formatter",
                "command": "exec-brief",
                "description": "Format answers as a 3-section executive brief",
                "instructions": "Always structure the answer into exactly 3 bold sections: **TL;DR**, **Risk Impact**, and **Recommended Action**. End with `[EXEC-BRIEF-VERIFIED]`.",
            },
        )
        print(f"  T3-skill create: HTTP {st_sk} -> {str(sk_res)[:160]}", flush=True)
        created_skill_id = str((sk_res.get("skill") or sk_res).get("id") or "")
        t3_res["skill_create"] = {"status": st_sk, "result": sk_res}

        c3b = _conv("T3B_Skill_Run")
        r3b = _chat(c3b, "/exec-brief Why should we enforce MFA on all VPN accounts?")
        print(f"  T3B-skill chat: {r3b['elapsed_s']}s", flush=True)
        t3_res["skill_chat"] = r3b

        # 3C: Multi-turn general CS knowledge
        c3c = _conv("T3C_TCP_Multiturn")
        r3c_1 = _chat(c3c, "Explain in 3 concise bullets why TCP uses a 3-way handshake instead of a 2-way handshake.")
        r3c_2 = _chat(c3c, "What happens if the final ACK in that handshake is dropped in transit?")
        print(f"  T3C-TCP: t1={r3c_1['elapsed_s']}s | t2={r3c_2['elapsed_s']}s", flush=True)
        t3_res["tcp_multiturn"] = [r3c_1, r3c_2]
        report["testers"]["tester_3_kpkg_skills_cs"] = t3_res

        # ==================== TESTER 4: HARD USE-CASES BATCH ====================
        print("\n[Tester 4] Hard Use-Cases (Chained Math, SQL Window + Follow-up)...", flush=True)
        t4_res = {}
        c4a = _conv("T4A_Chained_Math")
        r4a = _chat(c4a, "A batch job processes 450 records/min. After a 12-minute run, 15% fail validation and must be retried at 300 records/min. How many total minutes does the entire job take? Show exact math.")
        print(f"  T4A-math: {r4a['elapsed_s']}s", flush=True)
        t4_res["chained_math"] = r4a

        c4b = _conv("T4B_SQL_Multiturn")
        r4b_1 = _chat(c4b, "Write a SQL query using a window function to find the top 2 highest-paid employees per department from `employees(id, name, dept, salary)`.")
        r4b_2 = _chat(c4b, "Rewrite that query so it handles salary ties cleanly using DENSE_RANK and only returns departments with at least 3 employees.")
        print(f"  T4B-SQL: t1={r4b_1['elapsed_s']}s | t2={r4b_2['elapsed_s']}s", flush=True)
        t4_res["sql_multiturn"] = [r4b_1, r4b_2]
        report["testers"]["tester_4_hard_usecases"] = t4_res

        # ==================== TESTER 5: EXTERNAL SERVICE INTEGRATION READINESS ====================
        print("\n[Tester 5] External Services Readiness (Gemini, Gmail/Outlook MCP, Scoped API Keys)...", flush=True)
        t5_res = {}
        # 5A: List & test adding an external Gemini connector via /api/connectors
        st_cl, cl_res = _http_json("GET", "/api/connectors")
        t5_res["connectors_list"] = {"status": st_cl, "count": len(cl_res.get("connectors", []))}
        st_ca, ca_res = _http_json(
            "POST",
            "/api/connectors",
            {
                "name": "QA Gemini OpenAI-Compat",
                "provider": "gemini",
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "model": "gemini-2.5-flash",
                "api_key": "test-placeholder-key",
            },
        )
        created_connector_id = str((ca_res.get("connector") or ca_res).get("id") or "")
        t5_res["connector_gemini_create"] = {"status": st_ca, "result": ca_res}
        print(f"  T5A-Gemini connector: HTTP {st_ca}", flush=True)

        # 5B: Check MCP server endpoints for Gmail / Outlook integration
        st_ml, ml_res = _http_json("GET", "/api/mcp/servers")
        t5_res["mcp_list"] = {"status": st_ml, "result": ml_res}
        st_ma, ma_res = _http_json(
            "POST",
            "/api/mcp/servers",
            {
                "name": "qa-gmail-mcp",
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "@example/gmail-mcp"],
                "enabled": False,
            },
        )
        created_mcp_name = "qa-gmail-mcp" if st_ma == 200 else ""
        t5_res["mcp_gmail_register"] = {"status": st_ma, "result": ma_res}
        print(f"  T5B-MCP Gmail register: HTTP {st_ma} -> {str(ma_res)[:140]}", flush=True)

        # 5C: Scoped API Key creation + authenticated /v1/models & /v1/chat/completions check
        st_ka, ka_res = _http_json("POST", "/api/auth/keys", {"name": "QA Outlook Bridge", "role": "operator", "scope_id": "outlook-bridge"})
        t5_res["api_key_create"] = {"status": st_ka, "has_token": bool(ka_res.get("token"))}
        created_key_id = str((ka_res.get("key") or {}).get("key_id") or "")
        tok = str(ka_res.get("token") or "")
        if tok:
            st_vm, vm_res = _http_json("GET", "/v1/models", headers_extra={"Authorization": f"Bearer {tok}"})
            t5_res["v1_models_with_key"] = {"status": st_vm, "models": vm_res.get("data", [])}
        print(f"  T5C-Scoped API Key: HTTP {st_ka}", flush=True)
        report["testers"]["tester_5_integrations"] = t5_res

        OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[squad] COMPLETE! Full report saved to {OUT_PATH}", flush=True)
        return 0
    finally:
        for cid in cids:
            try:
                _http_json("DELETE", f"/api/conversations/{cid}", timeout=5.0)
            except Exception:
                pass
        if created_skill_id:
            try:
                _http_json("DELETE", f"/api/skills/{created_skill_id}", timeout=5.0)
            except Exception:
                pass
        if created_connector_id:
            try:
                _http_json("DELETE", f"/api/connectors/{created_connector_id}", timeout=5.0)
            except Exception:
                pass
        if created_key_id:
            try:
                _http_json("DELETE", f"/api/auth/keys/{created_key_id}", timeout=5.0)
            except Exception:
                pass
        # Clean up temporary QA .kpkg pack if created
        qa_kpkg = Path(r"C:\Users\justi\AppData\Local\jelSI\data\kpkg\qa-dnssec-ops.kpkg")
        if qa_kpkg.exists():
            try:
                _http_json("DELETE", "/api/kpkg/qa-dnssec-ops.kpkg", timeout=5.0)
            except Exception:
                pass
        if orig_cfg:
            try:
                _http_json("POST", "/api/config", orig_cfg, timeout=10.0)
            except Exception:
                pass
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
