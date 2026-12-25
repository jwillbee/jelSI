"""Real-World End-to-End Behavioral Audit against the live deployed jelSI.exe.

Runs 10 realistic user workflows through /api/chat/stream (real SSE, real Qwen3-8B-IQ4_XS,
real web search, real .kpkg packs, real Document Studio) and captures FULL responses,
web sources, chart_specs, SVGs, and timing to JSON for human/agent output inspection.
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
OUT_PATH = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\e2e_real_world_audit_report.json")


def _http_json(method: str, path: str, body: dict | None = None, timeout: float = 120.0) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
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


def _run_chat_stream(conv_id: int, message: str, timeout: float = 240.0) -> dict:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{BASE}/api/chat/stream",
        data=json.dumps({"conv_id": conv_id, "message": message}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    statuses: list[str] = []
    done_payload: dict | None = None
    stream_err = ""
    try:
        with OPENER.open(req, timeout=timeout) as r:
            cur_ev = ""
            for raw_ln in r:
                ln = raw_ln.decode("utf-8", errors="replace").rstrip("\r\n")
                if ln.startswith("event:"):
                    cur_ev = ln.split(":", 1)[1].strip()
                elif ln.startswith("data:"):
                    ps = ln.split(":", 1)[1].strip()
                    try:
                        d = json.loads(ps)
                    except Exception:
                        d = {"raw": ps}
                    if cur_ev == "status":
                        statuses.append(f"{d.get('phase')}:{d.get('label')}")
                    elif cur_ev == "done":
                        done_payload = d
                    elif cur_ev == "error":
                        stream_err = str(d)
    except Exception as exc:
        stream_err = f"{type(exc).__name__}: {exc}"

    elapsed = round(time.perf_counter() - t0, 2)
    asst = (done_payload or {}).get("assistant_message") or {}
    meta = asst.get("meta") or {}
    deliv = meta.get("generated_deliverable")
    deliv_summary = None
    if isinstance(deliv, dict):
        deliv_summary = {
            "filename": deliv.get("filename"),
            "format": deliv.get("format"),
            "title": deliv.get("title"),
            "summary": deliv.get("summary"),
            "chart_spec": deliv.get("chart_spec"),
            "svg_text_nodes": re.findall(r"<text[^>]*>([^<]+)</text>", str(deliv.get("preview_svg") or ""))[:40],
        }
    return {
        "elapsed_s": elapsed,
        "stream_error": stream_err,
        "statuses": statuses,
        "model": meta.get("model"),
        "backend": meta.get("backend"),
        "tokens_per_sec": meta.get("tokens_per_sec"),
        "content": asst.get("content", ""),
        "web_sources": [{"title": w.get("title"), "url": w.get("url")} for w in (meta.get("web_sources") or [])],
        "citations": [{"title": c.get("title"), "source": c.get("source")} for c in (meta.get("citations") or [])],
        "doc_output_suggestion": meta.get("doc_output_suggestion"),
        "generated_deliverable": deliv_summary,
    }


def main() -> int:
    if not EXE.exists():
        print(f"FAIL: {EXE} not found")
        return 1

    print(f"[audit] Starting {EXE} --headless --port {PORT}...")
    proc = subprocess.Popen([str(EXE), "--headless", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    orig_cfg = None
    created_convs: list[int] = []
    report: list[dict] = []

    try:
        ready = False
        for _ in range(90):
            try:
                st, _ = _http_json("GET", "/api/health", timeout=2.0)
                if st == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            print("FAIL: jelSI.exe did not start in time")
            return 1

        st, cfg = _http_json("GET", "/api/config")
        assert st == 200
        orig_cfg = {
            "model": dict(cfg.get("model", {})),
            "internet": dict(cfg.get("internet", {})),
        }

        # Ensure Qwen3-8B-IQ4_XS is active and Online Mode is ON for online scenarios
        _http_json("POST", "/api/config", {"internet": {"enabled": True, "auto_search": True}})
        st, act = _http_json("POST", "/api/models/activate", {"active_backend": "llama_cpp", "active_gguf": "Qwen3-8B-IQ4_XS.gguf"}, timeout=120.0)
        print(f"[audit] Active model: {act.get('engine', {}).get('active_model')} (started={act.get('engine_started')})", flush=True)
        assert act.get("engine_started") is True

        def _new_conv(title: str) -> int:
            _, c = _http_json("POST", "/api/conversations", {"title": f"[AUDIT] {title}"})
            cid = int(c["id"])
            created_convs.append(cid)
            return cid

        scenarios = [
            ("1_us_income_vs_col_chart", True, [
                "create a chart displaying the average annual income versus average cost of living (by dollar amount) in the US over the last 100 years"
            ]),
            ("2_grounded_2series_chart", True, [
                "Create a line chart comparing our quarterly revenue vs expenses: Q1 Revenue $120k / Expenses $85k, Q2 Revenue $145k / Expenses $92k, Q3 Revenue $168k / Expenses $101k, Q4 Revenue $195k / Expenses $110k."
            ]),
            ("3_multiturn_apollo_timeline", True, [
                "List 5 major milestones in the Apollo space program with their exact dates and key achievement in a Markdown table.",
                "turn that timeline into a graphic",
            ]),
            ("4_live_weather_search", True, [
                "What is the current weather forecast in Virginia Beach, VA for the next 3 days? Include temperatures and cite your sources."
            ]),
            ("5_roof_slope_math", True, [
                "Explain how to calculate the slope of a roof with a 4-foot rise and 12-foot run, including fraction, percentage, and angle in degrees."
            ]),
            ("6_python_ipv4_validator", True, [
                "Write a Python function `is_valid_ipv4(ip: str) -> bool` without using regex, handling leading zeros and out-of-range octets, and include 4 assert tests."
            ]),
            ("7_soar_triage_kql", True, [
                "An EDR alert shows powershell.exe -enc spawning from WINWORD.EXE followed by HTTPS beacons to 198.51.100.77 every 60s. Provide a concise triage checklist with MITRE ATT&CK IDs and a KQL hunt query."
            ]),
            ("8_pptx_executive_deck", True, [
                "Create a 4-slide executive presentation on why local-first AI reduces enterprise data leakage risk."
            ]),
            ("9_offline_abstention_stock", False, [
                "Give me the exact closing stock price of AAPL on March 14, 2026 and plot it as a chart."
            ]),
        ]

        for name, online, turns in scenarios:
            _http_json("POST", "/api/config", {"internet": {"enabled": online, "auto_search": online}})
            cid = _new_conv(name)
            turn_results = []
            for idx, prompt in enumerate(turns, 1):
                print(f"[audit] Running {name} (turn {idx}/{len(turns)}, online={online})...", flush=True)
                res = _run_chat_stream(cid, prompt)
                turn_results.append({"prompt": prompt, **res})
                vis = re.sub(r"<think>[\s\S]*?</think>\s*", "", res["content"], flags=re.IGNORECASE).strip()
                deliv_tag = res["generated_deliverable"]["title"] if res["generated_deliverable"] else "None"
                print(
                    f"  -> {res['elapsed_s']}s | {res['tokens_per_sec']} tok/s | len={len(vis)} | "
                    f"web={len(res['web_sources'])} | deliv={deliv_tag} | err={res['stream_error'] or 'none'}",
                    flush=True,
                )
            report.append({"scenario": name, "online": online, "turns": turn_results})

        # Scenario 10: Mid-session switch to Qwen3-4B-Q4_K_M and back to Qwen3-8B-IQ4_XS
        print("[audit] Running 10_mid_session_model_switch (8B -> 4B -> 8B)...", flush=True)
        st4, act4 = _http_json("POST", "/api/models/activate", {"active_backend": "llama_cpp", "active_gguf": "Qwen3-4B-Q4_K_M.gguf"}, timeout=120.0)
        cid10 = _new_conv("10_model_switch")
        r4 = _run_chat_stream(cid10, "In 2 sentences, explain the difference between symmetric and asymmetric encryption.")
        st8, act8 = _http_json("POST", "/api/models/activate", {"active_backend": "llama_cpp", "active_gguf": "Qwen3-8B-IQ4_XS.gguf"}, timeout=120.0)
        r8 = _run_chat_stream(cid10, "Now give one real-world protocol that uses both together, in 2 sentences.")
        report.append({
            "scenario": "10_mid_session_model_switch",
            "online": False,
            "switch_4b_ok": bool(st4 == 200 and act4.get("engine_started")),
            "switch_8b_ok": bool(st8 == 200 and act8.get("engine_started")),
            "turns": [
                {"prompt": "symmetric vs asymmetric (4B)", **r4},
                {"prompt": "protocol using both (8B)", **r8},
            ],
        })
        print(f"  -> 4B={r4['elapsed_s']}s ({r4['model']}) | 8B={r8['elapsed_s']}s ({r8['model']})", flush=True)

        OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[audit] COMPLETE! Full report written to {OUT_PATH}", flush=True)
        return 0
    finally:
        # Clean up temporary audit conversations and restore original user config
        for cid in created_convs:
            try:
                _http_json("DELETE", f"/api/conversations/{cid}", timeout=5.0)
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
