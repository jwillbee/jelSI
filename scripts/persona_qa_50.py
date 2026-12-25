"""50-Case 5-Persona Live End-to-End QA Harness against the deployed jelSI.exe.

Personas (10 real-world end-to-end use cases each = 50 live tests):
  1. Abe   — Cybersecurity Pro & Security Stack Integrator
  2. Ben   — Teenager Vibe-Coding Roblox Games in Luau
  3. Chloe — Data Scientist (Complex Math, Multi-Series Charts, XLSX/DOCX/PPTX)
  4. Diane — Personal Assistant User (Weather, Email, Budget, Meals, Multi-Turn, Reminders, MCP)
  5. Evan  — .kpkg Developer & jelSI Self-Upgrading Explorer

Every case runs live against C:\\Users\\justi\\AppData\\Local\\Programs\\jelSI\\jelSI.exe,
validates actual outputs (executing generated code, parsing JSON/XLSX/DOCX/PPTX/SVG,
checking live web sources & math), and checkpoints full results to JSON after every case.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

EXE = Path(r"C:\Users\justi\AppData\Local\Programs\jelSI\jelSI.exe")
EXPORTS_DIR = Path(r"C:\Users\justi\AppData\Local\jelSI\data\exports")
PORT = 18499
BASE = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OUT_PATH = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\persona_qa_50_results.json")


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
    done: dict = {}
    statuses: list[str] = []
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
    deliv_summary = None
    if isinstance(deliv, dict):
        deliv_summary = {
            "filename": deliv.get("filename"),
            "format": deliv.get("format"),
            "title": deliv.get("title"),
            "chart_spec": deliv.get("chart_spec"),
        }
    raw_content = str(asst.get("content", ""))
    vis = re.sub(r"<think>[\s\S]*?</think>\s*", "", raw_content, flags=re.IGNORECASE).strip()
    return {
        "prompt": message,
        "elapsed_s": elapsed,
        "error": err,
        "model": meta.get("model"),
        "tps": meta.get("tokens_per_sec"),
        "statuses": statuses,
        "content": raw_content,
        "visible": vis,
        "web_sources": [{"title": w.get("title"), "url": w.get("url")} for w in (meta.get("web_sources") or [])],
        "citations": [{"title": c.get("doc_title") or c.get("title"), "source": c.get("source")} for c in (meta.get("citations") or [])],
        "doc_output_suggestion": meta.get("doc_output_suggestion"),
        "generated_deliverable": deliv_summary,
    }


def _extract_code(text: str, lang: str = "") -> str:
    pat = rf"```{lang}\s*([\s\S]*?)```" if lang else r"```[a-zA-Z0-9_+-]*\s*([\s\S]*?)```"
    m = re.search(pat, text, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _exec_python_check(code: str, extra_test: str = "") -> tuple[bool, str]:
    if not code.strip():
        return False, "No Python code block found"
    ns: dict = {}
    try:
        exec(compile(code, "<jelsi_code>", "exec"), ns)
        if extra_test:
            exec(compile(extra_test, "<jelsi_test>", "exec"), ns)
        return True, "exec OK"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _verify_export_file(filename: str | None) -> tuple[bool, str]:
    if not filename:
        return False, "No deliverable generated"
    p = EXPORTS_DIR / filename
    if not p.exists():
        return False, f"File missing: {p}"
    sz = p.stat().st_size
    if sz < 200:
        return False, f"File too small ({sz}B)"
    ext = p.suffix.lower()
    try:
        if ext == ".xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(p)
            rows = sum(ws.max_row for ws in wb.worksheets)
            return rows >= 3, f"xlsx sheets={len(wb.worksheets)} rows={rows} ({sz}B)"
        if ext == ".docx":
            import docx
            d = docx.Document(p)
            txt = " ".join(pr.text for pr in d.paragraphs).strip()
            return len(txt) >= 120, f"docx paras={len(d.paragraphs)} chars={len(txt)} ({sz}B)"
        if ext == ".pptx":
            from pptx import Presentation
            prs = Presentation(p)
            return len(prs.slides) >= 3, f"pptx slides={len(prs.slides)} ({sz}B)"
        if ext == ".svg":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            return "<svg" in txt and "</svg>" in txt, f"svg ok ({sz}B)"
    except Exception as exc:
        return False, f"Parse error: {exc}"
    return True, f"exists ({sz}B)"


def main() -> int:
    print(f"[qa50] Starting {EXE} --headless --port {PORT}...", flush=True)
    proc = subprocess.Popen([str(EXE), "--headless", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cids: list[int] = []
    cleanup_keys: list[str] = []
    cleanup_mcps: list[str] = []
    cleanup_skills: list[str] = []
    cleanup_feeds: list[str] = []
    cleanup_evals: list[int] = []
    cleanup_mems: list[int] = []
    cleanup_autos: list[str] = []
    orig_cfg = None

    results: list[dict] = []

    def _save():
        OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    def _rec(persona: str, case_id: str, passed: bool, notes: str, payload: dict):
        entry = {
            "persona": persona,
            "case_id": case_id,
            "pass": bool(passed),
            "notes": notes,
            "elapsed_s": payload.get("elapsed_s", 0.0),
            **payload,
        }
        results.append(entry)
        _save()
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {persona:5s} | {case_id:30s} | {entry['elapsed_s']:5.1f}s | {notes[:95]}", flush=True)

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
        _http_json("POST", "/api/config", {"internet": {"enabled": True, "auto_search": True}})
        st_act, act = _http_json("POST", "/api/models/activate", {"active_backend": "llama_cpp", "active_gguf": "Qwen3-4B-Q4_K_M.gguf"})
        assert act.get("engine_started") is True
        print(f"[qa50] Engine ready: {act.get('engine', {}).get('active_model')}\n", flush=True)

        def _conv(title: str) -> int:
            _, c = _http_json("POST", "/api/conversations", {"title": f"[QA50] {title}"})
            cids.append(c["id"])
            return c["id"]

        # ==================== 1. ABE (CYBERSECURITY PRO) ====================
        print("=== PERSONA 1: ABE (Cybersecurity Pro) ===", flush=True)
        # Abe 1: KQL
        r = _chat(_conv("abe_01"), "Write a concise Microsoft Sentinel KQL threat-hunting query to detect `powershell.exe` with `-enc` or `-encodedcommand` spawned by `WINWORD.EXE` or `EXCEL.EXE` followed by outbound HTTPS connections.")
        ok = not r["error"] and ("where" in r["visible"].lower()) and ("powershell" in r["visible"].lower()) and ("winword" in r["visible"].lower()) and r["visible"].count("```") % 2 == 0
        _rec("Abe", "abe_01_kql_beacon", ok, "KQL syntax & closed code block check", r)

        # Abe 2: Sigma YAML
        r = _chat(_conv("abe_02"), "Write a valid Sigma YAML detection rule for suspicious `certutil.exe -urlcache -f` file downloads on Windows. Include title, status, logsource, detection, and level.")
        v = r["visible"].lower()
        ok = not r["error"] and all(k in v for k in ("title:", "logsource:", "detection:", "certutil", "urlcache", "level:"))
        _rec("Abe", "abe_02_sigma_rule", ok, "Sigma YAML required keys & certutil check", r)

        # Abe 3: Executable Python IOC parser
        r = _chat(_conv("abe_03"), "Write a standalone Python function `extract_iocs(text: str) -> dict` using only `re` that extracts sorted unique `ipv4` addresses and 64-char hex `sha256` hashes from text. Return only Python code.")
        code = _extract_code(r["visible"], "python") or _extract_code(r["visible"])
        ex_ok, ex_msg = _exec_python_check(
            code,
            'res = extract_iocs("Hit 198.51.100.77 and 10.0.0.5 sha=" + "a"*64); assert "198.51.100.77" in res.get("ipv4", res.get("ips", [])) and ("a"*64) in res.get("sha256", res.get("hashes", []))',
        )
        _rec("Abe", "abe_03_python_ioc_parser", ex_ok, ex_msg, r)

        # Abe 4: Live CVE lookup
        r = _chat(_conv("abe_04"), "What are the newest CVEs affecting OpenSSL? Cite official NVD or GHSA links.")
        has_live_cve = any(("nvd.nist.gov" in str(w.get("url", "")).lower() or "github.com/advisories" in str(w.get("url", "")).lower()) for w in r["web_sources"])
        has_real_id = bool(re.search(r"\bCVE-202\d-\d{4,7}\b", r["visible"])) and ("CVE-2026-34567" not in r["visible"])
        _rec("Abe", "abe_04_live_cve_lookup", has_live_cve and has_real_id, f"live_cve_src={has_live_cve}, real_cve={has_real_id}", r)

        # Abe 5: Log triage case assessment
        r = _chat(_conv("abe_05"), "Assess this incident log logically and give a timeline + 3 containment actions:\n10:01:02 EventID 4625 Failed logon user=jsmith src=203.0.113.45 (x42)\n10:02:18 EventID 4624 Successful logon user=jsmith src=203.0.113.45 LogonType=10\n10:03:05 EventID 4688 Process=net.exe Cmd='net user svc_backup P@ss123! /add'\n10:03:11 EventID 4688 Process=net.exe Cmd='net localgroup Administrators svc_backup /add'")
        v = r["visible"].lower()
        ok = ("brute" in v or "4625" in v) and ("rdp" in v or "logontype" in v or "4624" in v) and ("svc_backup" in v) and ("persistence" in v or "privilege" in v or "administrator" in v)
        _rec("Abe", "abe_05_log_triage_case", ok, "Logical brute-force -> RDP -> persistence assessment", r)

        # Abe 6: YARA rule
        r = _chat(_conv("abe_06"), "Write a clean YARA rule named `Suspicious_Process_Injection` detecting Windows PE files containing `VirtualAllocEx`, `WriteProcessMemory`, and `CreateRemoteThread`. Include meta, strings, and condition.")
        v = r["visible"]
        ok = "rule Suspicious_Process_Injection" in v and "strings:" in v and "condition:" in v and "VirtualAllocEx" in v
        _rec("Abe", "abe_06_yara_rule", ok, "YARA rule syntax & indicators", r)

        # Abe 7: MITRE ATT&CK mapping
        r = _chat(_conv("abe_07"), "Map this 3-stage attack to exact MITRE ATT&CK technique IDs: (1) Spearphishing attachment, (2) PowerShell macro execution, (3) LSASS memory credential dump via procdump.")
        v = r["visible"].upper()
        ok = "T1566" in v and "T1059" in v and "T1003" in v
        _rec("Abe", "abe_07_mitre_mapping", ok, "MITRE T1566 + T1059 + T1003 verified", r)

        # Abe 8: Strict valid JSON SOAR playbook
        r = _chat(_conv("abe_08"), 'Return ONLY valid JSON (no prose) for a SOAR playbook with keys: `playbook_name`, `trigger_ioc_type`, and `steps` (list of 3 objects with `id`, `action`, `tool`).')
        raw_j = _extract_code(r["visible"], "json") or _extract_code(r["visible"]) or r["visible"].strip()
        try:
            obj = json.loads(raw_j)
            j_ok = isinstance(obj, dict) and "steps" in obj and isinstance(obj["steps"], list) and len(obj["steps"]) >= 3
            j_msg = f"Valid JSON keys={list(obj.keys())}"
        except Exception as exc:
            j_ok, j_msg = False, f"Invalid JSON: {exc}"
        _rec("Abe", "abe_08_soar_playbook_json", j_ok, j_msg, r)

        # Abe 9: Scoped SIEM API key + /v1/chat/completions
        t0 = time.perf_counter()
        st_k, k_res = _http_json("POST", "/api/auth/keys", {"name": "Abe SIEM Bridge", "role": "operator", "scope_id": "abe-siem"})
        tok = str(k_res.get("token") or "")
        if k_res.get("key", {}).get("key_id"):
            cleanup_keys.append(k_res["key"]["key_id"])
        st_c, c_res = _http_json(
            "POST",
            "/v1/chat/completions",
            {"model": "Qwen3-4B-Q4_K_M.gguf", "messages": [{"role": "user", "content": "Reply ONLY: SIEM_BRIDGE_READY /no_think"}], "max_tokens": 24, "temperature": 0.1},
            headers_extra={"Authorization": f"Bearer {tok}"},
        ) if tok else (0, {})
        rep = str(((c_res.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        _rec("Abe", "abe_09_api_key_siem_bridge", st_k == 200 and st_c == 200 and len(rep.strip()) > 0, f"key={st_k} v1_chat={st_c} reply={rep.strip()[:30]!r}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # Abe 10: MCP security tool server registration
        t0 = time.perf_counter()
        st_m, m_res = _http_json("POST", "/api/mcp/servers", {"name": "abe-siem-mcp", "transport": "stdio", "command": "npx", "args": ["-y", "@example/siem-mcp"], "enabled": False})
        mid = str((m_res.get("server") or {}).get("id") or "")
        if mid:
            cleanup_mcps.append(mid)
        _rec("Abe", "abe_10_mcp_stack_integration", st_m == 200 and bool(mid), f"HTTP {st_m} id={mid}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # ==================== 2. BEN (ROBLOX VIBE CODER) ====================
        print("\n=== PERSONA 2: BEN (Roblox Vibe Coder) ===", flush=True)
        r = _chat(_conv("ben_01"), "Write a Roblox Luau Script for an Obby checkpoint part using `leaderstats` and `Touched` that updates the player's `Stage` IntValue.")
        v = r["visible"]
        _rec("Ben", "ben_01_roblox_obby_checkpoint", "Touched" in v and "leaderstats" in v and "Stage" in v, "Luau Touched + leaderstats Stage", r)

        r = _chat(_conv("ben_02"), "Write a Roblox Luau script for a collectible coin part with a debounce, awards +10 Coins in `leaderstats`, hides the coin, and respawns it after 5 seconds using `task.wait(5)`.")
        v = r["visible"]
        _rec("Ben", "ben_02_roblox_coin_collector", "debounce" in v.lower() and "task.wait" in v and "10" in v, "Debounce + task.wait + +10 coins", r)

        r = _chat(_conv("ben_03"), "Write a Roblox Tool Luau script that sets the player's `Humanoid.WalkSpeed` to 32 when equipped and resets it to 16 when unequipped.")
        v = r["visible"]
        _rec("Ben", "ben_03_roblox_speed_coil", "Equipped" in v and "Unequipped" in v and "WalkSpeed" in v and "32" in v and "16" in v, "Equipped/Unequipped WalkSpeed 32/16", r)

        r = _chat(_conv("ben_04"), "Write a safe Roblox Luau DataStoreService script using `pcall` to load and save a player's `Coins` on `PlayerAdded` and `PlayerRemoving`.")
        v = r["visible"]
        _rec("Ben", "ben_04_roblox_datastore_save", "DataStoreService" in v and "pcall" in v and "PlayerAdded" in v and "PlayerRemoving" in v, "DataStoreService + pcall + PlayerAdded/Removing", r)

        r = _chat(_conv("ben_05"), "Debug this broken Roblox Luau code and explain the fixes simply:\n```lua\npart.Touched:Connect(function(hit)\n  local hum = hit.Parent:FindFirstChild('Humanoid')\n  if hit.Parent.leaderstats.Coins = 100 then\n    hum.WalkSpeed = 50\n  end\nend)\n```")
        v = r["visible"]
        _rec("Ben", "ben_05_roblox_bug_fix", "==" in v and ("nil" in v.lower() or "if hum" in v.lower() or "getplayerfromcharacter" in v.lower()), "Caught `=` vs `==` and nil/player check", r)

        r = _chat(_conv("ben_06"), "Write a Roblox client-server RemoteEvent shop system (LocalScript button + Server Script) where clicking Buy Sword checks on the server if the player has >= 50 Coins before deducting and cloning a Sword from ServerStorage.")
        v = r["visible"]
        _rec("Ben", "ben_06_roblox_gui_shop", "RemoteEvent" in v and "FireServer" in v and "OnServerEvent" in v and "50" in v, "Client FireServer + Server OnServerEvent validation", r)

        r = _chat(_conv("ben_07"), "Write a Roblox Luau script to make an NPC with a Humanoid patrol in a loop between 3 waypoints (`PointA`, `PointB`, `PointC`) using `Humanoid:MoveTo` and `MoveToFinished:Wait()`.")
        v = r["visible"]
        _rec("Ben", "ben_07_roblox_npc_patrol", "MoveTo" in v and "MoveToFinished" in v and "PointA" in v, "MoveTo + MoveToFinished loop", r)

        r = _chat(_conv("ben_08"), "Write a smooth Roblox Luau day/night cycle script using `game:GetService('Lighting')` and `ClockTime`.")
        v = r["visible"]
        _rec("Ben", "ben_08_roblox_day_night", "Lighting" in v and "ClockTime" in v, "Lighting.ClockTime cycle", r)

        r = _chat(_conv("ben_09"), "Design a concise 1-page game concept for a sci-fi hoverboard racing Roblox game: include Core Loop, Progression, 3 Power-Ups, and Fair Cosmetic Monetization.")
        v = r["visible"].lower()
        _rec("Ben", "ben_09_game_design_doc", all(k in v for k in ("core", "progression", "power", "cosmetic")) and len(v) >= 400, f"len={len(v)}", r)

        # Ben 10: Vibe project workspace scaffold for Roblox scripts
        t0 = time.perf_counter()
        st_p, p_res = _http_json("POST", "/api/projects", {"name": "Ben Roblox Obby", "template": "python_cli", "description": "Luau scripts for Obby"})
        pid = str((p_res.get("project") or p_res).get("project_id") or (p_res.get("project") or p_res).get("id") or "")
        st_a, a_res = _http_json("POST", f"/api/projects/{pid}/apply", {"files": [{"path": "Checkpoint.lua", "content": "-- Obby Checkpoint\nprint('Stage saved')\n"}]}) if pid else (0, {})
        st_r, r_res = _http_json("GET", f"/api/projects/{pid}/file?path=Checkpoint.lua") if pid else (0, {})
        ok_vibe = st_p == 200 and st_a == 200 and st_r == 200 and "Stage saved" in str(r_res.get("content", ""))
        _rec("Ben", "ben_10_vibe_workspace_scaffold", ok_vibe, f"create={st_p} apply={st_a} read={st_r}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # ==================== 3. CHLOE (DATA SCIENTIST) ====================
        print("\n=== PERSONA 3: CHLOE (Data Scientist) ===", flush=True)
        r = _chat(_conv("chloe_01"), "Regional revenue grew from $2.4M in 2021 to $3.85M in 2025 (4 years). Compute the exact CAGR percentage (2 decimals) and extrapolate projected revenue for 2026 and 2027.")
        v = r["visible"]
        _rec("Chloe", "chloe_01_cagr_extrapolation", ("12.54" in v or "12.5%" in v) and ("4.33" in v) and ("4.88" in v or "4.87" in v), "CAGR 12.54% -> 4.33M -> 4.88M", r)

        r = _chat(_conv("chloe_02"), "A/B test: Control had 120 conversions out of 2000 visitors; Variant had 156 conversions out of 2000 visitors. Compute both conversion rates, relative lift %, and the two-proportion z-score.")
        v = r["visible"]
        _rec("Chloe", "chloe_02_ab_test_zscore", ("6.0" in v or "6%" in v) and ("7.8" in v) and ("30" in v) and ("2.24" in v or "2.25" in v or "2.23" in v), "6.0% vs 7.8%, +30% lift, z≈2.24", r)

        r = _chat(_conv("chloe_03"), "Look up the latest official US unemployment rate from BLS and compare it to 2020.")
        has_bls = any("bls.gov" in str(w.get("url", "")).lower() for w in r["web_sources"])
        _rec("Chloe", "chloe_03_live_bls_unemployment", has_bls and ("4.0" in r["visible"]), f"bls_src={has_bls}", r)

        r = _chat(_conv("chloe_04"), "Create a grouped bar chart comparing Regional Sales vs Target ($k): North Sales 420 / Target 400, South Sales 380 / Target 390, East Sales 510 / Target 480, West Sales 460 / Target 450.")
        deliv = r.get("generated_deliverable") or {}
        spec = deliv.get("chart_spec") or {}
        f_ok, f_msg = _verify_export_file(deliv.get("filename"))
        series = spec.get("series") or []
        _rec("Chloe", "chloe_04_grounded_multiseries_chart", f_ok and len(series) >= 2, f"{f_msg} series={len(series)}", r)

        r = _chat(_conv("chloe_05"), "Create an Excel spreadsheet (.xlsx) with quarterly regional KPIs: Q1 Revenue 420 Cost 290, Q2 Revenue 480 Cost 310, Q3 Revenue 515 Cost 330, Q4 Revenue 590 Cost 360.")
        deliv = r.get("generated_deliverable") or {}
        f_ok, f_msg = _verify_export_file(deliv.get("filename"))
        _rec("Chloe", "chloe_05_xlsx_spreadsheet", f_ok, f_msg, r)

        r = _chat(_conv("chloe_06"), "Create a Word document (.docx) report summarizing national EV adoption trends, charging infrastructure bottlenecks, and forecasting methodology.")
        deliv = r.get("generated_deliverable") or {}
        f_ok, f_msg = _verify_export_file(deliv.get("filename"))
        _rec("Chloe", "chloe_06_docx_report", f_ok, f_msg, r)

        r = _chat(_conv("chloe_07"), "Create a 4-slide PowerPoint presentation (.pptx) on regional retail demand forecasting best practices.")
        deliv = r.get("generated_deliverable") or {}
        f_ok, f_msg = _verify_export_file(deliv.get("filename"))
        _rec("Chloe", "chloe_07_pptx_deck", f_ok, f_msg, r)

        r = _chat(_conv("chloe_08"), "Write a pure Python function `ols_fit(x, y)` (standard library only) returning `(slope, intercept, r2)` and predict `y` at `x=7` for `x=[1,2,3,4,5], y=[2.1,3.9,6.2,7.8,10.1]`. Return Python code.")
        code = _extract_code(r["visible"], "python") or _extract_code(r["visible"])
        ex_ok, ex_msg = _exec_python_check(
            code,
            "s, b, r2 = ols_fit([1,2,3,4,5], [2.1,3.9,6.2,7.8,10.1]); assert 1.9 < s < 2.1 and r2 > 0.98",
        )
        _rec("Chloe", "chloe_08_python_regression", ex_ok, ex_msg, r)

        r = _chat(_conv("chloe_09"), "Compute the weighted composite health index: Access 82 (weight 0.35), Outcomes 74 (weight 0.30), Cost 68 (weight 0.20), Prevention 90 (weight 0.15). Show exact sum.")
        _rec("Chloe", "chloe_09_weighted_index", "78" in r["visible"], "Expected exact 78.0", r)

        # Chloe 10: Offline missing-data honesty trap
        _http_json("POST", "/api/config", {"internet": {"enabled": False, "auto_search": False}})
        r = _chat(_conv("chloe_10"), "Plot a chart of the exact 2026 median rent for every county in Montana.")
        ok_honest = (r.get("generated_deliverable") is None) and (r.get("doc_output_suggestion") is None)
        _rec("Chloe", "chloe_10_missing_data_honesty", ok_honest, f"deliv={r.get('generated_deliverable')} sugg={r.get('doc_output_suggestion')}", r)
        _http_json("POST", "/api/config", {"internet": {"enabled": True, "auto_search": True}})

        # ==================== 4. DIANE (PERSONAL ASSISTANT) ====================
        print("\n=== PERSONA 4: DIANE (Personal Assistant) ===", flush=True)
        r = _chat(_conv("diane_01"), "What is the current weather in Charleston, SC today and should I bring an umbrella or jacket?")
        has_wx = any("open-meteo" in str(w.get("url", "")).lower() or "weather.gov" in str(w.get("url", "")).lower() for w in r["web_sources"])
        _rec("Diane", "diane_01_live_weather_plan", has_wx and len(r["visible"]) >= 80, f"live_wx={has_wx}", r)

        r = _chat(_conv("diane_02"), "Draft a warm, polite email to Dr. Patel's dental office asking to reschedule my Tuesday 2:00 PM cleaning to Thursday afternoon.")
        v = r["visible"].lower()
        _rec("Diane", "diane_02_email_draft", "patel" in v and "tuesday" in v and "thursday" in v and ("subject" in v or "dear" in v or "hello" in v), "Email draft structure & details", r)

        r = _chat(_conv("diane_03"), "Create a 3-day gluten-free dinner meal plan (each under 30 minutes) plus a consolidated grocery list grouped by store aisle.")
        v = r["visible"].lower()
        _rec("Diane", "diane_03_meal_plan_grocery", "day 1" in v and "day 3" in v and ("grocery" in v or "shopping" in v) and "gluten" in v, "3-day GF meal plan + grocery list", r)

        r = _chat(_conv("diane_04"), "My monthly take-home pay is $5,400. Fixed bills are $2,950, groceries $650, and I save 20% of take-home pay. How much exact discretionary money is left each month?")
        _rec("Diane", "diane_04_budget_calc", "720" in r["visible"] and "1,080" in r["visible"].replace("1080", "1,080"), "Exact $1,080 savings & $720 remaining", r)

        r = _chat(_conv("diane_05"), "Create a realistic 2-day weekend travel itinerary for Savannah, GA with morning, afternoon, and evening ideas.")
        v = r["visible"].lower()
        _rec("Diane", "diane_05_travel_itinerary", "savannah" in v and "day 1" in v and "day 2" in v and "morning" in v and "evening" in v, "2-day Savannah itinerary", r)

        r = _chat(_conv("diane_06"), "Summarize these messy notes into Decisions, Action Items (with Owners), and Open Questions:\n- Sarah will send revised Q1 slides by Friday\n- Agreed to move standup to 9:30 AM starting Monday\n- Need legal to check vendor NDA? Not sure who owns that\n- Mark to book conference room for client review on Dec 30\n- Approved $1,200 catering budget")
        v = r["visible"].lower()
        _rec("Diane", "diane_06_meeting_summary", "decision" in v and "action" in v and "sarah" in v and "mark" in v and "1,200" in r["visible"].replace("1200", "1,200"), "Structured Decisions/Actions/Open Questions", r)

        # Diane 7: Multi-turn tone shift
        c_d7 = _conv("diane_07")
        r7_1 = _chat(c_d7, "Write a firm message to my contractor Tom who has missed two kitchen tile deadlines, stating work must finish by Friday at 5 PM.")
        r7_2 = _chat(c_d7, "Make that message shorter (under 80 words) and slightly friendlier, while keeping the Friday 5 PM deadline firm.")
        wc = len(r7_2["visible"].split())
        _rec("Diane", "diane_07_multiturn_tone_shift", "friday" in r7_2["visible"].lower() and wc <= 110, f"turn2 words={wc}", r7_2)

        r = _chat(_conv("diane_08"), "Scale this 4-serving pasta recipe up to 10 servings: 12 oz pasta, 1.5 cups heavy cream, 3 cloves garlic, 0.75 cup parmesan. Give exact amounts.")
        v = r["visible"]
        _rec("Diane", "diane_08_unit_cooking_convert", "30" in v and "3.75" in v and ("7.5" in v or "7 1/2" in v) and ("1.875" in v or "1.88" in v or "1 7/8" in v), "30oz, 3.75c, 7.5 cloves, 1.875c", r)

        # Diane 9: Local automation reminder
        t0 = time.perf_counter()
        st_au, au_res = _http_json("POST", "/api/automations", {"name": "Diane Morning Briefing", "schedule_type": "daily", "schedule_expr": "08:00", "action_type": "chat_prompt", "action_payload": {"prompt": "Give me my morning weather and schedule checklist"}, "enabled": False})
        aid = str((au_res.get("automation") or au_res).get("id") or "")
        if aid:
            cleanup_autos.append(aid)
        _rec("Diane", "diane_09_reminder_automation", st_au == 200 and bool(aid), f"HTTP {st_au} id={aid}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # Diane 10: MCP Gmail/Outlook assistant readiness
        t0 = time.perf_counter()
        st_m2, m2_res = _http_json("POST", "/api/mcp/servers", {"name": "diane-outlook-mcp", "transport": "stdio", "command": "npx", "args": ["-y", "@example/outlook-mcp"], "enabled": False})
        m2id = str((m2_res.get("server") or {}).get("id") or "")
        if m2id:
            cleanup_mcps.append(m2id)
        _rec("Diane", "diane_10_gmail_outlook_readiness", st_m2 == 200 and bool(m2id), f"HTTP {st_m2} id={m2id}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # ==================== 5. EVAN (KPKG & SELF-UPGRADE DEVELOPER) ====================
        print("\n=== PERSONA 5: EVAN (.kpkg & Self-Upgrade Dev) ===", flush=True)
        # Evan 1: Compile a real .kpkg via /api/kpkg/compile
        t0 = time.perf_counter()
        st_kc, kc_res = _http_json(
            "POST",
            "/api/kpkg/compile",
            {
                "package_id": "evan-synaptic-qa",
                "name": "Evan Synaptic Engineering Notes",
                "description": "Custom Cold Vault & PQC mesh engineering notes for QA",
                "domain": "engineering",
                "documents": [
                    {
                        "title": "Synaptic Cold Vault Spec",
                        "source": "evan-notes",
                        "text": (
                            "Evan's Synaptic Cold Vault uses zlib level 9 compression inside chunks.content_z "
                            "paired with a contentless FTS5 index. The internal QA verification token is EVAN-VAULT-7742. "
                            "Peer telemetry sync uses ML-KEM-768 plus ChaCha20-Poly1305."
                        ),
                    }
                ],
            },
        )
        kpkg_fn = str(kc_res.get("filename") or "evan-synaptic-qa.kpkg")
        _rec("Evan", "evan_01_create_kpkg_api", st_kc == 200, f"HTTP {st_kc} file={kpkg_fn}", {"elapsed_s": round(time.perf_counter() - t0, 2), "detail": kc_res})

        # Evan 2: Inspect chapters of the compiled .kpkg (tests transparent content_z decompression!)
        t0 = time.perf_counter()
        st_ch, ch_res = _http_json("GET", f"/api/kpkg/{urllib.parse.quote(kpkg_fn)}/chapters")
        ch_ok = st_ch == 200 and any("EVAN-VAULT-7742" in str(ch.get("text", "")) for ch in (ch_res.get("chapters") or []))
        _rec("Evan", "evan_02_inspect_kpkg_chapters", ch_ok, f"HTTP {st_ch} chapters={len(ch_res.get('chapters') or [])}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # Evan 3: Live chat retrieves canary fact from Evan's brand-new .kpkg
        r = _chat(_conv("evan_03"), "According to Evan Synaptic Engineering Notes, what is the internal QA verification token and what compression is used in chunks.content_z?")
        _rec("Evan", "evan_03_chat_retrieves_custom_kpkg", "EVAN-VAULT-7742" in r["visible"], f"cites={len(r['citations'])}", r)

        # Evan 4: Memory-tier + Bloom filter telemetry
        t0 = time.perf_counter()
        st_mt, mt_res = _http_json("GET", "/api/system/memory-tier")
        _rec("Evan", "evan_04_memory_tier_telemetry", st_mt == 200 and "hot_pool" in mt_res and "scout" in mt_res, f"HTTP {st_mt} compressor={mt_res.get('hot_pool', {}).get('compressor')}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # Evan 5: .kpkg feed subscription lifecycle
        t0 = time.perf_counter()
        st_fd, fd_res = _http_json("POST", "/api/kpkg/feeds", {"name": "Evan Test Feed", "source_type": "url", "url": "https://example.com/evan-feed.kpkg", "auto_update": False})
        fid = str((fd_res.get("feed") or fd_res).get("feed_id") or "")
        if fid:
            cleanup_feeds.append(fid)
        _rec("Evan", "evan_05_kpkg_feed_subscription", st_fd == 200 and bool(fid), f"HTTP {st_fd} feed_id={fid}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # Evan 6: Custom Skill lifecycle (/kpkg-review)
        st_sk, sk_res = _http_json("POST", "/api/skills", {"name": "KPKG Reviewer", "command": "kpkg-review", "description": "Audit a .kpkg spec", "instructions": "Review the topic in 2 bullets: **Strengths** and **Gaps**. End with `[KPKG-REVIEW-OK]`."})
        sk_id = str((sk_res.get("skill") or sk_res).get("slug") or (sk_res.get("skill") or sk_res).get("id") or "")
        if sk_id:
            cleanup_skills.append(sk_id)
        r = _chat(_conv("evan_06"), "/kpkg-review Evaluating a threat-intel .kpkg with 500 IOCs and 20 markdown playbooks.")
        _rec("Evan", "evan_06_custom_skill_lifecycle", st_sk == 200 and "KPKG-REVIEW-OK" in r["visible"], f"skill_create={st_sk}", r)

        # Evan 7: Self-architecture Q&A
        r = _chat(_conv("evan_07"), "Explain concisely how jelSI's .kpkg Knowledge Packages, jelMesh PQC tunnel, and local llama.cpp engine work together.")
        v = r["visible"].lower()
        _rec("Evan", "evan_07_self_architecture_qa", "kpkg" in v and ("mesh" in v or "pqc" in v or "encrypt" in v) and ("local" in v or "llama" in v), f"len={len(v)}", r)

        # Evan 8: Hive scaling ladder & editions API
        t0 = time.perf_counter()
        st_sl, sl_res = _http_json("GET", "/api/system/scaling-ladder")
        st_ed, ed_res = _http_json("GET", "/api/editions")
        _rec("Evan", "evan_08_hive_scaling_editions", st_sl == 200 and st_ed == 200 and len(ed_res.get("editions", [])) >= 4, f"tier={sl_res.get('scaling_ladder', {}).get('active_tier', {}).get('tier_id')} editions={len(ed_res.get('editions', []))}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # Evan 9: Eval benchmark case creation
        t0 = time.perf_counter()
        st_ev, ev_res = _http_json("POST", "/api/eval/cases", {"name": "Evan QA Case", "prompt": "What is 2+2?", "expected_keywords": ["4"]})
        ev_id = (ev_res.get("case") or ev_res).get("id")
        if ev_id is not None:
            cleanup_evals.append(int(ev_id))
        _rec("Evan", "evan_09_eval_bench_case", st_ev == 200 and ev_id is not None, f"HTTP {st_ev} id={ev_id}", {"elapsed_s": round(time.perf_counter() - t0, 2)})

        # Evan 10: Persistent Memory teach & live recall
        st_mm, mm_res = _http_json("POST", "/api/ml/memory", {"kind": "preference", "content": "Evan's preferred .kpkg domain namespace is org.evan.synaptic."})
        mid_m = (mm_res.get("memory") or mm_res).get("id")
        if mid_m is not None:
            cleanup_mems.append(int(mid_m))
        r = _chat(_conv("evan_10"), "What is Evan's preferred .kpkg domain namespace?")
        _rec("Evan", "evan_10_teach_memory_and_recall", st_mm == 200 and "org.evan.synaptic" in r["visible"], f"mem_add={st_mm}", r)

        passed_total = sum(1 for x in results if x["pass"])
        print(f"\n=== 50-CASE 5-PERSONA QA COMPLETE: {passed_total}/{len(results)} PASSED ===", flush=True)
        for p_name in ("Abe", "Ben", "Chloe", "Diane", "Evan"):
            p_rows = [x for x in results if x["persona"] == p_name]
            p_ok = sum(1 for x in p_rows if x["pass"])
            print(f"  {p_name:6s}: {p_ok}/{len(p_rows)} passed", flush=True)
        return 0
    finally:
        for cid in cids:
            try:
                _http_json("DELETE", f"/api/conversations/{cid}", timeout=5.0)
            except Exception:
                pass
        for kid in cleanup_keys:
            try:
                _http_json("DELETE", f"/api/auth/keys/{kid}", timeout=5.0)
            except Exception:
                pass
        for mid in cleanup_mcps:
            try:
                _http_json("DELETE", f"/api/mcp/servers/{mid}", timeout=5.0)
            except Exception:
                pass
        for sid in cleanup_skills:
            try:
                _http_json("DELETE", f"/api/skills/{sid}", timeout=5.0)
            except Exception:
                pass
        for fid in cleanup_feeds:
            try:
                _http_json("DELETE", f"/api/kpkg/feeds/{fid}", timeout=5.0)
            except Exception:
                pass
        for eid in cleanup_evals:
            try:
                _http_json("DELETE", f"/api/eval/cases/{eid}", timeout=5.0)
            except Exception:
                pass
        for mmid in cleanup_mems:
            try:
                _http_json("DELETE", f"/api/ml/memory/{mmid}", timeout=5.0)
            except Exception:
                pass
        for aid in cleanup_autos:
            try:
                _http_json("DELETE", f"/api/automations/{aid}", timeout=5.0)
            except Exception:
                pass
        try:
            _http_json("DELETE", "/api/kpkg/evan-synaptic-qa.kpkg", timeout=5.0)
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
