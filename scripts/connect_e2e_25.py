"""25-Turn Live End-to-End Test (5 per Persona x 5 Personas) Exercising New Connect Feeds & Services.

Runs live against the deployed Windows jelSI.exe:
  - Tests Connect API toggle/enable for persona-relevant feeds (NVD/GHSA, Cybersecurity News,
    Hacker News, US BLS/FRED, US Census, Weather Open-Meteo, Reuters News, Wikipedia, arXiv/PubMed)
  - Runs 5 live chat turns per persona (25 total, 5 preserved conversations in jelSI sidebar)
  - Verifies actual outputs, web grounding, deliverables, and zero panics/glitches.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, r"C:\Users\justi\.gemini\antigravity\scratch\jeLLM\scripts")
import next100_live_runner as nr

PORT = 18499
BASE = f"http://127.0.0.1:{PORT}"
EXE = r"C:\Users\justi\AppData\Local\Programs\jelSI\jelSI.exe"
OUT = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\connect_e2e_25.json")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _api(method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    with OPENER.open(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


SUITES = [
    {
        "persona": "Abe",
        "title": "[Connect E2E · Abe] Cybersecurity Feeds, Live CVEs & SOAR",
        "enable_connectors": ["nvd_ghsa_cve", "cisa_kev", "news_cyber_infosec"],
        "turns": [
            ("c_abe_1", "Look up the newest security advisories or CVEs affecting OpenSSH using official NVD or GitHub Security Advisories.", [["openssh", "cve", "advis", "ghsa", "nvd"]], None, True),
            ("c_abe_2", "Write a concise Sigma detection rule in YAML to alert on suspicious PowerShell encoded commands (`-EncodedCommand` or `-enc`).", [["title:", "detection:", "selection", "powershell"]], None, False),
            ("c_abe_3", "List 3 immediate containment actions if a compromised service account is detected authenticating from an unknown external IP.", [["disable", "revoke", "reset", "block", "isolate"]], None, False),
            ("c_abe_4", "Write a short Python function `extract_ipv4s(text)` using `re` that returns a deduplicated sorted list of IPv4 addresses.", [["def extract_ipv4s", "import re"]], None, False),
            ("c_abe_5", "Explain in 2 sentences how a MISP / STIX-TAXII threat feed integrated into jelSOAR improves SOC alert triage.", [["misp", "ioc", "triage", "threat", "soar"]], None, False),
        ],
    },
    {
        "persona": "Ben",
        "title": "[Connect E2E · Ben] Tech Feeds & Roblox Vibe Coding",
        "enable_connectors": ["news_hackernews", "news_tech_ars"],
        "turns": [
            ("c_ben_1", "Write a Roblox Luau script that awards a player +50 Coins on a `leaderstats` IntValue when they touch a GoldCoin Part, with a 2-second debounce.", [["leaderstats", "touched", "debounce", "50"]], None, False),
            ("c_ben_2", "Write a short Roblox Luau `TweenService` snippet to make that GoldCoin Part spin smoothly in place.", [["tweenservice", "cframe", "tweeninfo"]], None, False),
            ("c_ben_3", "Why should coin rewards always be validated and added by a Server Script instead of a LocalScript?", [["server", "exploit", "client", "cheat"]], None, False),
            ("c_ben_4", "Give 3 fun power-up ideas for a Roblox sci-fi obby game.", [["1.", "2.", "3."]], None, False),
            ("c_ben_5", "Write a Luau table defining 3 shop items (`SpeedCoil`, `GravityCoil`, `Jetpack`) with `Price` and `Description` fields.", [["speedcoil", "gravitycoil", "jetpack", "price"]], None, False),
        ],
    },
    {
        "persona": "Chloe",
        "title": "[Connect E2E · Chloe] Live BLS Data, Math & Chart Export",
        "enable_connectors": ["econ_bls_fred", "data_us_census", "data_world_bank"],
        "turns": [
            ("c_chloe_1", "Look up the latest official US unemployment rate from the Bureau of Labor Statistics (BLS).", [["unemployment", "bls", "labor", "%"]], None, True),
            ("c_chloe_2", "Calculate the exact monthly payment for a $300,000 30-year fixed loan at 6.0% annual interest (0.5% monthly, 360 months).", [["1,798.65", "1798.65", "1,799", "1799"]], None, False),
            ("c_chloe_3", "Compute the exact percentage increase from 42.5 to 58.65.", [["38%", "38.0%", "38.00%"]], None, False),
            ("c_chloe_4", "Create a bar chart comparing quarterly revenue: Q1=$120k, Q2=$145k, Q3=$162k, Q4=$198k.", [["q1", "q2", "q3", "q4", "198"]], "chart", False),
            ("c_chloe_5", "Write a Python function `moving_average(values, window)` that returns a list of rolling averages rounded to 2 decimals.", [["def moving_average", "window"]], None, False),
        ],
    },
    {
        "persona": "Diane",
        "title": "[Connect E2E · Diane] Live Weather, News & Personal Assistant",
        "enable_connectors": ["weather_openmeteo", "news_reuters", "news_npr"],
        "turns": [
            ("c_diane_1", "What is the current weather and forecast for Seattle, WA?", [["seattle", "°", "temp", "weather", "forecast"]], None, True),
            ("c_diane_2", "Based on that Seattle weather, give me a concise 4-item packing list for a 2-day trip.", [["1.", "2.", "3.", "4."]], None, False),
            ("c_diane_3", "Draft a polite 3-sentence email rescheduling a dentist appointment from Tuesday 2pm to Thursday morning.", [["subject", "thursday", "tuesday", "reschedul"]], None, False),
            ("c_diane_4", "Compare two grocery budgets: Plan A is $145/week and Plan B is $118/week. How much does Plan B save over 52 weeks?", [["1,404", "1404"]], None, False),
            ("c_diane_5", "Create a quick 3-day weeknight dinner plan (30 minutes or less each) with a combined 6-item shopping list.", [["day 1", "day 2", "day 3", "shopping"]], None, False),
        ],
    },
    {
        "persona": "Evan",
        "title": "[Connect E2E · Evan] Wikipedia/arXiv Feeds, Connect Hub & Architecture",
        "enable_connectors": ["data_wikipedia_wikidata", "arxiv_pubmed", "data_usgs_hazards"],
        "turns": [
            ("c_evan_1", "Explain in 4 concise bullet points how a GitHub-hosted `registry.json` with SHA-256 verification lets jelSI Connect add new integrations safely without rebuilding the desktop app.", [["registry", "sha-256", "github", "offline"]], None, False),
            ("c_evan_2", "Write a short Python function `verify_sha256(data_bytes, expected_hex)` using `hashlib` and `hmac.compare_digest`.", [["def verify_sha256", "hashlib", "compare_digest"]], None, False),
            ("c_evan_3", "Calculate total pooled RAM for a 4-node jelMesh hive where each node has 16 GB RAM and reserves 4 GB for the OS.", [["48"]], None, False),
            ("c_evan_4", "Create a workflow diagram showing jelSI's daily GitHub update flow: Daily Timer -> Query GitHub Releases -> Compare SemVer -> Prompt User (Update Now / Remind Later / Close) -> Download & Run Setup.", [["github", "semver", "remind", "update"]], "diagram", False),
            ("c_evan_5", "Return ONLY raw valid JSON with keys `edition`, `version`, and `connectors_enabled` (an array of 3 strings).", [["edition", "version", "connectors_enabled"]], None, False),
        ],
    },
]


def main() -> int:
    print(f"[connect_e2e_25] Launching {EXE} --headless --port {PORT}...")
    proc = subprocess.Popen([EXE, "--headless", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(90):
            try:
                st, _ = _api("GET", "/api/health", timeout=3)
                if st == 200:
                    break
            except Exception:
                pass
            time.sleep(1)

        # Ensure Online mode is enabled so live Connect feeds work
        _api("POST", "/api/config", {"internet": {"enabled": True, "auto_search": True}})
        try:
            _api("POST", "/api/engine/start", {}, timeout=60)
        except Exception:
            pass
        for _ in range(60):
            try:
                _, st = _api("GET", "/api/status", timeout=3)
                if st.get("engine_running"):
                    print(f"[connect_e2e_25] Engine ready: {st.get('active_model')}")
                    break
            except Exception:
                pass
            time.sleep(1)

        # Verify Connect API & Updates API are live on the deployed exe
        st_c, c_data = _api("GET", "/api/connectors")
        st_u, u_data = _api("GET", "/api/updates/status")
        print(f"[connect_e2e_25] /api/connectors={st_c} ({c_data.get('total_count')} total, {c_data.get('connected_count')} active) | /api/updates/status={st_u} (v{u_data.get('current_version')})")

        all_res = []
        total_pass = 0
        total_turns = 0

        for suite in SUITES:
            # Enable persona's Connect feeds via live /api/connectors/{id}/toggle
            for cid in suite["enable_connectors"]:
                try:
                    _api("POST", f"/api/connectors/{cid}/toggle", {"enabled": True})
                except Exception as exc:
                    print(f"  [WARN] Could not toggle connector {cid}: {exc}")

            _, conv = _api("POST", "/api/conversations", {"title": suite["title"]})
            conv_id = conv["id"]
            print(f"\n=== {suite['title']} (conv_id={conv_id}) ===")
            rec = {"persona": suite["persona"], "title": suite["title"], "conv_id": conv_id, "connectors": suite["enable_connectors"], "turns": []}
            for tid, prompt, groups, exp_deliv, exp_web in suite["turns"]:
                total_turns += 1
                t0 = time.time()
                res = nr._chat_turn(conv_id, prompt)
                el = round(time.time() - t0, 1)
                vis = res.get("visible", "")
                low = vis.lower()
                ok = not res.get("error") and len(vis.strip()) > 10
                reason = res.get("error") or "OK"
                if ok:
                    for g in groups:
                        if not any(tok.lower() in low for tok in g):
                            ok = False
                            reason = f"Missing expected group {g}"
                            break
                gd = res.get("generated_deliverable") or {}
                deliv = gd.get("doc_type") or gd.get("format")
                if ok and exp_deliv and deliv != exp_deliv:
                    ok = False
                    reason = f"Expected deliverable {exp_deliv}, got {deliv}"
                web_n = len(res.get("web_sources") or [])
                if ok and exp_web and web_n == 0:
                    ok = False
                    reason = "Expected web sources, got 0"
                if ok:
                    total_pass += 1
                tag = "PASS" if ok else "FAIL"
                print(f"  [{tag}] {tid:10s} | {el:5.1f}s | web={web_n} | deliv={deliv or '-':7s} | len={len(vis):4d} | {reason}")
                rec["turns"].append({
                    "turn_id": tid,
                    "pass": ok,
                    "reason": reason,
                    "elapsed_s": el,
                    "web_sources": web_n,
                    "deliv": deliv,
                    "prompt": prompt,
                    "visible": vis,
                })
            all_res.append(rec)

        OUT.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(f"\n=== CONNECT E2E 25 COMPLETE: {total_pass}/{total_turns} PASSED -> {OUT} ===")
        return 0 if total_pass == total_turns else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
