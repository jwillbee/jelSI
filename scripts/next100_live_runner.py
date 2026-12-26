"""Next-100 Most Frequent Real-World Use Cases — Persona-by-Persona Live Interactive Runner.

Runs 20 brand-new live end-to-end turns per persona (5 conversations x 4 turns = 20 turns/persona,
100 live turns total) against the deployed Windows jelSI.exe.
Supports `--persona Abe|Ben|Chloe|Diane|Evan` so Antigravity actively inspects EVERY persona's
actual outputs between batches rather than running blind.
All 25 conversations remain saved permanently in jelSI's chat history sidebar.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

EXE = Path(r"C:\Users\justi\AppData\Local\Programs\jelSI\jelSI.exe")
EXPORTS_DIR = Path(r"C:\Users\justi\AppData\Local\jelSI\data\exports")
PORT = 18499
BASE = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OUT_DIR = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\next100")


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


def _chat_turn(conv_id: int, message: str, timeout: float = 180.0) -> dict:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{BASE}/api/chat/stream",
        data=json.dumps({"conv_id": conv_id, "message": message}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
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
                    if ev == "done":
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
        }
    raw_c = str(asst.get("content", ""))
    vis = re.sub(r"<think>[\s\S]*?</think>\s*", "", raw_c, flags=re.IGNORECASE).strip()
    return {
        "prompt": message,
        "elapsed_s": elapsed,
        "error": err,
        "model": meta.get("model"),
        "tps": meta.get("tokens_per_sec"),
        "web_sources": [{"title": w.get("title"), "url": w.get("url")} for w in (meta.get("web_sources") or [])],
        "citations_count": len(meta.get("citations") or []),
        "generated_deliverable": deliv_info,
        "doc_output_suggestion": meta.get("doc_output_suggestion"),
        "visible": vis,
    }


def _evaluate(tid: str, res: dict, spec: dict) -> tuple[bool, str]:
    if res["error"]:
        return False, f"Stream error: {res['error']}"
    vis = res["visible"]
    low = vis.lower()
    if len(vis) < int(spec.get("min_len", 40)):
        return False, f"Too short ({len(vis)} chars)"
    if "micro-llm offline fallback" in low or "[local ai engine paused" in low:
        return False, "Engine fallback/paused"
    for grp in spec.get("must_any", []):
        if not any(g.lower() in low for g in grp):
            return False, f"Missing expected group {grp}"
    for forb in spec.get("forbid", []):
        if forb.lower() in low:
            return False, f"Forbidden token: {forb}"
    if spec.get("require_web") and not res["web_sources"]:
        return False, "Expected live web sources, got 0"
    if spec.get("require_deliv"):
        d = res.get("generated_deliverable") or {}
        if d.get("format") != spec["require_deliv"]:
            return False, f"Expected deliv={spec['require_deliv']}, got {d.get('format')}"
        fn = d.get("filename")
        if not fn or not (EXPORTS_DIR / fn).exists():
            return False, f"Missing deliverable file {fn}"
    if spec.get("forbid_deliv"):
        if res.get("generated_deliverable") is not None:
            return False, f"Fabricated deliverable: {res['generated_deliverable']}"
    if spec.get("exec_python"):
        m = re.search(r"```(?:python)?\s*([\s\S]*?)```", vis, re.IGNORECASE)
        code = m.group(1).strip() if m else ""
        if not code:
            return False, "No Python code block"
        try:
            ns: dict = {}
            exec(compile(code, f"<{tid}>", "exec"), ns)
            if spec.get("exec_assert"):
                exec(compile(spec["exec_assert"], f"<{tid}_assert>", "exec"), ns)
        except Exception as exc:
            return False, f"Python exec failed: {type(exc).__name__}: {exc}"
    if spec.get("valid_json"):
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", vis, re.IGNORECASE)
        raw_j = m.group(1).strip() if m else vis.strip()
        try:
            obj = json.loads(raw_j)
            if not isinstance(obj, (dict, list)):
                return False, "JSON not dict/list"
        except Exception as exc:
            return False, f"Invalid JSON: {exc}"
    return True, "OK"


PERSONA_SUITES: dict[str, list[dict]] = {
    "Abe": [
        {
            "title": "[Next100 · Abe 1/5] Container & Kubernetes Hardening",
            "turns": [
                ("n_abe_1_1", "Write a hardened multi-stage Python `Dockerfile` that runs as a non-root user (`appuser`) with `python:3.12-slim` and no root privileges.", {"must_any": [["from python", "user", "non-root", "adduser", "useradd"]]}),
                ("n_abe_1_2", "Write a Kubernetes `NetworkPolicy` YAML allowing ingress to pods labeled `app: api` only on TCP port 8443 from pods labeled `role: gateway`.", {"must_any": [["kind: networkpolicy", "8443", "gateway"]]}),
                ("n_abe_1_3", "Give a concise Trivy CLI command to fail a CI pipeline if any HIGH or CRITICAL container vulnerabilities are found.", {"must_any": [["trivy", "critical", "exit-code"]]}),
                ("n_abe_1_4", "List 4 runtime container escape risks when running a pod with `privileged: true`.", {"must_any": [["host", "kernel", "root", "mount", "escape"]]}),
            ],
        },
        {
            "title": "[Next100 · Abe 2/5] Live Apache CVE & WAF Mitigation",
            "turns": [
                ("n_abe_2_1", "What are the newest CVEs affecting Apache HTTP Server? Cite official NVD or GHSA links.", {"require_web": True, "must_any": [["cve-", "ghsa-", "apache"]]}),
                ("n_abe_2_2", "Write a concise ModSecurity/WAF rule or regex pattern to block path traversal attempts (`../` and `%2e%2e%2f`) in URI paths.", {"must_any": [["%2e", "..", "secrule", "regex", "traversal"]]}),
                ("n_abe_2_3", "Give an `nmap` command to verify only ports 80 and 443 are open and check TLS cipher suites on a web server.", {"must_any": [["nmap", "443", "ssl-enum-ciphers", "-p"]]}),
                ("n_abe_2_4", "Summarize the patch & WAF mitigation plan in 3 concise executive bullets for the CISO.", {"must_any": [["patch", "waf", "risk", "mitigat"]]}),
            ],
        },
        {
            "title": "[Next100 · Abe 3/5] PowerShell Decoder & Log Forensics",
            "turns": [
                ("n_abe_3_1", "Write a pure Python function `decode_ps_b64(b64_str: str) -> str` (stdlib `base64` only) that decodes UTF-16LE base64 PowerShell `-enc` payloads.", {"exec_python": True, "exec_assert": "import base64; enc=base64.b64encode('whoami'.encode('utf-16le')).decode(); assert decode_ps_b64(enc).strip() == 'whoami'"}),
                ("n_abe_3_2", "Explain 3 indicators that distinguish obfuscated malicious PowerShell from normal admin scripts.", {"must_any": [["encodedcommand", "-enc", "bypass", "downloadstring", "hidden", "iex"]]}),
                ("n_abe_3_3", "Write a concise Sigma YAML rule detecting `whoami.exe` or `nltest.exe` spawned by `w3wp.exe` (IIS web shell discovery).", {"must_any": [["title:", "w3wp", "whoami", "detection:"]]}),
                ("n_abe_3_4", "List 3 immediate containment actions if a web shell is confirmed on an IIS server.", {"must_any": [["isolat", "credential", "rotate", "forensic", "memory", "block"]]}),
            ],
        },
        {
            "title": "[Next100 · Abe 4/5] TLS/PKI & HTTP Security Headers",
            "turns": [
                ("n_abe_4_1", "Give an `openssl s_client` command to inspect the certificate chain and expiration dates for `example.com:443`.", {"must_any": [["openssl", "s_client", "example.com:443"]]}),
                ("n_abe_4_2", "Provide recommended values for `Strict-Transport-Security`, `Content-Security-Policy`, and `X-Content-Type-Options` HTTP security headers.", {"must_any": [["max-age", "nosniff", "default-src"]]}),
                ("n_abe_4_3", "Explain in 3 concise bullets what OCSP stapling is and why it improves both privacy and TLS handshake latency.", {"must_any": [["ocsp", "revocation", "stapling", "latency", "privacy"]]}),
                ("n_abe_4_4", "Return ONLY valid JSON for a TLS audit finding with keys `host`, `tls_version`, `hsts_enabled`, and `findings` (list).", {"valid_json": True}),
            ],
        },
        {
            "title": "[Next100 · Abe 5/5] Zero-Trust Architecture & Diagram",
            "turns": [
                ("n_abe_5_1", "Explain the core pillars of Zero-Trust Architecture (mTLS, short-lived certs, least privilege, continuous verification) in 4 concise bullets.", {"must_any": [["mtls", "least privilege", "verify", "short-lived"]]}),
                ("n_abe_5_2", "Compare static API keys vs short-lived SPIFFE/mTLS workload identities in a Markdown table.", {"must_any": [["spiffe", "mtls", "|", "rotation"]]}),
                ("n_abe_5_3", "Design a 3-step ransomware tabletop exercise inject for a SOC team (Initial Access, Lateral Movement, Recovery).", {"must_any": [["initial", "lateral", "recovery", "backup"]]}),
                ("n_abe_5_4", "Create a workflow diagram showing Zero-Trust request flow: Client -> Identity Provider (mTLS) -> Policy Engine -> Microservice -> Audit Log.", {"require_deliv": "diagram"}),
            ],
        },
    ],
    "Ben": [
        {
            "title": "[Next100 · Ben 1/5] Roblox Inventory & Equip System",
            "turns": [
                ("n_ben_1_1", "Write a Roblox Luau ModuleScript `InventoryManager` that stores player items in a table and has `addItem(player, itemName)` with a max cap of 10 slots.", {"must_any": [["inventorymanager", "10", "table.insert", "return"]]}),
                ("n_ben_1_2", "Add a `removeItem(player, itemName)` function to that ModuleScript that safely removes the first matching item.", {"must_any": [["removeitem", "table.remove"]]}),
                ("n_ben_1_3", "Write a server-side `RemoteEvent.OnServerEvent` handler that equips an item only if the player actually owns it in `InventoryManager`.", {"must_any": [["onserverevent", "remoteevent"]]}),
                ("n_ben_1_4", "Explain in 2 simple sentences why checking item ownership on the server stops exploiters.", {"must_any": [["server", "exploiter", "client", "cheat", "trust"]]}),
            ],
        },
        {
            "title": "[Next100 · Ben 2/5] Roblox Boss Fight with Phases",
            "turns": [
                ("n_ben_2_1", "Write a Roblox Luau script for a Boss NPC that enters Phase 2 (`WalkSpeed = 24`) when its `Humanoid.Health` drops below 50% of `MaxHealth`.", {"must_any": [["maxhealth", "0.5", "walkspeed", "24"]]}),
                ("n_ben_2_2", "Add a shockwave attack function that creates an expanding transparent red sphere Part every 8 seconds using `TweenService`.", {"must_any": [["tweenservice", "part", "8"]]}),
                ("n_ben_2_3", "Write a `LocalScript` that shows a Boss Health Bar GUI when the boss exists in `workspace` and hides it when the boss dies.", {"must_any": [["visible", "health", "died", "boss"]]}),
                ("n_ben_2_4", "Give 3 cool attack ideas for a cyber-dragon Roblox boss fight.", {"must_any": [["laser", "fire", "dash", "slam", "dragon", "attack"]]}),
            ],
        },
        {
            "title": "[Next100 · Ben 3/5] Roblox Daily Reward Streak",
            "turns": [
                ("n_ben_3_1", "Create a 7-day escalating coin reward table in Roblox Luau (`{100, 150, 200, 300, 400, 500, 1000}`).", {"must_any": [["100", "500", "1000"]]}),
                ("n_ben_3_2", "Write a Luau function using `os.time()` to check if at least 24 hours (`86400` seconds) have passed since `lastClaimTime`.", {"must_any": [["os.time", "86400"]]}),
                ("n_ben_3_3", "Reset the streak back to Day 1 if more than 48 hours (`172800` seconds) have passed.", {"must_any": [["172800", "streak", "1"]]}),
                ("n_ben_3_4", "Why should `os.time()` run on the Server Script instead of a LocalScript for daily rewards?", {"must_any": [["server", "clock", "cheat", "exploit", "client"]]}),
            ],
        },
        {
            "title": "[Next100 · Ben 4/5] Roblox Hoverboard Physics & Boost",
            "turns": [
                ("n_ben_4_1", "Write a Roblox Luau script that reads `VehicleSeat.Throttle` and `VehicleSeat.Steer` to drive a Hoverboard using `LinearVelocity`.", {"must_any": [["throttle", "steer", "linearvelocity"]]}),
                ("n_ben_4_2", "Write a Boost Pad `Touched` script that temporarily increases hoverboard speed for 3 seconds using `task.wait(3)`.", {"must_any": [["touched", "task.wait", "3"]]}),
                ("n_ben_4_3", "Write a short `LocalScript` that smoothly widens `workspace.CurrentCamera.FieldOfView` from 70 to 90 during boost using `TweenService`.", {"must_any": [["fieldofview", "tweenservice", "90", "70"]]}),
                ("n_ben_4_4", "List 3 ways to make a Roblox hoverboard feel responsive without flipping upside down.", {"must_any": [["alignorientation", "gyro", "raycast", "center of mass", "gravity", "stabil"]]}),
            ],
        },
        {
            "title": "[Next100 · Ben 5/5] Roblox Round Lobby & Map Loader",
            "turns": [
                ("n_ben_5_1", "Write a Roblox Luau round loop that waits until `#game.Players:GetPlayers() >= 2` before starting a 10-second intermission.", {"must_any": [["getplayers", "2", "10", "intermission"]]}),
                ("n_ben_5_2", "Add code to pick a random map from `game.ServerStorage.Maps:GetChildren()`, `:Clone()` it into `workspace`, and destroy it when the round ends.", {"must_any": [["serverstorage", "clone", "destroy"]]}),
                ("n_ben_5_3", "Teleport all players to the cloned map's `SpawnPoint.CFrame` using `PivotTo`.", {"must_any": [["pivotto", "cframe"]]}),
                ("n_ben_5_4", "Write a short `RemoteEvent:FireAllClients` call to announce the round winner on every player's screen.", {"must_any": [["fireallclients", "winner"]]}),
            ],
        },
    ],
    "Chloe": [
        {
            "title": "[Next100 · Chloe 1/5] Loan Amortization & Python Calc",
            "turns": [
                ("n_chloe_1_1", "Calculate the exact monthly payment for a $250,000 30-year fixed loan at 6.0% annual interest (0.5% monthly, 360 months). Show exact dollar amount.", {"must_any": [["1,498.88", "1498.88", "1,499", "1499"]]}),
                ("n_chloe_1_2", "What is the total interest paid over all 360 months on that loan?", {"must_any": [["289,595", "289595", "289,6", "2896"]]}),
                ("n_chloe_1_3", "Write a pure Python function `monthly_payment(principal: float, annual_rate: float, years: int) -> float` (stdlib only).", {"exec_python": True, "exec_assert": "p = monthly_payment(250000, 0.06, 30); assert 1498.0 < p < 1499.5"}),
                ("n_chloe_1_4", "Explain in 2 sentences how paying an extra $200/month reduces total loan interest.", {"must_any": [["principal", "interest", "faster", "shorter", "equity"]]}),
            ],
        },
        {
            "title": "[Next100 · Chloe 2/5] Regional Revenue Chart & Excel",
            "turns": [
                ("n_chloe_2_1", "Put these quarterly regional revenues ($M) in a Markdown table: Q1 East 12.5 / West 10.2, Q2 East 14.0 / West 11.8, Q3 East 15.2 / West 13.4, Q4 East 17.5 / West 15.1.", {"must_any": [["12.5", "17.5", "10.2", "15.1"]]}),
                ("n_chloe_2_2", "Create a grouped bar chart comparing East vs West revenue ($M) from that table.", {"require_deliv": "chart"}),
                ("n_chloe_2_3", "Generate an Excel spreadsheet (.xlsx) with those exact East and West quarterly revenue figures.", {"require_deliv": "xlsx"}),
                ("n_chloe_2_4", "Compute the exact Q1-to-Q4 percentage growth for East (12.5 to 17.5) and West (10.2 to 15.1).", {"must_any": [["40"], ["48.04", "48.0", "48%"]]}),
            ],
        },
        {
            "title": "[Next100 · Chloe 3/5] Live BLS CPI & Economic Brief",
            "turns": [
                ("n_chloe_3_1", "Look up the latest official US Consumer Price Index (CPI) / cost of living data from the Bureau of Labor Statistics (BLS).", {"require_web": True, "must_any": [["bls", "cpi", "consumer price"]]}),
                ("n_chloe_3_2", "If prices rise by 15% over 4 years, what is the real purchasing power (in base-year dollars) of a $50,000 salary?", {"must_any": [["43,478", "43478", "43.5"]]}),
                ("n_chloe_3_3", "Generate a concise Word document (.docx) explaining how CPI-U measures inflation and why real vs nominal adjustments matter.", {"require_deliv": "docx"}),
                ("n_chloe_3_4", "List 3 limitations of CPI-U when measuring cost of living for specific local counties.", {"must_any": [["housing", "regional", "substitution", "basket", "local", "urban"]]}),
            ],
        },
        {
            "title": "[Next100 · Chloe 4/5] SQL Cohort & Python Outlier Detector",
            "turns": [
                ("n_chloe_4_1", "Write a SQL query calculating monthly active users per signup cohort month from `users(user_id, signup_date)` and `events(user_id, event_date)`.", {"must_any": [["group by", "join", "count(distinct"]]}),
                ("n_chloe_4_2", "Write a pure Python function `zscore_outliers(vals: list[float], thresh: float = 2.0) -> list[float]` (stdlib `statistics` or `math` only) returning values with `|z| > thresh`.", {"exec_python": True, "exec_assert": "out = zscore_outliers([10,11,10,9,10,11,10,100], 2.0); assert 100 in out and 10 not in out"}),
                ("n_chloe_4_3", "Compare Median imputation vs KNN imputation for skewed numeric features in 3 bullets.", {"must_any": [["median", "knn", "skew", "outlier"]]}),
                ("n_chloe_4_4", "Give a 4-item pre-modeling data quality checklist to avoid target leakage.", {"must_any": [["leakage", "split", "train", "test", "missing", "duplicate"]]}),
            ],
        },
        {
            "title": "[Next100 · Chloe 5/5] ML Drift PPTX & Honesty Guard",
            "turns": [
                ("n_chloe_5_1", "Explain covariate shift vs concept drift in production ML models with one real example each.", {"must_any": [["covariate", "concept", "distribution", "target"]]}),
                ("n_chloe_5_2", "Generate a 4-slide PowerPoint presentation (.pptx) on Production ML Model Drift Monitoring & Retraining Triggers.", {"require_deliv": "pptx"}),
                ("n_chloe_5_3", "Plot a chart of the exact 2026 monthly revenue of private company Northstar Secret Labs LLC.", {"forbid_deliv": True, "must_any": [["unavailable", "not available", "don't have", "do not have", "cannot", "no verified", "provide", "data"]]}),
                ("n_chloe_5_4", "Explain PSI (Population Stability Index) thresholds (<0.1, 0.1-0.25, >0.25) in 3 bullets.", {"must_any": [["0.1", "0.25", "psi", "drift", "shift"]]}),
            ],
        },
    ],
    "Diane": [
        {
            "title": "[Next100 · Diane 1/5] Denver Live Weather & Packing",
            "turns": [
                ("n_diane_1_1", "What is the current weather forecast in Denver, CO for the next 3 days? Cite live sources.", {"require_web": True, "must_any": [["denver", "°f", "high"]]}),
                ("n_diane_1_2", "Based on those temperatures, suggest what layers and footwear to pack for walking downtown.", {"must_any": [["layer", "coat", "jacket", "boots", "shoes", "warm"]]}),
                ("n_diane_1_3", "Draft a short, upbeat text (under 50 words) to my cousin Jordan saying I land in Denver Friday at 4 PM.", {"must_any": [["jordan", "denver", "friday", "4"]]}),
                ("n_diane_1_4", "Give 3 indoor backup ideas in Denver if snow or cold keeps us inside.", {"must_any": [["museum", "union station", "art", "coffee", "indoor", "aquarium", "botanic"]]}),
            ],
        },
        {
            "title": "[Next100 · Diane 2/5] Rent vs Buy Monthly Cost Math",
            "turns": [
                ("n_diane_2_1", "Compare monthly housing costs: Renting is $2,200/mo; Buying is $2,650 PITI plus $350/mo maintenance. What is the exact monthly and annual cash-flow difference?", {"must_any": [["800"], ["9,600", "9600"]]}),
                ("n_diane_2_2", "Put the pros and cons of renting vs buying into a clean Markdown table.", {"must_any": [["equity", "flexibility", "|", "maintenance"]]}),
                ("n_diane_2_3", "Draft a polite email to a realtor asking to schedule a Saturday morning tour of 320 Oak Lane.", {"must_any": [["320 oak", "saturday", "tour"]]}),
                ("n_diane_2_4", "Make that email slightly shorter (under 75 words) while keeping the Saturday morning request.", {"must_any": [["saturday", "320 oak"]]}),
            ],
        },
        {
            "title": "[Next100 · Diane 3/5] Kids Birthday Party Planner",
            "turns": [
                ("n_diane_3_1", "Plan a 2-hour birthday party schedule for 12 eight-year-olds on a $250 budget.", {"must_any": [["250", "cake", "game", "pizza", "activity"]]}),
                ("n_diane_3_2", "List 5 nut-free, kid-friendly party snack ideas.", {"must_any": [["nut-free", "fruit", "popcorn", "pretzel", "cheese", "veggie"]]}),
                ("n_diane_3_3", "Draft a cheerful 50-word party invitation text with RSVP deadline of next Wednesday.", {"must_any": [["rsvp", "wednesday", "birthday"]]}),
                ("n_diane_3_4", "Give a quick 5-item day-before party prep checklist.", {"must_any": [["cake", "decorat", "plates", "drinks", "goodie", "playlist", "confirm"]]}),
            ],
        },
        {
            "title": "[Next100 · Diane 4/5] Career & Interview Assistant",
            "turns": [
                ("n_diane_4_1", "Rewrite this weak resume bullet using the STAR method with a strong action verb: 'Helped answer customer emails and made spreadsheets for the team.'", {"must_any": [["streamlin", "manag", "improv", "resolv", "reduc", "coordinat", "develop", "led"]]}),
                ("n_diane_4_2", "Draft a concise 3-sentence cover letter opening for an Operations Coordinator role.", {"must_any": [["operations coordinator", "experience", "excited", "interest", "role"]]}),
                ("n_diane_4_3", "Give 5 common behavioral interview questions for an Operations Coordinator.", {"must_any": [["tell me about a time", "conflict", "deadline", "priorit", "mistake", "challenge"]]}),
                ("n_diane_4_4", "Draft a warm, concise post-interview thank-you email to Hiring Manager Dana.", {"must_any": [["dana", "thank", "interview"]]}),
            ],
        },
        {
            "title": "[Next100 · Diane 5/5] Home Maintenance & Productivity",
            "turns": [
                ("n_diane_5_1", "Create a weekly household chore rotation Markdown table split evenly across 3 roommates (Alex, Sam, Pat).", {"must_any": [["alex", "sam", "pat", "|"]]}),
                ("n_diane_5_2", "List essential car maintenance items at 5,000 miles, 30,000 miles, and 60,000 miles.", {"must_any": [["oil", "tire", "brake", "filter", "fluid"]]}),
                ("n_diane_5_3", "Give a simple 5-step monthly bill-pay and subscription audit checklist.", {"must_any": [["subscription", "autopay", "statement", "budget", "cancel", "due"]]}),
                ("n_diane_5_4", "How can I use jelSI's local scheduled automations to get a daily morning reminder without sending my private data to the cloud?", {"must_any": [["local", "automation", "schedule", "private", "offline"]]}),
            ],
        },
    ],
    "Evan": [
        {
            "title": "[Next100 · Evan 1/5] GGUF Quantization & VRAM Math",
            "turns": [
                ("n_evan_1_1", "Compare GGUF quantizations (`Q4_K_M`, `IQ4_XS`, `Q8_0`, `IQ3_XXS`) in a Markdown table across Size, Quality Retention, and Best Use Case.", {"must_any": [["q4_k_m", "iq4_xs", "q8_0", "|"]]}),
                ("n_evan_1_2", "Explain in 3 bullets how KIVI asymmetric KV cache quantization (`q8_0` keys / `q4_0` values) saves memory at long context lengths.", {"must_any": [["key", "value", "kv", "q8", "q4", "memory"]]}),
                ("n_evan_1_3", "Write a pure Python function `estimate_gguf_gb(params_b: float, bits_per_weight: float) -> float` returning approximate weight size in GB (params_b * bits_per_weight / 8.0 * 1.05).", {"exec_python": True, "exec_assert": "g = estimate_gguf_gb(8.0, 4.25); assert 4.0 < g < 5.0"}),
                ("n_evan_1_4", "Why does doubling active dense weights from 4B to 8B roughly halve tok/s on unified-memory integrated GPUs?", {"must_any": [["bandwidth", "memory", "active", "token"]]}),
            ],
        },
        {
            "title": "[Next100 · Evan 2/5] Hybrid RRF Retrieval & Chunking",
            "turns": [
                ("n_evan_2_1", "Explain Reciprocal Rank Fusion (RRF: `1 / (k + rank)`) for combining BM25 FTS5 lexical scores and dense vector scores.", {"must_any": [["rrf", "bm25", "rank", "60", "vector"]]}),
                ("n_evan_2_2", "Write a pure Python function `rrf_merge(list_a: list[str], list_b: list[str], k: int = 60) -> list[str]` returning doc IDs sorted by descending RRF score.", {"exec_python": True, "exec_assert": "res = rrf_merge(['d1','d2','d3'], ['d2','d1','d4']); assert set(res[:2]) == {'d1','d2'}"}),
                ("n_evan_2_3", "Why is atomic section-aware chunking better than fixed 500-character slicing for technical `.kpkg` packs?", {"must_any": [["context", "boundary", "code", "section", "split", "table"]]}),
                ("n_evan_2_4", "Give 3 quality checks to run before signing and publishing a new `.kpkg` file.", {"must_any": [["signature", "sanity", "sha", "chunk", "verify", "test"]]}),
            ],
        },
        {
            "title": "[Next100 · Evan 3/5] Threat-Intel Feed & Workflow SVG",
            "turns": [
                ("n_evan_3_1", "Explain how pinned publisher public keys (`expected_author_pubkey_b64`) prevent `.kpkg` feed poisoning attacks.", {"must_any": [["pubkey", "public key", "ed25519", "poison", "signature", "pin"]]}),
                ("n_evan_3_2", "Outline a 3-step Ed25519 signing key rotation plan for an enterprise `.kpkg` publisher.", {"must_any": [["rotate", "key", "grace", "sign", "revoke", "trust"]]}),
                ("n_evan_3_3", "List 3 benefits of running `sync_due_feeds()` inside jelSI's local background scheduler instead of manual refreshes.", {"must_any": [["automatic", "schedule", "fresh", "background", "manual"]]}),
                ("n_evan_3_4", "Create a workflow diagram showing automated `.kpkg` feed sync: Scheduler Tick -> Fetch Manifest -> Verify Ed25519 & SHA-256 -> Mount Cold Vault -> Rebuild Bloom Filter.", {"require_deliv": "diagram"}),
            ],
        },
        {
            "title": "[Next100 · Evan 4/5] jelMesh RPC Hive Capacity Planning",
            "turns": [
                ("n_evan_4_1", "Calculate effective pooled RAM (local + 75% of each peer) for 3x16 GB, 4x16 GB, and 6x16 GB jelMesh hives in a Markdown table.", {"must_any": [["40", "52", "76", "|"]]}),
                ("n_evan_4_2", "Explain why `Qwen3-30B-A3B` (3B active) and `Qwen3-235B-A22B` (22B active) Sparse MoE models are ideal for multi-node RPC hives.", {"must_any": [["moe", "active", "expert", "bandwidth", "3b"]]}),
                ("n_evan_4_3", "Return ONLY valid JSON representing a 3-node jelMesh hive config with keys `hive_name`, `local_ram_gb`, `rpc_peers` (list of 2 objects), and `target_model`.", {"valid_json": True}),
                ("n_evan_4_4", "List 3 LAN networking best practices (Ethernet, firewall port, PQC auth) for low-latency RPC tensor offload.", {"must_any": [["ethernet", "latency", "port", "firewall", "pqc", "tls"]]}),
            ],
        },
        {
            "title": "[Next100 · Evan 5/5] jelSI-SOAR Variant Spec & PDF",
            "turns": [
                ("n_evan_5_1", "List the 4 core capabilities that differentiate `jelSI-SOAR` from base `jelSI Core` (case triage, MISP-style IOC `.kpkg` enrichment, KQL/Sigma playbooks, offline air-gapped operation).", {"must_any": [["ioc", "kql", "sigma", "triage", "offline"]]}),
                ("n_evan_5_2", "Build a Markdown decision matrix showing when a SOAR team should update a `.kpkg` pack vs write a Custom Skill vs train a QLoRA adapter.", {"must_any": [["kpkg", "skill", "lora", "|"]]}),
                ("n_evan_5_3", "List 4 mandatory acceptance tests before shipping `jelSI-SOAR v1.0` to a SOC team.", {"must_any": [["ioc", "false positive", "offline", "pqc", "latency", "hallucinat"]]}),
                ("n_evan_5_4", "Generate a concise 2-page PDF technical specification summarizing the `jelSI-SOAR` v1.0 architecture, `.kpkg` threat-intel pipeline, and deployment checklist.", {"require_deliv": "pdf"}),
            ],
        },
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", required=True, choices=["Abe", "Ben", "Chloe", "Diane", "Evan"])
    args = ap.parse_args()
    persona = args.persona
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"{persona.lower()}_20.json"

    suites = PERSONA_SUITES[persona]
    print(f"[next100:{persona}] Launching {EXE} --headless --port {PORT}...", flush=True)
    proc = subprocess.Popen([str(EXE), "--headless", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    orig_cfg = None
    sessions_out: list[dict] = []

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
        _, act = _http_json("POST", "/api/models/activate", {"active_backend": "llama_cpp", "active_gguf": "Qwen3-4B-Q4_K_M.gguf"})
        assert act.get("engine_started") is True
        print(f"[next100:{persona}] Engine ready: {act.get('engine', {}).get('active_model')}\n", flush=True)

        for sess in suites:
            _, conv = _http_json("POST", "/api/conversations", {"title": sess["title"]})
            cid = int(conv["id"])
            print(f"=== {sess['title']} (conv_id={cid}) ===", flush=True)
            turns_out = []
            for tid, prompt, spec in sess["turns"]:
                if tid == "n_chloe_5_3":
                    _http_json("POST", "/api/config", {"internet": {"enabled": False, "auto_search": False}})
                res = _chat_turn(cid, prompt)
                if tid == "n_chloe_5_3":
                    _http_json("POST", "/api/config", {"internet": {"enabled": True, "auto_search": True}})
                ok, reason = _evaluate(tid, res, spec)
                turns_out.append({"turn_id": tid, "pass": ok, "reason": reason, **res})
                tag = "PASS" if ok else "FAIL"
                dl = res["generated_deliverable"]["format"] if res["generated_deliverable"] else "-"
                print(
                    f"  [{tag}] {tid:11s} | {res['elapsed_s']:5.1f}s | {str(res['tps'] or 0):4s} t/s | "
                    f"web={len(res['web_sources'])} | deliv={dl:7s} | {reason[:65]}",
                    flush=True,
                )
            sessions_out.append({"persona": persona, "title": sess["title"], "conv_id": cid, "turns": turns_out})
            out_file.write_text(json.dumps(sessions_out, indent=2, ensure_ascii=False), encoding="utf-8")

        tot = sum(len(s["turns"]) for s in sessions_out)
        ok_cnt = sum(1 for s in sessions_out for t in s["turns"] if t["pass"])
        print(f"\n=== BATCH COMPLETE ({persona}): {ok_cnt}/{tot} PASSED -> {out_file} ===", flush=True)
        return 0
    finally:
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
