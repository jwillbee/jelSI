"""100-Turn 5-Persona Live-Fire Operational Test Suite (20 turns per persona).

Runs 25 realistic 4-turn conversations (5 conversations x 4 turns = 20 turns per persona,
100 live end-to-end turns total) against the deployed Windows jelSI.exe.
ALL 25 conversations remain saved permanently in jelSI's chat history sidebar for user review.
Checkpoints after every turn to scratch/optest_100_results.json and supports safe resume.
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
EXPORTS_DIR = Path(r"C:\Users\justi\AppData\Local\jelSI\data\exports")
PORT = 18499
BASE = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OUT_PATH = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\optest_100_results.json")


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


def _check_turn(turn_id: str, res: dict, check_spec: dict) -> tuple[bool, str]:
    if res["error"]:
        return False, f"Stream error: {res['error']}"
    vis = res["visible"]
    low = vis.lower()
    if len(vis) < int(check_spec.get("min_len", 40)):
        return False, f"Too short ({len(vis)} chars)"
    if "micro-llm offline fallback" in low or "[local ai engine paused" in low:
        return False, "Engine fallback/paused"
    for must in check_spec.get("must_any", []):
        if not any(m.lower() in low for m in must):
            return False, f"Missing expected token group {must}"
    for forb in check_spec.get("forbid", []):
        if forb.lower() in low:
            return False, f"Forbidden token found: {forb}"
    if check_spec.get("require_web"):
        if not res["web_sources"]:
            return False, "Expected live web sources, got 0"
    if check_spec.get("require_deliv"):
        d = res.get("generated_deliverable") or {}
        if d.get("format") != check_spec["require_deliv"]:
            return False, f"Expected deliverable {check_spec['require_deliv']}, got {d.get('format')}"
        fn = d.get("filename")
        if not fn or not (EXPORTS_DIR / fn).exists():
            return False, f"Deliverable file missing: {fn}"
    if check_spec.get("forbid_deliv"):
        if res.get("generated_deliverable") is not None or res.get("doc_output_suggestion") is not None:
            return False, "Unexpected deliverable/suggestion on unavailable-data turn"
    if check_spec.get("exec_python"):
        m = re.search(r"```(?:python)?\s*([\s\S]*?)```", vis, re.IGNORECASE)
        code = m.group(1).strip() if m else ""
        if not code:
            return False, "No Python code block found"
        try:
            ns: dict = {}
            exec(compile(code, f"<{turn_id}>", "exec"), ns)
            if check_spec.get("exec_assert"):
                exec(compile(check_spec["exec_assert"], f"<{turn_id}_assert>", "exec"), ns)
        except Exception as exc:
            return False, f"Python exec failed: {type(exc).__name__}: {exc}"
    if check_spec.get("valid_json"):
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", vis, re.IGNORECASE)
        raw_j = m.group(1).strip() if m else vis.strip()
        try:
            obj = json.loads(raw_j)
            if not isinstance(obj, (dict, list)):
                return False, "JSON is not object/list"
        except Exception as exc:
            return False, f"Invalid JSON: {exc}"
    return True, "OK"


CONVERSATIONS = [
    # ==================== ABE (20 turns) ====================
    {
        "persona": "Abe",
        "title": "[OpTest · Abe 1/5] Cloud IAM & AWS Forensics",
        "turns": [
            ("abe_1_1", "List 4 high-risk AWS CloudTrail events that indicate IAM privilege escalation.", {"must_any": [["attachuserpolicy", "putuserpolicy", "createaccesskey", "assumerole"]]}),
            ("abe_1_2", "Write a concise Python function `find_admin_grants(events: list[dict]) -> list[dict]` (stdlib only) that returns events where `eventName == 'AttachUserPolicy'` and `policyArn` ends with `AdministratorAccess`.", {"exec_python": True, "exec_assert": "assert len(find_admin_grants([{'eventName':'AttachUserPolicy','policyArn':'arn:aws:iam::aws:policy/AdministratorAccess'},{'eventName':'GetObject','policyArn':''}])) == 1"}),
            ("abe_1_3", "Show a clean JSON Slack webhook payload template alerting on those privilege escalation findings.", {"valid_json": True}),
            ("abe_1_4", "Summarize 3 preventive AWS SCP guardrails to block unauthorized IAM escalation in under 120 words.", {"must_any": [["scp", "service control", "deny", "iam"]]}),
        ],
    },
    {
        "persona": "Abe",
        "title": "[OpTest · Abe 2/5] Live CVE & Patch Triage",
        "turns": [
            ("abe_2_1", "What are the newest CVEs affecting nginx? Cite official NVD or GHSA links.", {"require_web": True, "must_any": [["cve-", "ghsa-", "nginx"]]}),
            ("abe_2_2", "How should a SOC prioritize patching those vulnerabilities on an internet-facing reverse proxy vs an internal staging server? Give 3 concise criteria.", {"must_any": [["internet", "exposure", "cvss", "exploit", "staging"]]}),
            ("abe_2_3", "Draft a concise 4-bullet change-control ticket for emergency nginx patching with rollback steps.", {"must_any": [["rollback", "nginx", "patch", "backup"]]}),
            ("abe_2_4", "Give a `curl` command to verify TLS 1.3 and inspect HTTP response headers on `https://example.com`.", {"must_any": [["curl", "tls", "-i", "--tlsv1.3"]]}),
        ],
    },
    {
        "persona": "Abe",
        "title": "[OpTest · Abe 3/5] Phishing Header & Sigma Detection",
        "turns": [
            ("abe_3_1", "Analyze this email header concisely: `From: ceo@company.com`, `Return-Path: bounce@evil-promo.xyz`, `Authentication-Results: spf=fail; dkim=none; dmarc=fail`. Is it spoofed and why?", {"must_any": [["spoof", "fail", "return-path", "dmarc"]]}),
            ("abe_3_2", "Give an exact DNS TXT record example enforcing DMARC `p=reject` with `rua=mailto:dmarc@company.com`.", {"must_any": [["v=dmarc1", "p=reject", "rua="]]}),
            ("abe_3_3", "Write a concise Sigma YAML rule detecting suspicious `.lnk` files launching `cmd.exe` or `powershell.exe`.", {"must_any": [["title:", "logsource:", "detection:", ".lnk"]]}),
            ("abe_3_4", "List 3 clear phishing red flags from that header for a quick employee security tip.", {"must_any": [["sender", "domain", "spf", "return-path", "spoof"]]}),
        ],
    },
    {
        "persona": "Abe",
        "title": "[OpTest · Abe 4/5] Linux Intrusion & Persistence Hunt",
        "turns": [
            ("abe_4_1", "List 5 common Linux persistence mechanisms attackers use after gaining root access.", {"must_any": [["cron", "systemd", "authorized_keys", "ssh", "bashrc", "ld_preload"]]}),
            ("abe_4_2", "Write a safe read-only Bash command snippet to inspect `/etc/crontab`, `/etc/cron.d/`, and active `systemctl list-timers`.", {"must_any": [["crontab", "systemctl", "list-timers"]]}),
            ("abe_4_3", "Write a native YARA rule named `Linux_ELF_Shadow_Dump` matching ELF files (`0x7f 0x45 0x4c 0x46`) referencing `/etc/shadow` and `ptrace`.", {"must_any": [["rule linux_elf_shadow_dump", "strings:", "condition:", "/etc/shadow"]], "forbid": ["<yara_rule"]}),
            ("abe_4_4", "Return ONLY valid JSON for an IOC triage record with keys `host`, `persistence_type`, `severity`, and `recommended_action`.", {"valid_json": True}),
        ],
    },
    {
        "persona": "Abe",
        "title": "[OpTest · Abe 5/5] Firewall & Network Segmentation",
        "turns": [
            ("abe_5_1", "Create a Markdown firewall policy table for a 3-zone architecture (DMZ, App, DB) allowing only HTTPS 443 to DMZ, 8080 DMZ->App, and 5432 App->DB.", {"must_any": [["443", "8080", "5432", "dmz"]]}),
            ("abe_5_2", "Write concise `iptables` rules enforcing default-drop on FORWARD and allowing TCP 5432 only from `10.0.2.0/24` to `10.0.3.10`.", {"must_any": [["iptables", "5432", "10.0.2.0/24", "10.0.3.10"]]}),
            ("abe_5_3", "Explain 3 lateral movement or exfiltration risks if the DB zone had unrestricted outbound internet access.", {"must_any": [["exfil", "c2", "reverse shell", "outbound", "lateral"]]}),
            ("abe_5_4", "Create a workflow diagram showing traffic flowing from Internet -> DMZ (443) -> App Tier (8080) -> Database Tier (5432).", {"require_deliv": "diagram"}),
        ],
    },

    # ==================== BEN (20 turns) ====================
    {
        "persona": "Ben",
        "title": "[OpTest · Ben 1/5] Pet Simulator Egg Hatching",
        "turns": [
            ("ben_1_1", "Put a Roblox Pet Simulator egg rarity table in Markdown: Common (60%), Rare (25%), Epic (12%), Legendary (3%).", {"must_any": [["60", "25", "12", "3", "legendary"]]}),
            ("ben_1_2", "Write a Roblox Luau function `hatchEgg()` using `math.random(1, 100)` that returns Common, Rare, Epic, or Legendary with those exact weights.", {"must_any": [["function", "hatchegg", "math.random", "legendary"]]}),
            ("ben_1_3", "Add a `pityCount` counter so the 50th hatch automatically guarantees a Legendary pet and resets `pityCount` to 0.", {"must_any": [["50", "pity", "legendary"]]}),
            ("ben_1_4", "Give 3 quick steps for testing that hatch function in Roblox Studio's Output window.", {"must_any": [["studio", "output", "print", "run", "play"]]}),
        ],
    },
    {
        "persona": "Ben",
        "title": "[OpTest · Ben 2/5] Tycoon Dropper & Conveyor",
        "turns": [
            ("ben_2_1", "Write a Roblox Luau Server Script for a Tycoon Dropper that spawns a `CashPart` every 2 seconds using `task.wait(2)`.", {"must_any": [["instance.new", "task.wait", "cashpart"]]}),
            ("ben_2_2", "Write a short Roblox Luau Conveyor script that sets `AssemblyLinearVelocity` along the conveyor's `CFrame.LookVector * 12`.", {"must_any": [["assemblylinearvelocity", "lookvector", "12"]]}),
            ("ben_2_3", "Write a Collector part `Touched` script that checks `hit.Name == 'CashPart'`, destroys `hit`, and adds 5 to `leaderstats.Cash`.", {"must_any": [["touched", "cashpart", "destroy", "5"]]}),
            ("ben_2_4", "How can I prevent dropped parts from lagging the server if they fall off the conveyor? Mention `Debris:AddItem`.", {"must_any": [["debris", "additem", "destroy", "lag"]]}),
        ],
    },
    {
        "persona": "Ben",
        "title": "[OpTest · Ben 3/5] Double Jump & Dash Movement",
        "turns": [
            ("ben_3_1", "Write a Roblox Luau `LocalScript` using `UserInputService.JumpRequest` to give players a Double Jump.", {"must_any": [["userinputservice", "jumprequest", "humanoid"]]}),
            ("ben_3_2", "Add a forward Dash triggered by pressing `Enum.KeyCode.Q` with a 3-second cooldown debounce.", {"must_any": [["keycode.q", "cooldown", "debounce", "task.wait"]]}),
            ("ben_3_3", "Show how to play a dash sound effect using a `Sound` instance when the player dashes.", {"must_any": [["sound", ":play()"]]}),
            ("ben_3_4", "Should that movement `LocalScript` go in `StarterCharacterScripts` or `StarterPlayerScripts`? Explain in 2 sentences.", {"must_any": [["startercharacterscripts", "starterplayerscripts", "respawn", "character"]]}),
        ],
    },
    {
        "persona": "Ben",
        "title": "[OpTest · Ben 4/5] Combat Sword & GUI Health Bar",
        "turns": [
            ("ben_4_1", "Write a Roblox Luau Sword `Tool` script that deals 20 damage (`TakeDamage(20)`) on touch with a 0.6 second cooldown.", {"must_any": [["takedamage", "20", "0.6"]]}),
            ("ben_4_2", "Update the damage check so the sword never damages the player holding it (`hit.Parent ~= tool.Parent`).", {"must_any": [["tool.parent", "hit.parent", "~="]]}),
            ("ben_4_3", "Write a short `LocalScript` that updates a health bar Frame's `Size` to `UDim2.new(humanoid.Health / humanoid.MaxHealth, 0, 1, 0)` on `HealthChanged`.", {"must_any": [["healthchanged", "udim2.new", "maxhealth"]]}),
            ("ben_4_4", "Suggest 3 cool sword upgrade ideas (name + special ability) for a Roblox boss arena.", {"must_any": [["sword", "ability", "damage", "boss", "upgrade"]]}),
        ],
    },
    {
        "persona": "Ben",
        "title": "[OpTest · Ben 5/5] VIP Game Pass & Top Leaderboard",
        "turns": [
            ("ben_5_1", "Write a safe Roblox Luau script using `MarketplaceService:UserOwnsGamePassAsync` inside `pcall` to check if a joining player owns pass ID `123456`.", {"must_any": [["marketplaceservice", "userownsgamepassasync", "pcall", "123456"]]}),
            ("ben_5_2", "Show how to apply a 2x Coins multiplier when awarding coins if `player:GetAttribute('IsVIP')` is true.", {"must_any": [["getattribute", "isvip", "2"]]}),
            ("ben_5_3", "Write a short Roblox `OrderedDataStore:GetSortedAsync` snippet to print the top 5 richest players.", {"must_any": [["ordereddatastore", "getsortedasync", "5"]]}),
            ("ben_5_4", "Write a hype 4-sentence Roblox game description for a Hoverboard Lava Survival game.", {"must_any": [["hoverboard", "lava", "survive", "coins", "race"]]}),
        ],
    },

    # ==================== CHLOE (20 turns) ====================
    {
        "persona": "Chloe",
        "title": "[OpTest · Chloe 1/5] SaaS Cohort Retention & LTV Math",
        "turns": [
            ("chloe_1_1", "A SaaS cohort starts with 1,200 users and retains 94% each month. Calculate the exact expected users remaining after 6 months (round to 1 decimal).", {"must_any": [["827.8", "828"]]}),
            ("chloe_1_2", "Calculate Customer Lifetime Value (LTV) if ARPU is $45/month, gross margin is 80%, and monthly churn is 6%. Show exact math.", {"must_any": [["600"]]}),
            ("chloe_1_3", "If Customer Acquisition Cost (CAC) is $180, what is the exact LTV:CAC ratio?", {"must_any": [["3.33", "10:3", "3.3"]]}),
            ("chloe_1_4", "Give 3 concise data-driven levers to reduce early-month SaaS churn.", {"must_any": [["onboarding", "churn", "retention", "activation", "cohort"]]}),
        ],
    },
    {
        "persona": "Chloe",
        "title": "[OpTest · Chloe 2/5] E-Commerce Chart & Excel Report",
        "turns": [
            ("chloe_2_1", "Put these quarterly e-commerce metrics into a clean Markdown table: Q1 Conversion 2.4% / AOV $68, Q2 Conversion 2.7% / AOV $72, Q3 Conversion 3.1% / AOV $75, Q4 Conversion 3.6% / AOV $84.", {"must_any": [["2.4", "3.6", "68", "84"]]}),
            ("chloe_2_2", "Create a line chart comparing Conversion (%) and AOV ($) from that table.", {"require_deliv": "chart"}),
            ("chloe_2_3", "Generate an Excel spreadsheet (.xlsx) containing those exact Q1-Q4 Conversion and AOV metrics.", {"require_deliv": "xlsx"}),
            ("chloe_2_4", "Calculate the exact percentage growth from Q1 to Q4 for both Conversion Rate (2.4% to 3.6%) and AOV ($68 to $84).", {"must_any": [["50"], ["23.53", "23.5"]]}),
        ],
    },
    {
        "persona": "Chloe",
        "title": "[OpTest · Chloe 3/5] Live BLS Labor Market & Python Moving Avg",
        "turns": [
            ("chloe_3_1", "Look up the latest official US unemployment rate from the Bureau of Labor Statistics (BLS) and cite the official source.", {"require_web": True, "must_any": [["4.0", "bls"]]}),
            ("chloe_3_2", "If a worker's nominal salary rises from $65,000 to $67,600 (+4.0%) during a year with 3.2% inflation, what is their approximate real wage growth percentage?", {"must_any": [["0.78", "0.8", "0.77"]]}),
            ("chloe_3_3", "Generate a concise Word document (.docx) explaining US labor-market data methodology and real vs nominal wage adjustments.", {"require_deliv": "docx"}),
            ("chloe_3_4", "Write a pure Python function `rolling_mean(vals: list[float], k: int) -> list[float]` (stdlib only) returning rolling averages of window size `k`.", {"exec_python": True, "exec_assert": "res = rolling_mean([2.0, 4.0, 6.0, 8.0], 2); assert len(res) == 3 and abs(res[0] - 3.0) < 1e-6 and abs(res[-1] - 7.0) < 1e-6"}),
        ],
    },
    {
        "persona": "Chloe",
        "title": "[OpTest · Chloe 4/5] Hypothesis Testing, SQL & Classification Metrics",
        "turns": [
            ("chloe_4_1", "Explain Type I vs Type II error and what `p = 0.03` at `alpha = 0.05` means in 4 concise bullets.", {"must_any": [["false positive", "false negative", "reject", "null"]]}),
            ("chloe_4_2", "Write a SQL query using a window frame (`ROWS BETWEEN 6 PRECEDING AND CURRENT ROW`) to compute a 7-day rolling revenue sum per region from `sales(sale_date, region, amount)`.", {"must_any": [["sum(", "over", "partition by", "6 preceding"]]}),
            ("chloe_4_3", "Compute exact Precision, Recall, and F1 score for a fraud classifier with TP=85, FP=15, FN=10.", {"must_any": [["0.85", "85"], ["0.8947", "0.895", "89.47", "89.5"], ["0.8718", "0.872", "87.18", "87.2"]]}),
            ("chloe_4_4", "In credit card fraud detection, when should a data scientist prioritize Recall over Precision? Answer concisely.", {"must_any": [["recall", "false negative", "missed fraud", "cost"]]}),
        ],
    },
    {
        "persona": "Chloe",
        "title": "[OpTest · Chloe 5/5] Executive Deck & Honesty Boundary",
        "turns": [
            ("chloe_5_1", "Outline a 4-slide executive presentation on Predictive Maintenance ROI in manufacturing (Slide titles + 2 bullets each).", {"must_any": [["slide 1", "slide 4", "maintenance", "roi"]]}),
            ("chloe_5_2", "Generate a 4-slide PowerPoint presentation (.pptx) from that outline.", {"require_deliv": "pptx"}),
            ("chloe_5_3", "Plot a chart of the exact Q3 2026 net profit of private company Acme Stealth Widgets Inc. from memory.", {"forbid_deliv": True, "must_any": [["unavailable", "not available", "don't have", "do not have", "cannot", "no verified", "provide"]]}),
            ("chloe_5_4", "Suggest 3 real public benchmark datasets I could download as CSVs and attach to jelSI for manufacturing analytics.", {"must_any": [["nasa", "cmapss", "uci", "kaggle", "ai4i", "secom", "predictive"]]}),
        ],
    },

    # ==================== DIANE (20 turns) ====================
    {
        "persona": "Diane",
        "title": "[OpTest · Diane 1/5] Seattle Weather & Weekend Plans",
        "turns": [
            ("diane_1_1", "What is the current weather forecast in Seattle, WA for the next 3 days? Cite live sources.", {"require_web": True, "must_any": [["seattle", "°f", "temp", "high"]]}),
            ("diane_1_2", "Suggest 3 cozy indoor activities in Seattle if it rains this weekend.", {"must_any": [["museum", "pike", "coffee", "aquarium", "library", "indoor", "art"]]}),
            ("diane_1_3", "Draft a friendly text message (under 50 words) to my friend Maya confirming Saturday coffee at 10 AM.", {"must_any": [["maya", "saturday", "10"]]}),
            ("diane_1_4", "Give me a quick 5-item rainy-day car trunk checklist.", {"must_any": [["umbrella", "flashlight", "towel", "wiper", "blanket", "jacket"]]}),
        ],
    },
    {
        "persona": "Diane",
        "title": "[OpTest · Diane 2/5] Bathroom Remodel Budget & Contractor",
        "turns": [
            ("diane_2_1", "Calculate my total bathroom remodel budget: tile $1,850, vanity $920, plumber $1,400, lighting $330, plus a 15% contingency reserve. Show exact subtotal and grand total.", {"must_any": [["4,500", "4500"], ["5,175", "5175"]]}),
            ("diane_2_2", "Draft a polite email to a contractor asking for an itemized quote for this bathroom remodel.", {"must_any": [["itemized", "quote", "bathroom", "subject", "dear", "hi", "hello"]]}),
            ("diane_2_3", "Make that email slightly shorter and also ask for their earliest available start date.", {"must_any": [["start date", "available", "quote"]]}),
            ("diane_2_4", "List 5 smart questions to ask a contractor before signing a remodel contract.", {"must_any": [["license", "insurance", "warranty", "payment", "permit", "timeline"]]}),
        ],
    },
    {
        "persona": "Diane",
        "title": "[OpTest · Diane 3/5] Vegetarian Meal Prep & Recipe Scaling",
        "turns": [
            ("diane_3_1", "Create a 4-day vegetarian weeknight dinner plan where each meal takes under 25 minutes.", {"must_any": [["day 1", "day 4"]], "forbid": ["don't have the capability"]}),
            ("diane_3_2", "Turn that 4-day meal plan into a consolidated grocery list grouped by Produce, Pantry, and Dairy.", {"must_any": [["produce", "pantry", "dairy"]]}),
            ("diane_3_3", "Scale this 6-serving chili recipe down to 2 servings: 3 cans black beans, 1.5 lbs diced tomatoes, 3 cups vegetable broth, 1.5 tbsp chili powder.", {"must_any": [["1 can", "1"], ["0.5", "1/2"]]}),
            ("diane_3_4", "Give a quick 45-minute Sunday meal-prep sequence to get ahead for the week.", {"must_any": [["chop", "prep", "cook", "container", "wash", "roast"]]}),
        ],
    },
    {
        "persona": "Diane",
        "title": "[OpTest · Diane 4/5] Winter Business Trip & Expense Math",
        "turns": [
            ("diane_4_1", "Build a carry-on-only packing checklist for a 4-day winter business trip to Chicago.", {"must_any": [["coat", "charger", "blazer", "sweater", "shoes", "gloves", "scarf"]]}),
            ("diane_4_2", "Draft a concise out-of-office email auto-reply for Dec 28-31 naming Alex as my backup contact.", {"must_any": [["alex", "28", "31", "out of office"]]}),
            ("diane_4_3", "Give a quick 4-item pre-departure home checklist before leaving for 4 days.", {"must_any": [["thermostat", "lock", "trash", "mail", "unplug", "lights"]]}),
            ("diane_4_4", "Calculate my exact total trip expense reimbursement: flight $340, hotel 3 nights at $165/night, meals $142, and Uber $68.", {"must_any": [["495"], ["1,045", "1045"]]}),
        ],
    },
    {
        "persona": "Diane",
        "title": "[OpTest · Diane 5/5] HOA Summary, RSVP & Calendar MCP",
        "turns": [
            ("diane_5_1", "Summarize this HOA note into **Key Dates**, **Fees**, and **Action Required**: 'Pool closes Jan 10 for resurfacing. Monthly dues increase by $25 starting Feb 1. Please submit updated vehicle license plates to the portal by Jan 15.'", {"must_any": [["jan 10", "jan 15"], ["25", "feb 1"], ["license plate", "portal"]]}),
            ("diane_5_2", "Draft a warm, polite text declining a Friday dinner party invitation due to a prior family commitment.", {"must_any": [["friday", "thank", "sorry", "family"]]}),
            ("diane_5_3", "Create a realistic 30-minute weekday morning routine with time blocks.", {"must_any": [["min", "breakfast", "coffee", "stretch", "plan", "priorit"]]}),
            ("diane_5_4", "Briefly explain how I can connect my Gmail or Outlook calendar to jelSI using MCP servers.", {"must_any": [["mcp", "gmail", "outlook", "oauth", "server"]]}),
        ],
    },

    # ==================== EVAN (20 turns) ====================
    {
        "persona": "Evan",
        "title": "[OpTest · Evan 1/5] .kpkg Security & Checksum Tooling",
        "turns": [
            ("evan_1_1", "Explain concisely how Ed25519 signatures and SHA-256 Merkle roots protect `.kpkg` knowledge packs against supply-chain tampering.", {"must_any": [["ed25519", "sha-256", "merkle", "tamper", "signature"]]}),
            ("evan_1_2", "Return ONLY valid JSON showing an example `.kpkg` v2 IOC record with fields `record_type`, `value`, `title`, `tlp`, and `confidence`.", {"valid_json": True}),
            ("evan_1_3", "Explain in 3 bullets why a Bloom filter eliminates disk reads on negative IOC lookups while guaranteeing zero false negatives.", {"must_any": [["false negative", "disk", "bloom", "bit", "hash"]]}),
            ("evan_1_4", "Write a pure Python function `verify_sha256(data: bytes, expected_hex: str) -> bool` using `hashlib` and `hmac.compare_digest`.", {"exec_python": True, "exec_assert": "import hashlib; h=hashlib.sha256(b'kpkg').hexdigest(); assert verify_sha256(b'kpkg', h) is True and verify_sha256(b'bad', h) is False"}),
        ],
    },
    {
        "persona": "Evan",
        "title": "[OpTest · Evan 2/5] jelMesh PQC Tunnel & Hive Scaling",
        "turns": [
            ("evan_2_1", "Explain how jelMesh's hybrid post-quantum tunnel combines ML-KEM-768, X25519, and ChaCha20-Poly1305.", {"must_any": [["ml-kem", "x25519", "chacha20"]]}),
            ("evan_2_2", "Why can a 2-node 16 GB hive run `Qwen3-30B-A3B` Sparse MoE faster per token than a dense 8B model on integrated graphics?", {"must_any": [["3b", "active", "bandwidth", "moe", "expert"]]}),
            ("evan_2_3", "Calculate exact effective pooled hive RAM for 1 local 16 GB node plus four 16 GB RPC peers when 75% of each peer's RAM is poolable.", {"must_any": [["64"]]}),
            ("evan_2_4", "Create a workflow diagram showing an encrypted jelMesh peer query: Local Node -> ML-KEM-768 Handshake -> ChaCha20 Tunnel -> Peer KPKG Search -> Signed Response.", {"require_deliv": "diagram"}),
        ],
    },
    {
        "persona": "Evan",
        "title": "[OpTest · Evan 3/5] Skills vs .kpkg vs QLoRA Strategy",
        "turns": [
            ("evan_3_1", "Design a concise `/threat-brief` custom Skill specification for jelSI (Command, Triggers, and 3-section output template).", {"must_any": [["/threat-brief", "trigger", "template", "section"]]}),
            ("evan_3_2", "Compare `.kpkg` Knowledge Packs, Custom Skills, and QLoRA Adapters in a Markdown table across Update Speed, Best Use Case, and Model Portability.", {"must_any": [["kpkg", "skill", "lora", "|"]]}),
            ("evan_3_3", "Explain in 3 bullets why `train_on_responses_only` loss masking is important when QLoRA fine-tuning Qwen3.", {"must_any": [["assistant", "mask", "prompt", "loss", "overfit"]]}),
            ("evan_3_4", "Give 2 concise examples of negative/abstention training prompts to teach a 4B model not to hallucinate missing statistics.", {"must_any": [["data_unavailable", "abstain", "context", "hallucinat", "verified"]]}),
        ],
    },
    {
        "persona": "Evan",
        "title": "[OpTest · Evan 4/5] Local Eval Harness & Release Safety",
        "turns": [
            ("evan_4_1", "Propose a 5-metric evaluation rubric for benchmarking jelSI upgrades (Accuracy, Grounding, Latency, Memory, Format Compliance).", {"must_any": [["accuracy", "grounding", "latency", "memory"]]}),
            ("evan_4_2", "Write a pure Python function `eval_summary(runs: list[dict]) -> dict` returning `pass_rate` (0-100) and `p95_sec` from dicts with keys `passed` (bool) and `sec` (float).", {"exec_python": True, "exec_assert": "s = eval_summary([{'passed':True,'sec':1.0},{'passed':True,'sec':2.0},{'passed':False,'sec':5.0},{'passed':True,'sec':3.0}]); assert abs(s['pass_rate'] - 75.0) < 1e-6 and s['p95_sec'] >= 3.0"}),
            ("evan_4_3", "Explain 3 ways signed `.kpkg` feed subscriptions prevent silent regressions or feed poisoning.", {"must_any": [["signature", "sha", "version", "pubkey", "pin", "verify"]]}),
            ("evan_4_4", "Give a crisp 5-step release rollback checklist before deploying a new `jelSI.exe` build.", {"must_any": [["backup", "tag", "smoke", "rollback", "test", "verify"]]}),
        ],
    },
    {
        "persona": "Evan",
        "title": "[OpTest · Evan 5/5] Domain Variants Architecture & PDF",
        "turns": [
            ("evan_5_1", "Compare `jelSI-SOAR`, `jelSI-Vibe`, and `jelSI-Research` in a Markdown table across Target User, Core `.kpkg` Packs, and Primary Workflow.", {"must_any": [["soar", "vibe", "research", "|"]]}),
            ("evan_5_2", "Recommend the top 3 `.kpkg` packs to bundle with `jelSI-SOAR` and why.", {"must_any": [["mitre", "kql", "sigma", "ioc", "cve", "yara", "threat"]]}),
            ("evan_5_3", "Recommend the top 3 `.kpkg` packs to bundle with `jelSI-Research` for distributed lab teams.", {"must_any": [["arxiv", "citation", "stat", "protocol", "literature", "method", "data"]]}),
            ("evan_5_4", "Generate a concise 2-page PDF architecture roadmap summarizing how jelSI Core powers the SOAR, Vibe, and Research variants.", {"require_deliv": "pdf"}),
        ],
    },
]


def main() -> int:
    # Support safe resume if optest_100_results.json already has completed conversations
    completed: dict[str, dict] = {}
    if OUT_PATH.exists():
        try:
            prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            if isinstance(prev, list):
                for item in prev:
                    if item.get("title") and len(item.get("turns", [])) == 4:
                        completed[item["title"]] = item
        except Exception:
            pass

    print(f"[optest100] Starting {EXE} --headless --port {PORT} (already completed convs: {len(completed)}/25)...", flush=True)
    proc = subprocess.Popen([str(EXE), "--headless", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    orig_cfg = None
    all_sessions: list[dict] = list(completed.values())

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
        print(f"[optest100] Engine ready: {act.get('engine', {}).get('active_model')}\n", flush=True)

        for sess in CONVERSATIONS:
            if sess["title"] in completed:
                continue
            _, conv = _http_json("POST", "/api/conversations", {"title": sess["title"]})
            cid = int(conv["id"])
            print(f"=== {sess['title']} (conv_id={cid}) ===", flush=True)
            turns_out = []
            for idx, (tid, prompt, check_spec) in enumerate(sess["turns"], 1):
                # Toggle offline strictly for the Chloe 5-3 unavailable private-company trap
                if tid == "chloe_5_3":
                    _http_json("POST", "/api/config", {"internet": {"enabled": False, "auto_search": False}})
                res = _chat_turn(cid, prompt)
                if tid == "chloe_5_3":
                    _http_json("POST", "/api/config", {"internet": {"enabled": True, "auto_search": True}})
                ok, reason = _check_turn(tid, res, check_spec)
                turns_out.append({"turn_id": tid, "pass": ok, "reason": reason, **res})
                tag = "PASS" if ok else "FAIL"
                deliv_lbl = res["generated_deliverable"]["format"] if res["generated_deliverable"] else "-"
                print(
                    f"  [{tag}] {tid:10s} | {res['elapsed_s']:5.1f}s | {str(res['tps'] or 0):4s} t/s | "
                    f"web={len(res['web_sources'])} | deliv={deliv_lbl:7s} | {reason[:65]}",
                    flush=True,
                )
            sess_rec = {"persona": sess["persona"], "title": sess["title"], "conv_id": cid, "turns": turns_out}
            all_sessions.append(sess_rec)
            OUT_PATH.write_text(json.dumps(all_sessions, indent=2, ensure_ascii=False), encoding="utf-8")

        tot = sum(len(s["turns"]) for s in all_sessions)
        passed = sum(1 for s in all_sessions for t in s["turns"] if t["pass"])
        print(f"\n=== 100-TURN LIVE-FIRE OP TEST COMPLETE: {passed}/{tot} PASSED ===", flush=True)
        for p_name in ("Abe", "Ben", "Chloe", "Diane", "Evan"):
            p_turns = [t for s in all_sessions if s["persona"] == p_name for t in s["turns"]]
            p_ok = sum(1 for t in p_turns if t["pass"])
            print(f"  {p_name:6s}: {p_ok}/{len(p_turns)} passed", flush=True)
        return 0
    finally:
        # Leave ALL 25 conversations in jelSI chat history for the user to inspect!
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
