"""5-Persona Multi-Turn Live-Fire Conversations — Preserved Permanently in jelSI Chat History.

Launches the deployed Windows jelSI.exe, runs 5 realistic 3-turn end-to-end user conversations
(Abe, Ben, Chloe, Diane, Evan — 15 live turns total) through /api/chat/stream,
DOES NOT delete the conversations (so the user can browse every turn, chart, diagram,
web source, and deliverable directly inside jelSI's chat history), and saves a full transcript
to scratch/live_fire_chats_report.json for inspection.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

EXE = Path(r"C:\Users\justi\AppData\Local\Programs\jelSI\jelSI.exe")
PORT = 18499
BASE = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OUT_PATH = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\live_fire_chats_report.json")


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


def _chat_turn(conv_id: int, message: str, timeout: float = 240.0) -> dict:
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
        "visible": vis,
    }


SESSIONS = [
    {
        "persona": "Abe",
        "title": "[Live Fire · Abe] Ransomware IR & Live CVE Hunt",
        "turns": [
            "What are the newest CVEs affecting curl? Include real CVE IDs, CVSS scores, and official links.",
            "Now write a standalone Python script (standard library only) that reads a CSV of firewall logs (`timestamp,src_ip,dst_port,bytes_out`) and flags any host sending over 50 MB total to a single external IP on port 443.",
            "Turn that exfiltration detection logic into a concise 1-page Incident Response playbook with Containment, Eradication, and Recovery steps.",
        ],
    },
    {
        "persona": "Ben",
        "title": "[Live Fire · Ben] Roblox Lava Rising Survival Game",
        "turns": [
            "I want to build a Roblox Lava Rising Survival game. Give me a quick game loop idea and a Roblox Luau Server Script that raises a `LavaPart` smoothly by 0.5 studs every second and kills any player whose Humanoid touches it.",
            "Update that server script to add a 60-second round timer that resets the lava back to Y = 0 and awards +25 Coins in `leaderstats` to every player still alive when time runs out.",
            "Now write a simple Roblox LocalScript that displays the countdown on a `TimerLabel` TextLabel by reading a NumberValue in ReplicatedStorage called `RoundTimer`.",
        ],
    },
    {
        "persona": "Chloe",
        "title": "[Live Fire · Chloe] Regional Energy & Forecasting Report",
        "turns": [
            "Put these 5 states' renewable energy share (%) and average electricity price (cents/kWh) in a clean Markdown table: Texas (31%, 14.2), California (54%, 29.8), Iowa (62%, 13.1), Virginia (14%, 14.5), New York (33%, 23.4). Also compute the exact mean and sample standard deviation of the electricity prices.",
            "Create a grouped bar chart comparing Renewable Share (%) vs Electricity Price (cents/kWh) from that table.",
            "Now generate a 4-slide PowerPoint presentation (.pptx) summarizing the regional energy findings and policy takeaways from our analysis.",
        ],
    },
    {
        "persona": "Diane",
        "title": "[Live Fire · Diane] Asheville Weekend Trip & Budget Assistant",
        "turns": [
            "What is the current weather forecast in Asheville, NC for the next 3 days? Suggest what to pack based on the live temperatures.",
            "Plan a relaxed 2-day Asheville weekend itinerary on a $450 budget (hotel $220, food $130, activities $60, gas $40) and calculate the exact leftover or shortfall if we add a $35 museum ticket.",
            "Draft a short, cheerful text message (under 60 words) to my sister inviting her to join the Asheville trip this weekend.",
        ],
    },
    {
        "persona": "Evan",
        "title": "[Live Fire · Evan] .kpkg Architecture & Self-Upgrade Strategy",
        "turns": [
            "Explain how jelSI's Cold Vault `.kpkg` compression (`content_z` + contentless FTS5), Synaptic Hot Pool, and Bloom Filters let a 16 GB laptop query massive knowledge packs without blowing RAM.",
            "Design a concrete `.kpkg` schema and 5-chapter curriculum for a new 'Linux Kernel & eBPF Observability' knowledge pack, including 3 sanity-check questions to verify pack quality.",
            "Create a workflow diagram showing how a `.kpkg` flows from Compilation -> Ed25519 Signing -> Cold Vault Storage -> Bloom Filter Check -> Hot Pool Pre-Staging -> Chat Citation.",
        ],
    },
]


def main() -> int:
    print(f"[live-fire] Launching {EXE} --headless --port {PORT}...", flush=True)
    proc = subprocess.Popen([str(EXE), "--headless", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    orig_cfg = None
    transcript: list[dict] = []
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
        print(f"[live-fire] Engine active: {act.get('engine', {}).get('active_model')}\n", flush=True)

        for sess in SESSIONS:
            _, conv = _http_json("POST", "/api/conversations", {"title": sess["title"]})
            cid = int(conv["id"])
            print(f"=== {sess['title']} (conv_id={cid}) ===", flush=True)
            turns_out = []
            for idx, prompt in enumerate(sess["turns"], 1):
                res = _chat_turn(cid, prompt)
                turns_out.append(res)
                deliv_lbl = res["generated_deliverable"]["filename"] if res["generated_deliverable"] else "None"
                print(
                    f"  Turn {idx}/3 | {res['elapsed_s']:5.1f}s | {res['tps']} tok/s | len={len(res['visible']):4d} | "
                    f"web={len(res['web_sources'])} | deliv={deliv_lbl} | err={res['error'] or 'none'}",
                    flush=True,
                )
            transcript.append({"persona": sess["persona"], "title": sess["title"], "conv_id": cid, "turns": turns_out})
            OUT_PATH.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\n[live-fire] ALL 5 CONVERSATIONS SAVED IN JELSI CHAT HISTORY + {OUT_PATH}", flush=True)
        return 0
    finally:
        # IMPORTANT: Do NOT delete conversations — user explicitly requested to see them in jelSI chat history!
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
