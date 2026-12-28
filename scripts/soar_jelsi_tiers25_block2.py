"""Block 2 — 25-Case Live-Fire Tier 0-4 Benchmark (5 Cases per Tier, Rotated Alert Matrix + Delta AAR).

Tests all 25 alerts rotated into NEW tiers compared to Block 1, verifying:
  - Tier 0 (5 cases): Zero AI calls (deterministic SOAR)
  - Tier 1 (5 cases): Initial MAISP + Triage (+ consensus check on case #5)
  - Tier 2 (5 cases): Initial + Multi-Turn HITL hunter/responder (+ load_share failover on case #5)
  - Tier 3 (5 cases): Auto compact MCP Threat-Hunter + HITL Approve/Reject proposals
  - Tier 4 (5 cases): Full Pipeline + Compact Delta AAR (4 sync + 1 async_aar=True)
Checkpoints incrementally to scratch/soar_jelsi_tiers25_block2.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Users\justi\.gemini\antigravity\scratch\jeLLM\scripts")
import soar_jelsi_livefire_20 as lf
import soar_jelsi_tiers25_livefire as b1

OUT = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\soar_jelsi_tiers25_block2.json")

# Rotated matrix: every alert moves to a DIFFERENT tier than Block 1 (4 classic/cloud/AD + 1 AI/ATLAS per tier!)
TIER_PLAN_BLOCK2: list[tuple[int, list[str]]] = [
    (0, ["LF-10", "LF-17", "LF-18", "LF-25", "LF-20"]),
    (1, ["LF-03", "LF-05", "LF-09", "LF-15", "LF-19"]),
    (2, ["LF-01", "LF-04", "LF-11", "LF-21", "LF-24"]),
    (3, ["LF-02", "LF-07", "LF-12", "LF-22", "LF-06"]),
    (4, ["LF-08", "LF-14", "LF-23", "LF-16", "LF-13"]),
]


def main() -> int:
    env_soar = dict(os.environ)
    env_soar["JEL_NO_BROWSER"] = "1"
    env_soar["PORT"] = str(lf.SOAR_PORT)

    print(f"[block2] Launching jelSOAR.exe on :{lf.SOAR_PORT}...")
    p_soar = subprocess.Popen([lf.JELSOAR_EXE], env=env_soar, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[block2] Launching jelSI.exe (--edition soar --headless) on :{lf.SI_PORT}...")
    p_si = subprocess.Popen([lf.JELSI_EXE, "--edition", "soar", "--headless", "--port", str(lf.SI_PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        for _ in range(60):
            try:
                if lf._http("GET", f"{lf.SOAR_BASE}/api/maisp/feed.json", timeout=3)[0] == 200 and lf._http("GET", f"{lf.SI_BASE}/api/health", timeout=3)[0] == 200:
                    break
            except Exception:
                pass
            time.sleep(1)

        try:
            lf._http("POST", f"{lf.SI_BASE}/api/engine/start", {}, timeout=60)
        except Exception:
            pass
        for _ in range(60):
            try:
                _, st = lf._http("GET", f"{lf.SI_BASE}/api/status", timeout=3)
                if st.get("engine_running"):
                    print(f"[block2] jelSI-SOAR ready: {st.get('active_model')} | edition={st.get('edition', 'soar')}")
                    break
            except Exception:
                pass
            time.sleep(1)

        for em, pw in (("admin@jelsoar.local", "JelSOAR-Local-2026!"), ("admin@jelsoar.com", "admin123!")):
            st_l, lg = lf._http("POST", f"{lf.SOAR_BASE}/api/auth/login", {"email": em, "password": pw}, timeout=10)
            if st_l == 200 and lg.get("token"):
                lf._SOAR_TOKEN = str(lg["token"])
                break
        print(f"[block2] jelSOAR auth token_len={len(lf._SOAR_TOKEN)}")

        _, conv_obj = lf._http("POST", f"{lf.SI_BASE}/api/conversations", {"title": "[Tier 0-4 Benchmark · Block 2 (25 Cases · Delta AAR)]"}, timeout=10)
        conv_id = int(conv_obj.get("id") or 248)
        print(f"[block2] Preserved jelSI chat conv_id={conv_id}\n")

        all_results = []
        t_global = time.time()
        case_num = 0

        for tier, ids in TIER_PLAN_BLOCK2:
            print(f"\n==================== BLOCK 2 · TIER {tier} (5 Cases) ====================")
            for idx_in_tier, aid in enumerate(ids, 1):
                case_num += 1
                al = b1.ALL_BY_ID[aid]
                t_case = time.time()

                st_ing, _ = lf._http(
                    "POST",
                    f"{lf.SOAR_BASE}/api/telemetry/ingest",
                    {"source": al["source"], "event_type": al["event_type"], "payload": al},
                    timeout=15.0,
                )
                st_c, c_obj = lf._http(
                    "POST",
                    f"{lf.SOAR_BASE}/api/cases",
                    {
                        "title": f"[B2-T{tier} · {aid} · {al['source']}] {al['title']}",
                        "description": al["description"],
                        "tier": f"Tier {min(3, max(1, tier))}",
                        "severity": al["severity"].capitalize(),
                        "lead_analyst": lf.ANALYSTS[(case_num - 1) % len(lf.ANALYSTS)][0],
                    },
                    timeout=15.0,
                )
                soar_case_id = str(c_obj.get("id") or "")

                dispatch_mode = "consensus" if (tier == 1 and idx_in_tier == 5) else ("load_share" if (tier == 2 and idx_in_tier == 5) else "single")
                sel_provs = ["ai_jelsi_soar", "ai_gemini"] if dispatch_mode != "single" else ["ai_jelsi_soar"]
                async_aar = (tier == 4 and idx_in_tier == 5)

                st_run, run_res = lf._http(
                    "POST",
                    f"{lf.SOAR_BASE}/api/soar-ai/run-tier",
                    {
                        "incident": al,
                        "case_id": soar_case_id,
                        "tier": tier,
                        "dispatch_mode": dispatch_mode,
                        "selected_ai_providers": sel_provs,
                        "sidecar_url": lf.SI_BASE,
                        "conv_id": conv_id if tier > 0 else None,
                        "async_aar": async_aar,
                    },
                    timeout=300.0,
                )

                followup_res = None
                approval_res = None

                if tier == 2:
                    f_role = "hunter" if (idx_in_tier % 2 == 1) else "responder"
                    st_f, f_obj = lf._http(
                        "POST",
                        f"{lf.SOAR_BASE}/api/soar-ai/followup",
                        {
                            "incident": al,
                            "agent_role": f_role,
                            "context_text": str((run_res.get("initial_analysis") or {}).get("analysis", ""))[:800],
                            "sidecar_url": lf.SI_BASE,
                            "conv_id": conv_id,
                            "case_label": f"B2-T2-{f_role} {aid}",
                        },
                        timeout=180.0,
                    )
                    followup_res = {"http": st_f, "role": f_role, "elapsed_s": f_obj.get("elapsed_s", 0.0), "len": len(str(f_obj.get("analysis") or ""))}

                if tier == 3:
                    props = run_res.get("action_proposals") or []
                    if props:
                        dec = "reject" if idx_in_tier == 5 else "approve"
                        pid = props[0]["proposal_id"]
                        st_ap, ap_obj = lf._http(
                            "POST",
                            f"{lf.SOAR_BASE}/api/soar-ai/proposals/{pid}/{dec}",
                            {"note": f"Block 2 Tier-3 HITL {dec}"},
                            timeout=10.0,
                        )
                        approval_res = {"http": st_ap, "decision": dec, "proposal_id": pid, "new_status": (ap_obj.get("proposal") or {}).get("status")}

                el = round(time.time() - t_case, 1)
                init_an = run_res.get("initial_analysis") or {}
                hunt_an = run_res.get("automated_investigation") or {}
                aar_obj = run_res.get("aar_for_human_review") or {}

                rec = {
                    "case_num": case_num,
                    "tier": tier,
                    "alert_id": aid,
                    "source": al["source"],
                    "dispatch_mode": dispatch_mode,
                    "async_aar": async_aar,
                    "soar_case_id": soar_case_id,
                    "http": {"ingest": st_ing, "case": st_c, "run_tier": st_run},
                    "ai_invoked": bool(run_res.get("ai_invoked")),
                    "stages_executed": run_res.get("stages_executed") or [],
                    "stage_warnings": run_res.get("stage_warnings") or [],
                    "elapsed_s": el,
                    "triage_elapsed_s": init_an.get("elapsed_s", 0.0),
                    "triage_len": len(str(init_an.get("analysis") or "")),
                    "mitre_attack": (run_res.get("maisp_triage") or {}).get("mitre_attack") or [],
                    "mitre_atlas": (run_res.get("maisp_triage") or {}).get("mitre_atlas") or [],
                    "maisp_verdict": (run_res.get("maisp_triage") or {}).get("verdict") or "",
                    "hunter_elapsed_s": hunt_an.get("elapsed_s", 0.0),
                    "hunter_len": len(str(hunt_an.get("analysis") or "")),
                    "proposals_count": len(run_res.get("action_proposals") or []),
                    "proposal_keys": [p.get("action_key") for p in (run_res.get("action_proposals") or [])],
                    "followup": followup_res,
                    "approval": approval_res,
                    "aar_status": aar_obj.get("status", ""),
                    "aar_elapsed_s": aar_obj.get("elapsed_s", 0.0),
                    "aar_len": len(str(aar_obj.get("report") or "")),
                    "aar_report": str(aar_obj.get("report") or ""),
                    "ok": (st_ing == 200 and st_c == 201 and st_run == 200 and bool(run_res.get("ok")) and len(run_res.get("stage_warnings") or []) == 0),
                }
                all_results.append(rec)

                print(
                    f"  [{case_num:02d}/25 T{tier}] {aid} ({al['source']}) | ok={rec['ok']} {el}s | "
                    f"triage={rec['triage_elapsed_s']}s hunter={rec['hunter_elapsed_s']}s aar={rec['aar_elapsed_s']}s({rec['aar_status'] or '-'}) | "
                    f"props={rec['proposals_count']} {rec['proposal_keys']} mode={dispatch_mode}"
                )

                OUT.write_text(
                    json.dumps(
                        {
                            "block": 2,
                            "conv_id": conv_id,
                            "total_wall_s": round(time.time() - t_global, 1),
                            "completed": len(all_results),
                            "cases": all_results,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        print(f"\n=== BLOCK 2 (25 CASES) COMPLETE in {round((time.time() - t_global)/60, 1)} min -> {OUT} ===")
        return 0
    finally:
        p_soar.terminate()
        p_si.terminate()
        for p in (p_soar, p_si):
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
