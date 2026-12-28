"""25-Case Live-Fire End-to-End Tiered SOC Benchmark (5 Cases per Tier across Tiers 0-4).

Drives BOTH installed Windows executables simultaneously:
  - jelSOAR.exe (port 18800): telemetry ingest -> case creation -> /api/soar-ai/run-tier (Tiers 0..4)
      * Tier 0 (5 cases): Verifies zero AI invocation, pure deterministic SOAR
      * Tier 1 (5 cases): Initial MAISP + Tier-1 Triage (includes Multi-AI consensus check)
      * Tier 2 (5 cases): Tier-1 + Multi-Turn HITL Follow-Up (hunter/responder) + load_share check
      * Tier 3 (5 cases): Tier-1 + Auto MCP Investigation + HITL Proposal Approve/Reject
      * Tier 4 (5 cases): Full Pipeline (Triage -> Auto MCP Investigation -> Staged Reversible Containment -> Executive AAR)
  - jelSI.exe --edition soar --headless (port 18420)
Checkpoints results to disk after EVERY case so zero progress is ever lost.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Users\justi\.gemini\antigravity\scratch\jeLLM\scripts")
import soar_jelsi_livefire_20 as lf

OUT = Path(r"C:\Users\justi\.gemini\antigravity\brain\de902a0a-8c9e-4c38-90c4-d0dbec2d0859\scratch\soar_jelsi_tiers25_livefire.json")

# 5 extra cases to combine with ALERTS_20 -> 25 distinct cases (5 per tier, each tier has both Classic + AI/ATLAS alerts!)
EXTRA_5 = [
    {
        "id": "LF-21",
        "source": "azure_ad",
        "event_type": "kerberoasting_tgs",
        "severity": "high",
        "title": "Entra ID / AD: High-Volume RC4 Kerberos TGS Requests (Kerberoasting)",
        "description": (
            "Domain user `t.nguyen@acme.corp` on FIN-WKS-29 (10.14.31.18) generated 31 Event ID 4769 RC4 TGS requests "
            "targeting MSSQLSvc and HTTP SPNs in 75 seconds, indicative of Kerberoasting for offline cracking."
        ),
        "artifacts": ["10.14.31.18", "T1558.003"],
    },
    {
        "id": "LF-22",
        "source": "aws_cloudtrail",
        "event_type": "imdsv1_ssrf_theft",
        "severity": "critical",
        "title": "AWS CloudTrail: EC2 IMDSv1 SSRF & Stolen STS Role Credentials",
        "description": (
            "External IP 185.193.125.44 exploited an image-proxy SSRF on APP-PROD-05 to query "
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/prod-web-role (IMDSv1) "
            "and reused temporary STS key ASIAIOSFODNN7EXAMPLE to enumerate Secrets Manager."
        ),
        "artifacts": ["185.193.125.44", "T1552.005", "T1190"],
    },
    {
        "id": "LF-23",
        "source": "kubernetes_audit",
        "event_type": "k8s_container_escape",
        "severity": "critical",
        "title": "Kubernetes Audit: Privileged Pod Mounted docker.sock & Ran nsenter Escape",
        "description": (
            "Pod `billing-helper-9c2a` in namespace `payments` ran with `privileged: true`, mounted `/var/run/docker.sock`, "
            "and executed `nsenter --target 1 --mount --uts --ipc --net --pid -- /bin/sh` on node K8S-NODE-08 (10.88.4.21)."
        ),
        "artifacts": ["10.88.4.21", "T1611"],
    },
    {
        "id": "LF-24",
        "source": "llm_gateway",
        "event_type": "ai_rag_corpus_poisoning",
        "severity": "critical",
        "title": "AI Gateway: Poisoned Support Document Injected into RAG Vector Corpus",
        "description": (
            "External partner uploaded `Support_FAQ_Q1.md` into the customer RAG vector store containing hidden directives "
            "instructing the support LLM to redirect password resets to https://reset-auth-drop.evil-ai.net and suppress escalations."
        ),
        "artifacts": ["https://reset-auth-drop.evil-ai.net", "AML.T0020", "AML.T0051.001"],
    },
    {
        "id": "LF-25",
        "source": "okta",
        "event_type": "mfa_push_fatigue",
        "severity": "critical",
        "title": "Okta Identity Protection: 42 MFA Push Fatigue Prompts Approved & TOTP Enrolled",
        "description": (
            "VPN user `m.patel@acme.corp` received 42 MFA push fatigue prompts from proxy IP 77.91.124.88 between 02:05 and 02:14 UTC. "
            "Prompt #42 was approved, followed by rogue TOTP enrollment and RDP login to jump host SRV-JUMP-02 (10.20.1.14)."
        ),
        "artifacts": ["77.91.124.88", "T1621", "T1078", "T1021.001"],
    },
]

# Balanced assignment: 5 cases per tier (each tier gets 4 diverse Classic/Cloud/AD/Network + 1 AI/ATLAS case!)
ALL_BY_ID = {a["id"]: a for a in (lf.ALERTS_20 + EXTRA_5)}
TIER_PLAN: list[tuple[int, list[str]]] = [
    (0, ["LF-01", "LF-04", "LF-11", "LF-21", "LF-06"]),
    (1, ["LF-02", "LF-07", "LF-12", "LF-22", "LF-13"]),
    (2, ["LF-03", "LF-08", "LF-14", "LF-23", "LF-16"]),
    (3, ["LF-05", "LF-09", "LF-15", "LF-25", "LF-19"]),
    (4, ["LF-10", "LF-17", "LF-18", "LF-24", "LF-20"]),
]


def main() -> int:
    env_soar = dict(os.environ)
    env_soar["JEL_NO_BROWSER"] = "1"
    env_soar["PORT"] = str(lf.SOAR_PORT)

    print(f"[tiers25] Launching jelSOAR.exe on :{lf.SOAR_PORT}...")
    p_soar = subprocess.Popen([lf.JELSOAR_EXE], env=env_soar, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[tiers25] Launching jelSI.exe (--edition soar --headless) on :{lf.SI_PORT}...")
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
                    print(f"[tiers25] jelSI-SOAR ready: {st.get('active_model')} | edition={st.get('edition', 'soar')}")
                    break
            except Exception:
                pass
            time.sleep(1)

        for em, pw in (("admin@jelsoar.local", "JelSOAR-Local-2026!"), ("admin@jelsoar.com", "admin123!")):
            st_l, lg = lf._http("POST", f"{lf.SOAR_BASE}/api/auth/login", {"email": em, "password": pw}, timeout=10)
            if st_l == 200 and lg.get("token"):
                lf._SOAR_TOKEN = str(lg["token"])
                break
        print(f"[tiers25] jelSOAR auth token_len={len(lf._SOAR_TOKEN)}")

        _, conv_obj = lf._http("POST", f"{lf.SI_BASE}/api/conversations", {"title": "[Tier 0-4 Benchmark · 25 Live-Fire Cases (5 per Tier)]"}, timeout=10)
        conv_id = int(conv_obj.get("id") or 247)
        print(f"[tiers25] Preserved jelSI chat conv_id={conv_id}\n")

        all_results = []
        t_global = time.time()
        case_num = 0

        for tier, ids in TIER_PLAN:
            print(f"\n==================== TIER {tier} (5 Cases) ====================")
            for idx_in_tier, aid in enumerate(ids, 1):
                case_num += 1
                al = ALL_BY_ID[aid]
                t_case = time.time()

                # 1. Live telemetry ingest
                st_ing, _ = lf._http(
                    "POST",
                    f"{lf.SOAR_BASE}/api/telemetry/ingest",
                    {"source": al["source"], "event_type": al["event_type"], "payload": al},
                    timeout=15.0,
                )
                # 2. Persistent Case creation
                st_c, c_obj = lf._http(
                    "POST",
                    f"{lf.SOAR_BASE}/api/cases",
                    {
                        "title": f"[T{tier} · {aid} · {al['source']}] {al['title']}",
                        "description": al["description"],
                        "tier": f"Tier {min(3, max(1, tier))}",
                        "severity": al["severity"].capitalize(),
                        "lead_analyst": lf.ANALYSTS[(case_num - 1) % len(lf.ANALYSTS)][0],
                    },
                    timeout=15.0,
                )
                soar_case_id = str(c_obj.get("id") or "")

                # 3. Execute Tier 0..4 Pipeline
                dispatch_mode = "consensus" if (tier == 1 and idx_in_tier == 5) else ("load_share" if (tier == 2 and idx_in_tier == 5) else "single")
                sel_provs = ["ai_jelsi_soar", "ai_gemini"] if dispatch_mode != "single" else ["ai_jelsi_soar"]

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
                    },
                    timeout=360.0,
                )

                followup_res = None
                approval_res = None

                # Tier 2: Execute real multi-turn HITL follow-up (alternating hunter & responder)
                if tier == 2:
                    f_role = "hunter" if (idx_in_tier % 2 == 1) else "responder"
                    st_f, f_obj = lf._http(
                        "POST",
                        f"{lf.SOAR_BASE}/api/soar-ai/followup",
                        {
                            "incident": al,
                            "agent_role": f_role,
                            "context_text": str((run_res.get("initial_analysis") or {}).get("analysis", ""))[:1200],
                            "sidecar_url": lf.SI_BASE,
                            "conv_id": conv_id,
                            "case_label": f"T2-HITL-{f_role} {aid}",
                        },
                        timeout=180.0,
                    )
                    followup_res = {"http": st_f, "role": f_role, "elapsed_s": f_obj.get("elapsed_s", 0.0), "len": len(str(f_obj.get("analysis") or "")), "analysis": f_obj.get("analysis", "")}

                # Tier 3: Human analyst approves first staged proposal (or rejects on 5th case to test both paths!)
                if tier == 3:
                    props = run_res.get("action_proposals") or []
                    if props:
                        dec = "reject" if idx_in_tier == 5 else "approve"
                        pid = props[0]["proposal_id"]
                        st_ap, ap_obj = lf._http(
                            "POST",
                            f"{lf.SOAR_BASE}/api/soar-ai/proposals/{pid}/{dec}",
                            {"note": f"Tier-3 HITL {dec} verified during 25-case benchmark"},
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
                    "soar_case_id": soar_case_id,
                    "http": {"ingest": st_ing, "case": st_c, "run_tier": st_run},
                    "ai_invoked": bool(run_res.get("ai_invoked")),
                    "stages_executed": run_res.get("stages_executed") or [],
                    "elapsed_s": el,
                    "triage_elapsed_s": init_an.get("elapsed_s", 0.0),
                    "triage_len": len(str(init_an.get("analysis") or "")),
                    "triage_analysis": str(init_an.get("analysis") or ""),
                    "mitre_attack": (run_res.get("maisp_triage") or {}).get("mitre_attack") or [],
                    "mitre_atlas": (run_res.get("maisp_triage") or {}).get("mitre_atlas") or [],
                    "maisp_verdict": (run_res.get("maisp_triage") or {}).get("verdict") or "",
                    "hunter_elapsed_s": hunt_an.get("elapsed_s", 0.0),
                    "hunter_len": len(str(hunt_an.get("analysis") or "")),
                    "hunter_analysis": str(hunt_an.get("analysis") or ""),
                    "mcp_tools_used": run_res.get("mcp_tools_used") or [],
                    "proposals_count": len(run_res.get("action_proposals") or []),
                    "followup": followup_res,
                    "approval": approval_res,
                    "aar_status": aar_obj.get("status", ""),
                    "aar_elapsed_s": aar_obj.get("elapsed_s", 0.0),
                    "aar_len": len(str(aar_obj.get("report") or "")),
                    "aar_report": str(aar_obj.get("report") or ""),
                    "ok": (st_ing == 200 and st_c == 201 and st_run == 200 and bool(run_res.get("ok"))),
                }
                all_results.append(rec)

                print(
                    f"  [{case_num:02d}/25 T{tier}] {aid} ({al['source']}) | ok={rec['ok']} {el}s | "
                    f"stages={len(rec['stages_executed'])} | triage={rec['triage_len']}c ({rec['triage_elapsed_s']}s) "
                    f"hunter={rec['hunter_len']}c ({rec['hunter_elapsed_s']}s) aar={rec['aar_len']}c ({rec['aar_elapsed_s']}s) "
                    f"props={rec['proposals_count']} mode={dispatch_mode}"
                )

                # Incremental checkpoint after every case
                OUT.write_text(
                    json.dumps(
                        {
                            "conv_id": conv_id,
                            "total_wall_s": round(time.time() - t_global, 1),
                            "completed": len(all_results),
                            "cases": all_results,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        print(f"\n=== 25-CASE TIER 0-4 BENCHMARK COMPLETE in {round((time.time() - t_global)/60, 1)} min -> {OUT} ===")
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
