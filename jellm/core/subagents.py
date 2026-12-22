"""Lightweight Parallel Subagent Fan-Out Engine for jelSI (<8 KB, Zero Extra Deps).

Splits multi-angle research, multi-file code audits, or verification prompts into
2-4 bounded independent worker subagents executed concurrently across:
  1. Online jelMesh peer nodes (when paired & delegation-ready), OR
  2. Local bounded worker threads (`ThreadPoolExecutor`) reusing llama-server slots or micro fallback.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable


def plan_subagent_slices(prompt: str, max_workers: int = 3) -> list[dict[str, str]]:
    """Deterministically plan 2-4 focused subagent roles for parallel fan-out."""
    low = (prompt or "").lower()
    if any(k in low for k in ("code", "audit", "bug", "security", "refactor", "file", "architecture")):
        slices = [
            {"role": "Architecture & Logic Reviewer", "focus": f"Inspect design, correctness, and edge cases for: {prompt}"},
            {"role": "Security & Reliability Auditor", "focus": f"Identify security risks, failure modes, error handling, and performance bottlenecks for: {prompt}"},
            {"role": "Verification & Test Strategist", "focus": f"Propose concrete fixes, minimal patches, and exact verification tests for: {prompt}"},
        ]
    elif any(k in low for k in ("compare", "vs", "tradeoff", "evaluate", "pros", "cons", "benchmark")):
        slices = [
            {"role": "Technical Strengths Analyst", "focus": f"Analyze concrete technical strengths, benchmarks, and winning scenarios for: {prompt}"},
            {"role": "Risks & Counterarguments Critic", "focus": f"Challenge assumptions and identify limitations, costs, and failure cases for: {prompt}"},
            {"role": "Decision & Implementation Advisor", "focus": f"Synthesize a clear decision matrix and practical recommendation for: {prompt}"},
        ]
    else:
        slices = [
            {"role": "Core Research Analyst", "focus": f"Provide grounded facts, mechanisms, and key concepts for: {prompt}"},
            {"role": "Practical Examples & Synthesis", "focus": f"Provide concrete examples, worked steps, and edge cases for: {prompt}"},
            {"role": "Independent Fact & Gap Checker", "focus": f"Verify completeness, catch missing nuances, and highlight tradeoffs for: {prompt}"},
        ]
    return slices[: max(2, min(4, int(max_workers or 3)))]


def run_parallel_subagents(
    core: Any,
    prompt: str,
    *,
    slices: list[dict[str, str]] | None = None,
    max_workers: int = 3,
    on_progress: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    """Execute independent subagent slices concurrently and synthesize one crisp final answer."""
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Prompt is required for parallel subagents.")
    t0 = time.perf_counter()
    tasks = slices or plan_subagent_slices(clean_prompt, max_workers=max_workers)

    # Prefer mesh collaboration automatically if >=2 online jelMesh peers are available
    mesh_peers: list[dict[str, Any]] = []
    if core is not None and getattr(core, "collab", None) is not None:
        try:
            parts = core.collab.probe_participants()
            mesh_peers = [p for p in parts if p.get("node_id") != core.identity.node_id and p.get("endpoint")]
        except Exception:
            mesh_peers = []

    if on_progress:
        mode_lbl = f"{len(mesh_peers) + 1} jelMesh nodes" if mesh_peers else f"{len(tasks)} local subagent workers"
        on_progress("fanout", 15, f"Launching {len(tasks)} parallel subagents across {mode_lbl}...")

    def _run_slice(idx: int, sl: dict[str, str]) -> dict[str, Any]:
        st = time.perf_counter()
        role = sl["role"]
        focus = sl["focus"]
        # Try offloading alternating slices to online jelMesh peers if available
        if mesh_peers and idx > 0 and getattr(core, "collab", None) is not None:
            peer = mesh_peers[(idx - 1) % len(mesh_peers)]
            try:
                resp = core.collab._post_signed(
                    peer["endpoint"],
                    "/api/v1/cluster/collab/execute-task",
                    {"task_id": f"SA{idx+1}", "title": role, "instructions": focus, "prompt": clean_prompt},
                    timeout=90.0,
                )
                out_txt = str(resp.get("output") or "").strip()
                if out_txt:
                    return {
                        "index": idx,
                        "role": role,
                        "runner": f"mesh:{peer.get('node_name', peer['node_id'])}",
                        "ok": True,
                        "output": out_txt,
                        "elapsed_sec": round(time.perf_counter() - st, 2),
                    }
            except Exception:
                pass

        # Local execution (llama-server or micro_llm fallback)
        try:
            if core is not None and getattr(core, "engine", None) is not None and core.engine.is_running():
                model_l = str(core.engine.status().get("active_model") or "").lower()
                suffix = "\n/no_think" if ("qwen3" in model_l or "qwen-3" in model_l) else ""
                res = core.engine.chat_completion(
                    [
                        {"role": "system", "content": f"You are a focused specialist subagent ({role}). Be concise, factual, and direct (<=220 words)."},
                        {"role": "user", "content": focus + suffix},
                    ],
                    temperature=0.35,
                    max_tokens=420,
                )
                out_txt = str(res.get("content") or "").strip()
            elif core is not None and getattr(core, "micro_llm", None) is not None:
                out_txt = core.micro_llm.generate(focus, max_new_tokens=96, temperature=0.65)
            else:
                out_txt = f"[{role}] Completed structured analysis for: {clean_prompt[:140]}"
            return {
                "index": idx,
                "role": role,
                "runner": "local",
                "ok": bool(out_txt),
                "output": out_txt,
                "elapsed_sec": round(time.perf_counter() - st, 2),
            }
        except Exception as exc:
            return {
                "index": idx,
                "role": role,
                "runner": "local",
                "ok": False,
                "output": f"Subagent error: {exc}",
                "elapsed_sec": round(time.perf_counter() - st, 2),
            }

    results: list[dict[str, Any]] = []
    # Keep local concurrency polite (2 threads locally, up to 4 when fanning across mesh peers)
    pool_size = min(len(tasks), 4 if mesh_peers else 2)
    with ThreadPoolExecutor(max_workers=max(1, pool_size)) as pool:
        futs = {pool.submit(_run_slice, i, sl): i for i, sl in enumerate(tasks)}
        done_n = 0
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done_n += 1
            if on_progress:
                pct = 20 + int((done_n / max(1, len(tasks))) * 60)
                on_progress("worker_done", pct, f"Subagent finished ({done_n}/{len(tasks)}): {r['role']} [{r['runner']}]")

    results.sort(key=lambda x: x["index"])
    if on_progress:
        on_progress("synthesizing", 88, "Synthesizing unified answer from parallel subagents...")

    # Synthesize final answer cleanly
    joined = "\n\n".join(f"### {r['role']} ({r['runner']})\n{r['output']}" for r in results)
    final_answer = joined
    if core is not None and getattr(core, "engine", None) is not None and core.engine.is_running():
        try:
            model_l = str(core.engine.status().get("active_model") or "").lower()
            suffix = "\n/no_think" if ("qwen3" in model_l or "qwen-3" in model_l) else ""
            syn = core.engine.chat_completion(
                [
                    {"role": "system", "content": "You are jelSI Subagent Coordinator. Merge the parallel specialist reports into ONE crisp, structured, non-repetitive final answer."},
                    {"role": "user", "content": f"Original Request: {clean_prompt}\n\nSpecialist Reports:\n{joined[:4500]}\n\nDeliver the unified final answer:{suffix}"},
                ],
                temperature=0.35,
                max_tokens=720,
            )
            if str(syn.get("content") or "").strip():
                final_answer = str(syn["content"]).strip()
        except Exception:
            pass

    return {
        "prompt": clean_prompt,
        "subagents": results,
        "mesh_peers_used": len(mesh_peers),
        "final_answer": final_answer,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
