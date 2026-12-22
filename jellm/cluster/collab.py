"""jelMesh Collaborative Multi-Node Task Orchestration (jellm-mesh/2.0).

Implements opt-in distributed collaborative problem solving across connected jelSI nodes:
1. Signed Compute Scoring (GPU/VRAM + RAM + CPU + active model readiness + load penalty)
2. Fair Leader Election with 2.5% tie-band random tie-breaker (secrets.choice)
3. Leader task decomposition, domain+compute-aware delegation (including Leader itself),
   parallel execution with fault-tolerant fallback
4. Leader verification (completeness, static code/math sandbox checks, consistency synthesis)
5. Leader-hosted persistent job store (SQLite) + signed receipts + any-node retrieval
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import contextlib
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..core.app_builder import build_app_deliverables, detect_app_build_intent, install_app_to_desktop
from ..core.doc_studio import detect_doc_output_intent, generate_deliverable
from ..core.local_sandbox import run_sandboxed_python
from ..core.reasoning_router import inspect_response_defects
from ..core.resources import probe_hardware
from ..core.self_coder import detect_self_modification_intent
from ..kpkg.auto_builder import detect_skill_pack_intent, slugify_pack_id
from ..kpkg.package import compile_kpkg
from ..paths import CLUSTER_DIR, EXPORTS_DIR, KPKG_DIR, ensure_directories
from .identity import NodeIdentity
from .mesh import detect_lan_ipv4
from .rpc_pool import (
    build_rpc_endpoint_list,
    classify_model_specialties,
    classify_subtask_specialty,
    recommend_fallback_after_node_drop,
    recommend_mesh_models,
)

TIE_MARGIN = 0.025  # 2.5% tie-band for fair random leader selection among top nodes
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class MeshCancelledError(Exception):
    """Raised cleanly when a user cancels an active collaborative mesh project."""


def compute_node_power_profile(
    core: Any,
    active_jobs: int = 0,
    measured_tps: float = 0.0,
) -> dict[str, Any]:
    """Compute a transparent, reproducible hardware & readiness compute score (0..1000)."""
    cfg = core.config.get() if getattr(core, "config", None) else {}
    hw_cfg = cfg.get("hardware", {})
    snap = probe_hardware(hw_cfg)

    gpus: list[dict[str, Any]] = []
    engine_running = False
    active_model = str(cfg.get("model", {}).get("active_gguf", ""))
    if getattr(core, "engine", None):
        try:
            st = core.engine.status()
            engine_running = bool(st.get("running", False))
            if st.get("active_model"):
                active_model = str(st["active_model"])
            gpus = list(core.engine.detect_gpus() or [])
        except Exception:
            pass

    # 1. GPU / Accelerator tier score (0..450)
    gpu_score = 40.0
    gpu_label = "CPU"
    best_vram_gb = 0.0
    if gpus:
        best_gpu = max(gpus, key=lambda g: float(g.get("free_mib") or g.get("total_mib") or 0))
        backend = str(best_gpu.get("backend") or "GPU")
        vram_mib = float(best_gpu.get("free_mib") or best_gpu.get("total_mib") or 0)
        best_vram_gb = round(vram_mib / 1024.0, 1)
        gpu_label = f"{backend} ({best_gpu.get('name', 'GPU')[:26]})"
        tier_base = 220.0 if backend in ("CUDA", "Apple Metal") else 160.0
        gpu_score = min(450.0, tier_base + min(230.0, best_vram_gb * 18.0))
    else:
        accels = snap.get("accelerators") or []
        if "CUDA" in accels or "Apple Metal" in accels:
            gpu_score = 210.0
            gpu_label = accels[0]
        elif "Vulkan" in accels:
            gpu_score = 150.0
            gpu_label = "Vulkan"

    # 2. RAM capacity & headroom score (0..220)
    ram_total = float(snap.get("ram_total_gb", 8.0))
    ram_avail = float(snap.get("ram_available_gb", 4.0))
    ram_cap = min(ram_total, float(hw_cfg.get("ram_limit_gb", 16.0)))
    ram_score = min(220.0, (ram_cap * 6.5) + (ram_avail * 5.0))

    # 3. CPU cores score (0..130)
    cpu_cores = int(snap.get("cpu_cores", os.cpu_count() or 4))
    cpu_score = min(130.0, cpu_cores * 8.0)

    # 4. Model tier & warm-engine readiness score (0..200)
    model_score = 35.0
    m_low = active_model.lower()
    if any(k in m_low for k in ("14b", "12b", "32b", "70b")):
        model_score = 110.0
    elif any(k in m_low for k in ("7b", "8b", "9b")):
        model_score = 85.0
    elif any(k in m_low for k in ("3b", "4b")):
        model_score = 65.0
    if engine_running:
        model_score += 55.0
    if measured_tps > 0:
        model_score += min(35.0, measured_tps * 1.5)

    # 5. Active load penalty so idle nodes win leadership
    load_penalty = float(active_jobs) * 120.0
    total = max(10.0, min(1000.0, round(gpu_score + ram_score + cpu_score + model_score - load_penalty, 1)))

    return {
        "compute_score": total,
        "gpu_label": gpu_label,
        "vram_gb": best_vram_gb,
        "ram_total_gb": round(ram_total, 1),
        "ram_budget_gb": round(ram_cap, 1),
        "ram_available_gb": round(ram_avail, 1),
        "cpu_cores": cpu_cores,
        "active_model": active_model,
        "specialties": classify_model_specialties(active_model),
        "rpc_endpoint": (
            (core.engine.rpc_worker_status().get("endpoint") if getattr(core, "engine", None) else "")
            or str(cfg.get("cluster", {}).get("rpc_endpoint", "") or "").strip()
        ),
        "engine_running": engine_running,
        "active_jobs": int(active_jobs),
        "measured_tps": round(float(measured_tps), 1),
    }


def elect_leader(candidates: list[dict[str, Any]], tie_margin: float = TIE_MARGIN) -> dict[str, Any]:
    """Elect the highest-scoring node; break ties within `tie_margin` (default 2.5%) at random."""
    if not candidates:
        raise ValueError("Cannot elect a leader with zero participating nodes.")

    scored = sorted(candidates, key=lambda c: float(c.get("compute_score", 0.0)), reverse=True)
    max_score = float(scored[0].get("compute_score", 0.0))
    threshold = max_score * (1.0 - max(0.0, float(tie_margin)))
    tied = [c for c in scored if float(c.get("compute_score", 0.0)) >= threshold]

    tie_broken_randomly = len(tied) > 1
    winner = secrets.choice(tied) if tie_broken_randomly else tied[0]

    return {
        "leader_node_id": winner["node_id"],
        "leader_name": winner.get("node_name", winner["node_id"]),
        "leader_endpoint": winner.get("endpoint", ""),
        "leader_score": float(winner.get("compute_score", 0.0)),
        "max_score": max_score,
        "tie_margin_pct": round(tie_margin * 100.0, 2),
        "tied_node_ids": [c["node_id"] for c in tied],
        "tie_broken_randomly": tie_broken_randomly,
        "candidates": [
            {
                "node_id": c["node_id"],
                "node_name": c.get("node_name", c["node_id"]),
                "endpoint": c.get("endpoint", ""),
                "compute_score": float(c.get("compute_score", 0.0)),
                "gpu_label": c.get("gpu_label", "CPU"),
                "ram_total_gb": c.get("ram_total_gb", 0),
                "cpu_cores": c.get("cpu_cores", 0),
                "is_self": bool(c.get("is_self", False)),
                "mounted_packages": c.get("mounted_packages", []),
            }
            for c in scored
        ],
        "elected_at": datetime.now(timezone.utc).isoformat(),
    }


class CollabJobStore:
    """Persistent SQLite storage for collaborative jelMesh jobs (hosted on Leader + receipts on Peers)."""

    def __init__(self, db_path: Path = CLUSTER_DIR / "collab_jobs.db") -> None:
        ensure_directories()
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS collab_jobs (
                    job_id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    status TEXT NOT NULL,
                    role TEXT NOT NULL,
                    leader_node_id TEXT NOT NULL,
                    leader_name TEXT NOT NULL,
                    leader_endpoint TEXT NOT NULL,
                    election_json TEXT NOT NULL,
                    tasks_json TEXT NOT NULL,
                    verification_json TEXT NOT NULL,
                    final_output TEXT NOT NULL,
                    output_sha256 TEXT NOT NULL,
                    is_cached_full INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def upsert_job(self, record: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        final_out = str(record.get("final_output") or "")
        out_sha = str(record.get("output_sha256") or hashlib.sha256(final_out.encode("utf-8")).hexdigest())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO collab_jobs (
                    job_id, prompt, status, role, leader_node_id, leader_name, leader_endpoint,
                    election_json, tasks_json, verification_json, final_output, output_sha256,
                    is_cached_full, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    election_json=excluded.election_json,
                    tasks_json=excluded.tasks_json,
                    verification_json=excluded.verification_json,
                    final_output=excluded.final_output,
                    output_sha256=excluded.output_sha256,
                    is_cached_full=excluded.is_cached_full,
                    updated_at=excluded.updated_at
                """,
                (
                    str(record["job_id"]),
                    str(record.get("prompt", "")),
                    str(record.get("status", "running")),
                    str(record.get("role", "leader")),
                    str(record.get("leader_node_id", "")),
                    str(record.get("leader_name", "")),
                    str(record.get("leader_endpoint", "")),
                    json.dumps(record.get("election") or {}),
                    json.dumps(record.get("tasks") or []),
                    json.dumps(record.get("verification") or {}),
                    final_out,
                    out_sha,
                    1 if record.get("is_cached_full", True) else 0,
                    str(record.get("created_at") or now),
                    now,
                ),
            )
            conn.commit()
        return self.get_job(str(record["job_id"])) or record

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "prompt": row["prompt"],
            "status": row["status"],
            "role": row["role"],
            "leader_node_id": row["leader_node_id"],
            "leader_name": row["leader_name"],
            "leader_endpoint": row["leader_endpoint"],
            "election": json.loads(row["election_json"] or "{}"),
            "tasks": json.loads(row["tasks_json"] or "[]"),
            "verification": json.loads(row["verification_json"] or "{}"),
            "final_output": row["final_output"],
            "output_sha256": row["output_sha256"],
            "is_cached_full": bool(row["is_cached_full"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM collab_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM collab_jobs ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def delete_job(self, job_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM collab_jobs WHERE job_id = ?", (job_id,))
            conn.commit()
            return cur.rowcount > 0


class MeshCollabCoordinator:
    """Coordinates Leader Election, Subtask Decomposition, Delegation, Verification & Shared Storage."""

    def __init__(self, core: Any, db_path: Path | None = None) -> None:
        self.core = core
        self.store = CollabJobStore(db_path=db_path or (CLUSTER_DIR / "collab_jobs.db"))
        self._lock = threading.RLock()
        self._engine_boot_lock = threading.Lock()
        self._active_jobs = 0
        self._live_state: dict[str, Any] = {"active_job_id": "", "node_states": {}}
        self._live_job: dict[str, Any] | None = None
        self._last_completed_job_id: str = ""
        self._live_listeners: dict[str, Callable[[dict[str, Any]], None]] = {}
        self._peer_liveness: dict[str, dict[str, Any]] = {}
        self._cancelled_jobs: set[str] = set()
        self._node_drop_waiters: dict[str, dict[str, Any]] = {}
        self._active_participants: list[dict[str, Any]] = []
        self._project_queue: list[dict[str, Any]] = []
        self._queue_worker_active: bool = False

    def enqueue_project(
        self,
        prompt: str,
        *,
        requester_name: str = "",
        selected_peer_ids: list[str] | None = None,
        output_format: str = "auto",
        target_node_id: str = "",
        use_rpc_pool: bool = False,
        auto_run: bool = True,
    ) -> dict[str, Any]:
        """Add a multi-user mesh project to the FIFO queue and start the background dispatcher if idle."""
        p = (prompt or "").strip()
        if not p:
            raise ValueError("Project prompt cannot be empty.")
        cfg = self.core.config.get() if (self.core and getattr(self.core, "config", None)) else {}
        req_name = (requester_name or "").strip() or str(cfg.get("cluster", {}).get("node_name") or getattr(getattr(self.core, "identity", None), "node_id", "local"))
        item: dict[str, Any] = {
            "queue_id": f"q-{uuid.uuid4().hex[:10]}",
            "prompt": p,
            "requester_name": req_name,
            "selected_peer_ids": list(selected_peer_ids) if selected_peer_ids else None,
            "output_format": output_format or "auto",
            "target_node_id": target_node_id or "",
            "use_rpc_pool": bool(use_rpc_pool),
            "status": "queued",
            "job_id": "",
            "error": "",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "started_at": "",
            "finished_at": "",
        }
        with self._lock:
            self._project_queue.append(item)
            # Keep completed/cancelled history bounded to last 30 items
            if len(self._project_queue) > 40:
                active_or_q = [x for x in self._project_queue if x["status"] in ("running", "queued")]
                done = [x for x in self._project_queue if x["status"] not in ("running", "queued")][-20:]
                self._project_queue = done + active_or_q
            pos = sum(1 for x in self._project_queue if x["status"] in ("running", "queued"))
            should_start = auto_run and not self._queue_worker_active
            if should_start:
                self._queue_worker_active = True

        if should_start:
            threading.Thread(target=self._run_queue_worker, daemon=True, name="jelmesh-project-queue").start()

        out = dict(item)
        out["position"] = pos
        return out

    def list_queue(self) -> list[dict[str, Any]]:
        """Return ordered Mesh Project Queue items with live 1-based positions for pending/running entries."""
        with self._lock:
            running = [dict(x) for x in self._project_queue if x["status"] == "running"]
            queued = [dict(x) for x in self._project_queue if x["status"] == "queued"]
            finished = [dict(x) for x in self._project_queue if x["status"] not in ("running", "queued")][-8:]
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(running + queued, 1):
            item["position"] = idx
            out.append(item)
        for item in reversed(finished):
            item["position"] = 0
            out.append(item)
        return out

    def cancel_queued_project(self, queue_id: str) -> dict[str, Any]:
        """Remove a queued project before it starts, or cancel it if it is currently running."""
        qid = (queue_id or "").strip()
        target_job_id = ""
        with self._lock:
            target = next((x for x in self._project_queue if x["queue_id"] == qid), None)
            if not target:
                raise KeyError(f"Queued project '{qid}' not found.")
            if target["status"] == "queued":
                target["status"] = "cancelled"
                target["finished_at"] = datetime.now(timezone.utc).isoformat()
                return dict(target)
            if target["status"] == "running":
                target["status"] = "cancelled"
                target["finished_at"] = datetime.now(timezone.utc).isoformat()
                target_job_id = str(target.get("job_id") or "")
        if target_job_id:
            try:
                self.cancel_job(target_job_id, propagate=True)
            except Exception:
                pass
        return {"queue_id": qid, "status": "cancelled", "job_id": target_job_id}

    def _run_queue_worker(self) -> None:
        """FIFO background worker executing queued mesh projects one at a time."""
        while True:
            with self._lock:
                nxt = next((x for x in self._project_queue if x["status"] == "queued"), None)
                if nxt is None:
                    self._queue_worker_active = False
                    return
                nxt["status"] = "running"
                nxt["started_at"] = datetime.now(timezone.utc).isoformat()
                snap = dict(nxt)

            try:
                res = self.run_collaborative_prompt(
                    snap["prompt"],
                    selected_peer_ids=snap.get("selected_peer_ids"),
                    output_format=snap.get("output_format") or "auto",
                    target_node_id=snap.get("target_node_id") or "",
                    use_rpc_pool=bool(snap.get("use_rpc_pool", False)),
                )
                with self._lock:
                    if nxt["status"] == "running":
                        nxt["status"] = "completed"
                    nxt["job_id"] = str((res or {}).get("job_id") or "")
                    nxt["finished_at"] = datetime.now(timezone.utc).isoformat()
            except MeshCancelledError:
                with self._lock:
                    nxt["status"] = "cancelled"
                    nxt["finished_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with self._lock:
                    nxt["status"] = "error"
                    nxt["error"] = str(exc)[:300]
                    nxt["finished_at"] = datetime.now(timezone.utc).isoformat()

    def is_job_cancelled(self, job_id: str) -> bool:
        if not job_id:
            return False
        with self._lock:
            return job_id in self._cancelled_jobs

    def _mark_peer_liveness(
        self,
        node_id: str,
        *,
        online: bool,
        collab_ready: bool,
        reason: str,
        latency_ms: float | None = None,
        compute_score: float | None = None,
        gpu_label: str = "",
        active_model: str = "",
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            prev = dict(self._peer_liveness.get(node_id) or {})
            entry: dict[str, Any] = {
                **prev,
                "node_id": node_id,
                "online": bool(online),
                "latency_ms": latency_ms if online else None,
                "collab_ready": bool(online and collab_ready),
                "collab_reason": reason,
                "checked_at": now_iso,
            }
            if compute_score is not None:
                entry["compute_score"] = float(compute_score)
            if gpu_label:
                entry["gpu_label"] = gpu_label
            if active_model:
                entry["active_model"] = active_model
            self._peer_liveness[node_id] = entry

    def cancel_job(self, job_id: str = "", propagate: bool = True) -> dict[str, Any]:
        """Cancel an active collaborative mesh project locally and propagate to the Leader/Workers."""
        with self._lock:
            target_id = (job_id or self._live_state.get("active_job_id") or (self._live_job or {}).get("job_id") or "").strip()
            if not target_id:
                return {"cancelled": False, "job_id": "", "message": "No active collaborative project to cancel."}
            self._cancelled_jobs.add(target_id)
            waiter = self._node_drop_waiters.get(target_id)
            if waiter:
                waiter["decision"] = {"action": "cancel", "fallback_model": ""}
                waiter["event"].set()
            live_snap = dict(self._live_job) if self._live_job else {}
            parts_copy = list(self._active_participants)
            self._live_state["active_job_id"] = ""
            self._live_state["node_states"] = {}
            self._live_job = None

        # Update stored job record if it exists and is still running
        existing = self.store.get_job(target_id)
        if existing and existing.get("status") in ("running", "planned", "pending"):
            self.store.upsert_job({
                **existing,
                "status": "cancelled",
                "final_output": existing.get("final_output") or "*(Cancelled by user)*",
            })

        # Propagate cancel to remote Leader if another node was orchestrating this job
        leader_id = str(live_snap.get("leader_node_id") or (existing or {}).get("leader_node_id") or "")
        if propagate and leader_id and leader_id != self.core.identity.node_id:
            peer_ep = next((p.get("endpoint", "") for p in self.core.mesh.list_peers() if p.get("node_id") == leader_id), "")
            if peer_ep:
                try:
                    self._post_signed(peer_ep, "/api/v1/cluster/collab/cancel", {"job_id": target_id}, timeout=3.0)
                except Exception:
                    pass

        # Broadcast cancelled state to participating nodes so their UIs clear immediately
        cancel_snap = {
            "job_id": target_id,
            "prompt": str(live_snap.get("prompt") or (existing or {}).get("prompt") or "")[:260],
            "stage": "cancelled",
            "pct": 0,
            "message": "Project cancelled by user.",
            "leader_node_id": leader_id or self.core.identity.node_id,
            "leader_name": str(live_snap.get("leader_name") or (existing or {}).get("leader_name") or ""),
            "election": live_snap.get("election") or {},
            "tasks": live_snap.get("tasks") or [],
        }
        if parts_copy:
            self._broadcast_live_update(parts_copy, cancel_snap)

        # Notify any local SSE listener immediately
        with self._lock:
            listener = self._live_listeners.get(target_id)
        if listener is not None:
            try:
                listener(cancel_snap)
            except Exception:
                pass
        return {"cancelled": True, "job_id": target_id, "message": "Collaborative project cancelled."}

    def handle_remote_cancel(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Peer endpoint: cancel an active job orchestrated by THIS node when requested by a trusted participant."""
        self._verify_peer_request(payload, require_delegation=False)
        jid = str(payload.get("job_id") or "").strip()
        return self.cancel_job(jid, propagate=False)

    def get_live_node_states(self) -> dict[str, Any]:
        with self._lock:
            return {
                "self_node_id": self.core.identity.node_id,
                "active_job_id": self._live_state.get("active_job_id", ""),
                "active_jobs": self._active_jobs,
                "node_states": dict(self._live_state.get("node_states", {})),
                "live_job": dict(self._live_job) if self._live_job else None,
                "last_completed_job_id": self._last_completed_job_id,
                "peer_liveness": dict(self._peer_liveness),
            }

    def _broadcast_live_update(
        self,
        participants: list[dict[str, Any]],
        live_snapshot: dict[str, Any],
    ) -> None:
        """Fire-and-forget signed real-time status broadcast so ALL participating nodes see live Beehive progress."""
        peer_ep_map = {p["node_id"]: p.get("endpoint", "") for p in self.core.mesh.list_peers() if p.get("endpoint")}
        with self._lock:
            node_states_copy = dict(self._live_state.get("node_states", {}))
        payload = {
            **live_snapshot,
            "node_states": node_states_copy,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        def _send_one(ep: str) -> None:
            try:
                self._post_signed(ep, "/api/v1/cluster/collab/live-update", payload, timeout=2.0)
            except Exception:
                pass

        for p in participants:
            pid = p.get("node_id", "")
            if not pid or pid == self.core.identity.node_id:
                continue
            ep = peer_ep_map.get(pid) or p.get("endpoint", "")
            if ep:
                threading.Thread(target=_send_one, args=(ep,), daemon=True).start()

    def handle_live_update(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Peer endpoint: receive real-time Beehive task/status snapshot pushed by the active Leader."""
        self._verify_peer_request(payload, require_delegation=False)
        job_id = str(payload.get("job_id", "")).strip()
        stage = str(payload.get("stage", "running")).strip()
        snapshot = {
            "job_id": job_id,
            "prompt": str(payload.get("prompt", ""))[:260],
            "stage": stage,
            "pct": int(payload.get("pct", 0)),
            "message": str(payload.get("message", "")),
            "leader_node_id": str(payload.get("leader_node_id", "")),
            "leader_name": str(payload.get("leader_name", "")),
            "election": payload.get("election") or {},
            "tasks": payload.get("tasks") or [],
            "updated_at": str(payload.get("updated_at") or datetime.now(timezone.utc).isoformat()),
        }
        listener: Callable[[dict[str, Any]], None] | None = None
        with self._lock:
            if isinstance(payload.get("node_states"), dict):
                self._live_state["node_states"] = dict(payload["node_states"])
            if stage in ("completed", "failed", "cancelled"):
                self._live_state["active_job_id"] = ""
                self._live_job = None
                if job_id and stage == "completed":
                    self._last_completed_job_id = job_id
            else:
                self._live_state["active_job_id"] = job_id
                self._live_job = snapshot
            listener = self._live_listeners.get(job_id)

        if listener is not None:
            try:
                listener(snapshot)
            except Exception:
                pass
        return {"ok": True, "job_id": job_id, "stage": stage}

    def _set_node_state(self, node_id: str, status: str, task_label: str = "", is_leader: bool = False) -> None:
        with self._lock:
            self._live_state.setdefault("node_states", {})[node_id] = {
                "status": status,
                "task": task_label,
                "is_leader": is_leader,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }

    def my_endpoint(self) -> str:
        cfg = self.core.config.get()
        app_cfg = cfg.get("app", {})
        port = int(getattr(self.core, "_bound_port", 0) or app_cfg.get("port", 8420))
        listen_lan = bool(cfg.get("cluster", {}).get("listen_lan", False))
        if listen_lan:
            lan_ip, _ = detect_lan_ipv4()
            if lan_ip:
                return f"http://{lan_ip}:{port}"
        host = app_cfg.get("host", "127.0.0.1")
        if host in ("0.0.0.0", ""):
            lan_ip, _ = detect_lan_ipv4()
            host = lan_ip or "127.0.0.1"
        return f"http://{host}:{port}"

    def build_self_candidate(self) -> dict[str, Any]:
        cfg = self.core.config.get()
        prof = compute_node_power_profile(self.core, active_jobs=self._active_jobs)
        mounted = self.core.kpkg.advertise_shareable_packages() if getattr(self.core, "kpkg", None) else []
        return {
            "node_id": self.core.identity.node_id,
            "node_name": cfg.get("cluster", {}).get("node_name", "jelSI-Local-Node"),
            "endpoint": self.my_endpoint(),
            "is_self": True,
            "mounted_packages": mounted,
            **prof,
        }

    def _post_signed(self, endpoint: str, path: str, payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        body = dict(payload)
        body["requester_id"] = self.core.identity.node_id
        body["ts"] = datetime.now(timezone.utc).isoformat()
        canon = json.dumps(body, sort_keys=True).encode("utf-8")
        body.update(self.core.identity.sign_hybrid(canon))
        # Route transparently through the Single Opaque PQC Tunnel (/api/v1/cluster/pqc) when peer has ML-KEM-768 key!
        peer = self.core.mesh.find_peer_by_endpoint(endpoint) if hasattr(self.core.mesh, "find_peer_by_endpoint") else None
        if peer and peer.get("mlkem768_public_key_b64") and hasattr(self.core.mesh, "post_peer_json"):
            return self.core.mesh.post_peer_json(peer, path, body, timeout=timeout, opener=_LOCAL_OPENER)
        req = urllib.request.Request(
            f"{endpoint.rstrip('/')}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _verify_peer_request(self, payload: dict[str, Any], require_delegation: bool = True) -> dict[str, Any]:
        cfg = self.core.config.get()
        cluster_cfg = cfg.get("cluster", {})
        requester_id = str(payload.get("requester_id", "")).strip()
        peer = None
        for p in self.core.mesh.list_peers():
            if p.get("node_id") == requester_id:
                peer = p
                break
        if not peer or peer.get("trust") != "trusted":
            raise PermissionError(f"Requester '{requester_id}' is not a trusted peer on this node.")
        if require_delegation:
            if not cluster_cfg.get("allow_peer_queries", False):
                raise PermissionError("This jelSI node has Peer Queries / Collaborative Delegation disabled.")
            if not peer.get("acl", {}).get("allow_delegation", False):
                raise PermissionError(f"Per-peer ACL denies delegation for '{peer.get('node_name')}'.")
        if cluster_cfg.get("require_signed_requests", True):
            sig = str(payload.get("signature_b64", ""))
            pqc_sig = str(payload.get("pqc_signature_b64", ""))
            pub = str(peer.get("public_key_b64", ""))
            mldsa_pub = str(peer.get("mldsa65_public_key_b64", ""))
            unsigned = {k: v for k, v in payload.items() if k not in ("signature_b64", "pqc_signature_b64")}
            if not (
                sig
                and pub
                and NodeIdentity.verify_hybrid(
                    pub,
                    json.dumps(unsigned, sort_keys=True).encode("utf-8"),
                    sig,
                    mldsa65_public_key_b64=mldsa_pub,
                    pqc_signature_b64=pqc_sig,
                )
            ):
                raise PermissionError("Invalid Hybrid Ed25519 + NIST ML-DSA-65 signature on collaborative mesh request.")
        return peer

    def probe_all_peers_liveness(self, timeout: float = 2.5) -> dict[str, dict[str, Any]]:
        """Actively ping every registered peer to verify online status, latency, live compute score & mutual trust."""
        cfg = self.core.config.get()
        inet_enabled = bool(cfg.get("internet", {}).get("enabled", False))
        peers = self.core.mesh.list_peers()
        results: dict[str, dict[str, Any]] = {}
        now_iso = datetime.now(timezone.utc).isoformat()

        def _check_one(p: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            pid = p["node_id"]
            ep = str(p.get("endpoint") or "").rstrip("/")
            is_trusted = p.get("trust") == "trusted"
            allow_del = bool(p.get("acl", {}).get("allow_delegation", False))
            base_info: dict[str, Any] = {
                "node_id": pid,
                "online": False,
                "latency_ms": None,
                "collab_ready": False,
                "collab_reason": "Offline / unreachable",
                "checked_at": now_iso,
            }
            if not ep:
                base_info["collab_reason"] = "No endpoint configured"
                return pid, base_info
            if not p.get("is_local", True) and not inet_enabled:
                base_info["collab_reason"] = "Offline Mode active (non-LAN peer)"
                return pid, base_info

            # Step 1: Unauthenticated manifest liveness ping (checks reachability + live compute score!)
            try:
                t0 = time.perf_counter()
                req = urllib.request.Request(f"{ep}/api/v1/cluster/manifest", method="GET")
                with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
                    manifest = json.loads(resp.read().decode("utf-8"))
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                base_info["online"] = True
                base_info["latency_ms"] = lat_ms
                prof = manifest.get("compute_profile") or {}
                base_info["compute_score"] = float(prof.get("compute_score", 0.0))
                base_info["gpu_label"] = prof.get("gpu_label", "")
                base_info["active_model"] = manifest.get("active_model") or prof.get("active_model", "")
                self.core.mesh.refresh_peer_telemetry(
                    pid,
                    node_name=str(manifest.get("node_name") or ""),
                    node_card={
                        "active_model": manifest.get("active_model", ""),
                        "availability_schedule": manifest.get("availability_schedule", ""),
                        "mounted_packages": manifest.get("mounted_packages", []),
                        "compute_profile": prof,
                        "capabilities": manifest.get("capabilities", {}),
                    },
                )
            except Exception as exc:
                base_info["collab_reason"] = f"Offline ({type(exc).__name__})"
                return pid, base_info

            if not is_trusted:
                base_info["collab_reason"] = "Mark this peer as Trusted locally to collaborate"
                return pid, base_info
            if not allow_del:
                base_info["collab_reason"] = "Enable 'Allow Mesh Team Tasks' in NodeMap inspector"
                return pid, base_info

            # Step 2: Signed collab probe verifying mutual trust + remote delegation readiness!
            try:
                res = self._post_signed(ep, "/api/v1/cluster/collab/probe", {}, timeout=timeout)
                prof = res.get("compute_profile") or {}
                base_info["compute_score"] = float(prof.get("compute_score", base_info.get("compute_score", 0.0)))
                remote_del_ok = bool(res.get("remote_delegation_ready", True))
                if remote_del_ok:
                    base_info["collab_ready"] = True
                    base_info["collab_reason"] = "Ready for Collaboration"
                else:
                    base_info["collab_ready"] = False
                    base_info["collab_reason"] = str(res.get("remote_reason") or "Enable sharing / delegation on remote device")
            except urllib.error.HTTPError as he:
                body = he.read().decode("utf-8", errors="ignore")
                try:
                    err_msg = json.loads(body).get("error", body)
                except Exception:
                    err_msg = body
                base_info["collab_ready"] = False
                if he.code == 403:
                    base_info["collab_reason"] = f"Remote rejected (403): {err_msg[:90]}"
                else:
                    base_info["collab_reason"] = f"Probe error (HTTP {he.code})"
            except Exception as exc:
                base_info["collab_ready"] = False
                base_info["collab_reason"] = f"Probe failed: {exc}"
            return pid, base_info

        if peers:
            with ThreadPoolExecutor(max_workers=min(8, len(peers))) as pool:
                for pid, info in pool.map(_check_one, peers):
                    results[pid] = info

        with self._lock:
            self._peer_liveness = dict(results)
        return results

    def get_mesh_model_recommendation(
        self,
        include_peer_ids: list[str] | None = None,
        prefer_model: str = "",
    ) -> dict[str, Any]:
        """Compute best-fit & lower-tier model recommendations across total online mesh hardware."""
        cands, skipped = self.probe_participants_detailed(include_peer_ids=include_peer_ids, timeout=2.0)
        local_models: list[str] = []
        if getattr(self.core, "models", None) and getattr(self.core, "storage", None):
            try:
                local_models = [m["filename"] for m in self.core.models.list_local_gguf(extra_dirs=self.core.storage.get_active_model_dirs())]
            except Exception:
                local_models = []
        rec = recommend_mesh_models(cands, local_installed_models=local_models, prefer_model=prefer_model)
        rec["online_participants"] = [
            {
                "node_id": p["node_id"],
                "node_name": p["node_name"],
                "compute_score": p.get("compute_score", 0.0),
                "ram_budget_gb": p.get("compute_profile", {}).get("ram_budget_gb", p.get("compute_profile", {}).get("ram_total_gb", 8.0)),
                "active_model": p.get("compute_profile", {}).get("active_model", ""),
                "specialties": p.get("compute_profile", {}).get("specialties", ["general"]),
            }
            for p in cands
        ]
        rec["skipped_peers"] = skipped
        rec["rpc_endpoints"] = build_rpc_endpoint_list(cands, self.core.identity.node_id)
        return rec

    def resolve_node_drop(
        self,
        job_id: str,
        *,
        action: str = "continue",
        fallback_model: str = "",
    ) -> dict[str, Any]:
        """Resolve an active mid-project node-drop pause: either continue with chosen lower-tier model OR pause until reconnect."""
        clean_act = str(action or "continue").strip().lower()
        if clean_act not in ("continue", "pause"):
            raise ValueError("action must be 'continue' or 'pause'")
        with self._lock:
            waiter = self._node_drop_waiters.get(job_id)
            if not waiter:
                return {"resolved": False, "job_id": job_id, "reason": "No active node-drop prompt for this job."}
            waiter["decision"] = {"action": clean_act, "fallback_model": str(fallback_model or "").strip()}
            waiter["event"].set()
        return {"resolved": True, "job_id": job_id, "action": clean_act, "fallback_model": fallback_model}

    def resume_paused_job(
        self,
        job_id: str,
        *,
        fallback_model: str = "",
        force_continue: bool = False,
        on_progress: Callable[[str, int, str, dict[str, Any] | None], None] | None = None,
    ) -> dict[str, Any]:
        """Resume a job paused after a node drop — either with reconnected nodes or with a chosen lower-tier model."""
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError(f"Job '{job_id}' not found.")
        if job.get("status") != "paused":
            return job
        ver = dict(job.get("verification") or {})
        dropped_ids = {str(d.get("node_id")) for d in (ver.get("dropped_nodes") or []) if d.get("node_id")}
        cands, _skipped = self.probe_participants_detailed(timeout=2.5)
        online_ids = {p["node_id"] for p in cands}
        reconnected = dropped_ids.issubset(online_ids) if dropped_ids else True
        if not reconnected and not force_continue:
            missing_names = [str(d.get("node_name") or d.get("node_id")) for d in (ver.get("dropped_nodes") or []) if d.get("node_id") not in online_ids]
            return {
                **job,
                "still_waiting_for": missing_names,
                "reconnected": False,
            }
        return self.run_collaborative_prompt(
            str(job.get("prompt") or ""),
            target_output_node_id=str(ver.get("target_output_node_id") or ""),
            selected_model=fallback_model if not reconnected else str(ver.get("selected_model") or ""),
            on_progress=on_progress,
        )

    def probe_participants(
        self,
        include_peer_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Collect fresh compute profiles from self + all reachable trusted delegatable peers."""
        cands, skipped = self.probe_participants_detailed(include_peer_ids=include_peer_ids)
        self._last_skipped_peers = skipped
        return cands

    def probe_participants_detailed(
        self,
        include_peer_ids: list[str] | None = None,
        timeout: float = 2.5,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (verified_online_candidates, skipped_peers_with_reasons).

        ALWAYS executes a fresh live reachability + readiness probe per peer right before election.
        Offline, unreachable, unready, or mismatched peers are NEVER included in candidates and
        immediately update live `_peer_liveness` state so UI & NodeMap reflect reality.
        """
        cfg = self.core.config.get()
        inet_enabled = bool(cfg.get("internet", {}).get("enabled", False))
        self_id = self.core.identity.node_id
        candidates = [self.build_self_candidate()]
        skipped: list[dict[str, Any]] = []

        all_peers = self.core.mesh.list_peers()
        to_probe: list[dict[str, Any]] = []
        for p in all_peers:
            pid = str(p.get("node_id") or "")
            if not pid or pid == self_id:
                continue
            if include_peer_ids and pid not in include_peer_ids:
                continue
            disp = p.get("display_name") or p.get("nickname") or p.get("node_name") or pid
            if p.get("trust") != "trusted":
                self._mark_peer_liveness(pid, online=False, collab_ready=False, reason="Not marked Trusted locally")
                skipped.append({"node_id": pid, "node_name": disp, "reason": "Not marked Trusted locally"})
                continue
            if not p.get("acl", {}).get("allow_delegation", False):
                self._mark_peer_liveness(pid, online=False, collab_ready=False, reason="'Allow Mesh Team Tasks' is OFF locally")
                skipped.append({"node_id": pid, "node_name": disp, "reason": "'Allow Mesh Team Tasks' is OFF locally"})
                continue
            if not str(p.get("endpoint") or "").strip():
                self._mark_peer_liveness(pid, online=False, collab_ready=False, reason="No endpoint configured")
                skipped.append({"node_id": pid, "node_name": disp, "reason": "No endpoint configured"})
                continue
            if not p.get("is_local", True) and not inet_enabled:
                self._mark_peer_liveness(pid, online=False, collab_ready=False, reason="Offline Mode blocks non-LAN peer")
                skipped.append({"node_id": pid, "node_name": disp, "reason": "Offline Mode blocks non-LAN peer"})
                continue
            to_probe.append(p)

        def _probe_one(p: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            pid = p["node_id"]
            disp = p.get("display_name") or p.get("nickname") or p.get("node_name") or pid
            ep = str(p.get("endpoint") or "").rstrip("/")
            try:
                t0 = time.perf_counter()
                res = self._post_signed(ep, "/api/v1/cluster/collab/probe", {}, timeout=timeout)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                # Verify responding node identity matches expected peer (guards against DHCP IP reuse / self-loop)
                resp_nid = str(res.get("node_id") or "").strip()
                if resp_nid and resp_nid != pid:
                    reason = f"Node ID mismatch at {ep} (expected {pid[:10]}, got {resp_nid[:10]})"
                    self._mark_peer_liveness(pid, online=False, collab_ready=False, reason=reason)
                    return None, {"node_id": pid, "node_name": disp, "reason": reason}

                # Strictly require remote peer to confirm BOTH availability AND delegation readiness!
                if res.get("available") is False or res.get("remote_delegation_ready") is not True:
                    reason = str(res.get("remote_reason") or "Remote device is unavailable or has mesh collaboration disabled")
                    self._mark_peer_liveness(pid, online=True, collab_ready=False, reason=reason, latency_ms=latency_ms)
                    return None, {"node_id": pid, "node_name": disp, "reason": reason}

                prof = res.get("compute_profile") or {}
                remote_shared_name = str(res.get("node_name") or p.get("node_name") or pid)
                local_nick = str(p.get("nickname") or "").strip()
                score = float(prof.get("compute_score", 100.0))
                self._mark_peer_liveness(
                    pid,
                    online=True,
                    collab_ready=True,
                    reason="Ready for Collaboration",
                    latency_ms=latency_ms,
                    compute_score=score,
                    gpu_label=str(prof.get("gpu_label", "")),
                    active_model=str(prof.get("active_model", "")),
                )
                self.core.mesh.refresh_peer_telemetry(
                    pid,
                    node_name=remote_shared_name,
                    node_card={
                        "active_model": prof.get("active_model", ""),
                        "mounted_packages": res.get("mounted_packages", []),
                        "compute_profile": prof,
                    },
                )
                return {
                    "node_id": pid,
                    "node_name": local_nick or remote_shared_name,
                    "shared_name": remote_shared_name,
                    "endpoint": ep,
                    "is_self": False,
                    "online": True,
                    "latency_ms": latency_ms,
                    "mounted_packages": res.get("mounted_packages") or p.get("node_card", {}).get("mounted_packages", []),
                    "compute_score": score,
                    "gpu_label": prof.get("gpu_label", "CPU"),
                    "vram_gb": prof.get("vram_gb", 0.0),
                    "ram_total_gb": prof.get("ram_total_gb", 8.0),
                    "ram_available_gb": prof.get("ram_available_gb", 4.0),
                    "cpu_cores": prof.get("cpu_cores", 4),
                    "active_model": prof.get("active_model", ""),
                    "engine_running": bool(prof.get("engine_running", False)),
                }, None
            except urllib.error.HTTPError as he:
                body = he.read().decode("utf-8", errors="ignore")
                try:
                    msg = json.loads(body).get("error", body)
                except Exception:
                    msg = body
                reason = f"Unavailable (HTTP {he.code}: {msg[:80]})"
                self._mark_peer_liveness(pid, online=(he.code == 403), collab_ready=False, reason=reason)
                return None, {"node_id": pid, "node_name": disp, "reason": reason}
            except Exception as exc:
                reason = f"Offline / unreachable ({type(exc).__name__})"
                self._mark_peer_liveness(pid, online=False, collab_ready=False, reason=reason)
                return None, {"node_id": pid, "node_name": disp, "reason": reason}

        if to_probe:
            with ThreadPoolExecutor(max_workers=min(8, len(to_probe))) as pool:
                for cand, skip in pool.map(_probe_one, to_probe):
                    if cand is not None:
                        candidates.append(cand)
                    elif skip is not None:
                        skipped.append(skip)
        return candidates, skipped

    def handle_probe(self, payload: dict[str, Any], client_host: str = "") -> dict[str, Any]:
        peer = self._verify_peer_request(payload, require_delegation=False)
        cfg = self.core.config.get()
        cluster_cfg = cfg.get("cluster", {})
        prof = compute_node_power_profile(self.core, active_jobs=self._active_jobs)
        mounted = self.core.kpkg.advertise_shareable_packages() if getattr(self.core, "kpkg", None) else []
        allow_queries = bool(cluster_cfg.get("allow_peer_queries", False))
        peer_del = bool(peer.get("acl", {}).get("allow_delegation", False))
        is_loopback = (not client_host) or client_host in ("127.0.0.1", "::1", "localhost")
        lan_enabled = is_loopback or bool(cluster_cfg.get("listen_lan", False))
        remote_ready = allow_queries and peer_del and lan_enabled
        reason = ""
        if not lan_enabled:
            reason = "LAN sharing ('Share on Wi-Fi / LAN') is turned OFF on this device"
        elif not allow_queries:
            reason = "Turn ON 'Allow Friends & Devices to Connect' on this remote device"
        elif not peer_del:
            reason = "Enable 'Allow Mesh Team Tasks' for you on this remote device"
        return {
            "node_id": self.core.identity.node_id,
            "node_name": cluster_cfg.get("node_name", "jelSI-Local-Node"),
            "available": remote_ready,
            "compute_profile": prof,
            "mounted_packages": mounted,
            "remote_delegation_ready": remote_ready,
            "remote_reason": reason,
            "ts": datetime.now(timezone.utc).isoformat(),
        }

    def decompose_prompt(self, prompt: str, participants: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Phase 1 (Mesh Planner): Leader establishes the full task list FIRST before assigning any node."""
        n_nodes = max(1, len(participants))
        n_tasks = max(2, min(6, n_nodes * 2 if n_nodes >= 2 else 3))
        app_intent = detect_app_build_intent(prompt)
        code_directive = (
            "\nIMPORTANT: The user asked to BUILD A REAL APPLICATION / UI / CODE SYSTEM. "
            "Each task MUST produce complete, runnable source code files tagged with filenames (e.g. ```html:index.html, ```python:engine.py, ```python:test_suite.py) — NOT high-level essays or synopses."
            if app_intent
            else ""
        )
        if getattr(self.core, "engine", None) and self.core.engine.is_running():
            try:
                model_l = (self.core.engine.status().get("active_model") or "").lower()
                is_qwen3 = "qwen3" in model_l or "qwen-3" in model_l
                plan_prompt = (
                    f"You are the Leader of a {n_nodes}-node collaborative jelMesh cluster.\n"
                    f"Step 1 — Establish a complete, balanced list of exactly {n_tasks} distinct, concrete subtasks "
                    "needed to thoroughly fulfill the user's request (do NOT assign them to nodes yet). "
                    "Each subtask should be roughly equal in scope and produce concrete deliverables (runnable code files, "
                    "formal technical analysis, worked examples, or automated tests) that you will compile into one finished output."
                    f"{code_directive}\n"
                    f"User request: {prompt[:1100]}\n"
                    'Return ONLY raw valid JSON: {"tasks": [{"title": "...", "instructions": "...", "domain_keywords": ["..."], "verification_hint": "..."}]}'
                    + ("\n/no_think" if is_qwen3 else "")
                )
                res = self.core.engine.chat_completion(
                    [
                        {"role": "system", "content": "You are jelMesh Leader Planner. Output strict JSON only."},
                        {"role": "user", "content": plan_prompt},
                    ],
                    temperature=0.25,
                    max_tokens=800,
                    response_format={"type": "json_object"},
                )
                obj = json.loads((res.get("content") or "").strip())
                raw_tasks = obj.get("tasks") if isinstance(obj, dict) else None
                if isinstance(raw_tasks, list) and len(raw_tasks) >= 2:
                    out = []
                    for i, t in enumerate(raw_tasks[:6]):
                        if isinstance(t, dict) and t.get("title"):
                            out.append({
                                "task_id": f"T{i + 1}",
                                "title": str(t["title"]).strip()[:90],
                                "instructions": str(t.get("instructions") or t["title"]).strip()[:800],
                                "domain_keywords": [str(k).lower() for k in (t.get("domain_keywords") or [])[:6]],
                                "verification_hint": str(t.get("verification_hint") or "Verify accuracy and completeness.")[:180],
                            })
                    if len(out) >= 2:
                        return out
            except Exception:
                pass

        # Deterministic multi-angle decomposition fallback (works 100% offline even with engine idle)
        angles = [
            ("Core Architecture & Foundations", f"Analyze the core concepts, architecture, and key facts needed to answer: {prompt}", ["architecture", "core"]),
            ("Implementation, Code & Concrete Details", f"Provide concrete implementation steps, quantitative examples, code, or formulas for: {prompt}", ["implementation", "code", "data"]),
            ("Verification, Edge Cases & Tradeoffs", f"Identify critical pitfalls, edge cases, tradeoffs, and runnable verification checks for: {prompt}", ["security", "testing", "risks"]),
            ("Integration Guide & Actionable Roadmap", f"Draft a concise integration guide, recommendation matrix, and clear next steps for: {prompt}", ["strategy", "roadmap"]),
            ("Performance, Scaling & Benchmarks", f"Analyze resource requirements, latency/throughput scaling, and measurable benchmarks for: {prompt}", ["performance", "scaling"]),
            ("Reference Summary & Practical Examples", f"Create worked examples and a clean reference cheat-sheet for: {prompt}", ["examples", "reference"]),
        ]
        return [
            {
                "task_id": f"T{i + 1}",
                "title": angles[i % len(angles)][0],
                "instructions": angles[i % len(angles)][1],
                "domain_keywords": angles[i % len(angles)][2],
                "verification_hint": "Verify factual clarity, concrete details, and direct relevance to the user prompt.",
            }
            for i in range(n_tasks)
        ]

    def assign_tasks(
        self,
        tasks: list[dict[str, Any]],
        participants: list[dict[str, Any]],
        leader_node_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Phase 2 (Beehive Assignment): Allocate fair compute-proportional quotas first (Leader always pulls its
        fair share or more, never offloading the bulk to weaker nodes), then match tasks by .kpkg domain fit."""
        if not participants:
            raise ValueError("Cannot assign tasks with zero participating nodes.")

        l_id = leader_node_id or self.core.identity.node_id
        # Sort nodes strongest-first (Leader breaks exact score ties)
        ordered = sorted(
            participants,
            key=lambda p: (float(p.get("compute_score", 100.0)), 1 if p["node_id"] == l_id else 0),
            reverse=True,
        )
        n_tasks = len(tasks)
        n_nodes = len(ordered)

        # 1. Compute fair per-node quotas via D'Hondt highest-averages apportionment
        quotas: dict[str, int] = {p["node_id"]: 0 for p in ordered}
        # Guarantee every active bee gets at least 1 task when tasks >= nodes
        if n_tasks >= n_nodes:
            for p in ordered:
                quotas[p["node_id"]] = 1
            remaining = n_tasks - n_nodes
        else:
            remaining = n_tasks

        for _ in range(remaining):
            best_p = max(
                ordered,
                key=lambda p: (
                    float(p.get("compute_score", 100.0)) / float(quotas[p["node_id"]] + 1),
                    1 if p["node_id"] == l_id else 0,
                ),
            )
            quotas[best_p["node_id"]] += 1

        # Guarantee Leader never gets fewer tasks than a weaker peer
        if l_id in quotas and n_nodes > 1:
            leader_score = next((float(p.get("compute_score", 0.0)) for p in ordered if p["node_id"] == l_id), 0.0)
            for p in ordered:
                pid = p["node_id"]
                if pid != l_id and float(p.get("compute_score", 0.0)) <= leader_score and quotas[l_id] < quotas[pid]:
                    quotas[l_id] += 1
                    quotas[pid] -= 1

        # 2. Match each task to the best node with remaining quota (by .kpkg domain fit + compute score)
        assigned: list[dict[str, Any]] = []
        used: dict[str, int] = {p["node_id"]: 0 for p in ordered}
        pkg_kws_by_node: dict[str, set[str]] = {}
        for p in ordered:
            kws_p: set[str] = set()
            for pkg in (p.get("mounted_packages") or []):
                kws_p.update(str(k).lower() for k in pkg.get("trigger_keywords", []))
                if pkg.get("domain"):
                    kws_p.add(str(pkg["domain"]).lower())
            pkg_kws_by_node[p["node_id"]] = kws_p

        for task in tasks:
            kws = set(task.get("domain_keywords") or [])
            want_spec = classify_subtask_specialty(str(task.get("title", "")), str(task.get("instructions", "")))
            eligible = [p for p in ordered if used[p["node_id"]] < quotas[p["node_id"]]]
            if not eligible:
                eligible = ordered
            best_node = max(
                eligible,
                key=lambda p: (
                    1 if want_spec in (p.get("compute_profile", {}).get("specialties") or classify_model_specialties(p.get("active_model", ""))) else 0,
                    len(kws & pkg_kws_by_node[p["node_id"]]),
                    quotas[p["node_id"]] - used[p["node_id"]],
                    float(p.get("compute_score", 100.0)),
                    1 if p["node_id"] == l_id else 0,
                ),
            )
            used[best_node["node_id"]] += 1
            assigned.append({
                **task,
                "specialty": want_spec,
                "assigned_node_id": best_node["node_id"],
                "assigned_node_name": best_node.get("node_name", best_node["node_id"]),
                "assigned_endpoint": best_node.get("endpoint", ""),
                "assigned_is_self": bool(best_node["node_id"] == self.core.identity.node_id),
                "status": "pending",
                "output": "",
                "verified": False,
                "error": "",
                "latency_ms": 0.0,
            })
        return assigned

    def _run_local_subtask(self, instructions: str, allowed_kpkg_ids: list[str] | None = None) -> str:
        """Execute a subtask locally using active GGUF engine (via _run_llm_turn) or jelNet-v2 fallback."""
        enriched = (
            "You are a collaborating jelSI worker node completing one assigned subtask of a larger project.\n"
            "Produce COMPLETE, CONCRETE, SUBSTANTIVE content right now — include real code, real technical "
            "explanations, real math/examples, or full prose as appropriate. "
            "Do NOT write shallow placeholders or summaries saying what could be written.\n\n"
            f"Assigned Subtask:\n{instructions}"
        )
        try:
            eng = getattr(self.core, "engine", None)
            if eng and not eng.is_running() and getattr(self.core, "config", None):
                active_gguf = str(self.core.config.section("model").get("active_gguf", "") or "").strip()
                if active_gguf and hasattr(self.core, "resolve_active_model_path"):
                    with self._engine_boot_lock:
                        if not eng.is_running():
                            mpath = self.core.resolve_active_model_path(active_gguf)
                            if mpath and mpath.exists() and eng.find_binary():
                                try:
                                    self.core.start_configured_engine()
                                except Exception:
                                    pass
            backend = "llama_cpp" if (eng and eng.is_running()) else "micro_llm"
            res = self.core._run_llm_turn(
                user_prompt=enriched,
                history=[],
                use_web=False,
                consult_connectors=[],
                override_backend=backend,
                conv_summary="",
                use_grounding_and_memory=False,
                kpkg_scope_ids=allowed_kpkg_ids,
            )
            text = str(res.get("content") or "").strip()
            if text:
                return text
            raise RuntimeError("Empty output from local model")
        except Exception as exc:
            return f"[Worker execution error: {exc}]\nSubtask: {instructions[:220]}"

    def handle_execute_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Worker endpoint: verify Leader signature & ACL, execute subtask, return signed result."""
        peer = self._verify_peer_request(payload, require_delegation=True)
        cfg = self.core.config.get()
        task_id = str(payload.get("task_id", "T?"))
        job_id = str(payload.get("job_id", ""))
        instructions = str(payload.get("instructions", "")).strip()
        if not instructions:
            raise ValueError("Task instructions cannot be empty.")

        allowed_ids = list(peer.get("acl", {}).get("allowed_kpkg_ids", []))
        title = str(payload.get("title", "") or f"Subtask {task_id}")
        my_name = cfg.get("cluster", {}).get("node_name", "jelSI-Local-Node")
        self._set_node_state(self.core.identity.node_id, "working", f"{task_id}: {title[:32]}")
        # Immediately reflect active assignment in this worker's _live_job so the non-leader UI shows real-time work!
        with self._lock:
            self._active_jobs += 1
            self._live_state["active_job_id"] = job_id
            if not self._live_job or self._live_job.get("job_id") != job_id:
                self._live_job = {
                    "job_id": job_id,
                    "prompt": str(payload.get("project_prompt") or title)[:240],
                    "stage": "running",
                    "pct": 45,
                    "message": f"Working on assigned task [{task_id}] {title}...",
                    "leader_node_id": peer.get("node_id", ""),
                    "leader_name": peer.get("display_name") or peer.get("node_name") or "Leader",
                    "election": {},
                    "tasks": [{
                        "task_id": task_id,
                        "title": title,
                        "instructions": instructions[:320],
                        "assigned_node_id": self.core.identity.node_id,
                        "assigned_node_name": my_name,
                        "status": "running",
                        "verified": False,
                        "latency_ms": 0.0,
                        "error": "",
                    }],
                }
            else:
                found = False
                for t in self._live_job.get("tasks", []):
                    if t.get("task_id") == task_id:
                        t["status"] = "running"
                        found = True
                        break
                if not found:
                    self._live_job.setdefault("tasks", []).append({
                        "task_id": task_id,
                        "title": title,
                        "instructions": instructions[:320],
                        "assigned_node_id": self.core.identity.node_id,
                        "assigned_node_name": my_name,
                        "status": "running",
                        "verified": False,
                        "latency_ms": 0.0,
                        "error": "",
                    })
                self._live_job["stage"] = "running"
                self._live_job["message"] = f"Working on [{task_id}] {title}..."

        t0 = time.perf_counter()
        try:
            raw_out = self._run_local_subtask(instructions, allowed_kpkg_ids=allowed_ids)
            safe_out, _ = self.core.guardrails.sanitize_for_external(raw_out, cfg.get("guardrails", {}))
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        finally:
            with self._lock:
                self._active_jobs = max(0, self._active_jobs - 1)
                if self._live_job and self._live_job.get("job_id") == job_id:
                    for t in self._live_job.get("tasks", []):
                        if t.get("task_id") == task_id:
                            t["status"] = "completed"
                            t["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            self._set_node_state(self.core.identity.node_id, "done", f"Finished {task_id}")

        reply = {
            "job_id": job_id,
            "task_id": task_id,
            "worker_node_id": self.core.identity.node_id,
            "worker_name": my_name,
            "status": "completed",
            "output": safe_out,
            "latency_ms": elapsed_ms,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        reply["signature_b64"] = self.core.identity.sign(json.dumps(reply, sort_keys=True).encode("utf-8"))
        return reply

    def _verify_and_synthesize(
        self,
        prompt: str,
        tasks: list[dict[str, Any]],
        election: dict[str, Any],
        target_output_node_id: str = "",
    ) -> tuple[dict[str, Any], str]:
        """Leader validates every task output, runs real offline Python sandbox tests, synthesizes final output,
        and compiles any requested tangible deliverables (.kpkg Knowledge Pack or Office/PDF/Chart files)."""
        checks: list[dict[str, Any]] = []
        completed_count = 0
        sandbox_reports: list[str] = []

        for t in tasks:
            out = str(t.get("output") or "").strip()
            has_content = len(out) >= 15 and not out.startswith("[Worker execution error:")
            defects = inspect_response_defects(t.get("instructions", ""), out) if "```python" in out else []
            sandbox_ok = True
            sandbox_stdout = ""
            sandbox_error = ""
            code_blocks = re.findall(r"```python\s*(.*?)```", out, flags=re.DOTALL | re.IGNORECASE)
            for cb in code_blocks[:2]:
                # Run any self-contained Python block safely inside the AST-allowlisted offline sandbox
                if cb.strip():
                    sb = run_sandboxed_python(cb, timeout_sec=6.0)
                    if sb.get("ok"):
                        if sb.get("stdout"):
                            sandbox_stdout = str(sb["stdout"]).strip()[:800]
                            sandbox_reports.append(f"[{t['task_id']} · {t['assigned_node_name']}] Sandbox PASS:\n```\n{sandbox_stdout}\n```")
                        break
                    else:
                        # Only mark failure if it wasn't simply importing a third-party package unavailable in stdlib
                        err_s = str(sb.get("error") or "")
                        if "forbidden module" not in err_s.lower():
                            sandbox_ok = False
                            sandbox_error = err_s[:240]
            ok = (t.get("status") == "completed") and has_content and (not defects) and sandbox_ok
            t["verified"] = ok
            t["sandbox_stdout"] = sandbox_stdout
            t["sandbox_error"] = sandbox_error
            if ok:
                completed_count += 1
            checks.append({
                "task_id": t["task_id"],
                "title": t["title"],
                "node": t["assigned_node_name"],
                "passed": ok,
                "defects": defects,
                "sandbox_ok": sandbox_ok,
                "sandbox_stdout": sandbox_stdout,
                "sandbox_error": sandbox_error,
            })

        sections_text = "\n\n".join(
            f"### [{t['task_id']}] {t['title']} (Node: {t['assigned_node_name']})\n{t['output']}"
            + (f"\n\n**Verified Offline Sandbox Output:**\n```\n{t['sandbox_stdout']}\n```" if t.get("sandbox_stdout") else "")
            for t in tasks
        )

        # Synthesize cohesive unified response using Leader's local LLM when running
        final_output = ""
        if getattr(self.core, "engine", None) and self.core.engine.is_running():
            try:
                model_l = (self.core.engine.status().get("active_model") or "").lower()
                is_qwen3 = "qwen3" in model_l or "qwen-3" in model_l
                sb_block = ("\n\nVERIFIED OFFLINE PYTHON SANDBOX EXECUTION RESULTS:\n" + "\n\n".join(sandbox_reports)) if sandbox_reports else ""
                synth_prompt = (
                    "You are the elected jelMesh Leader Node. Collaborating local jelSI nodes completed subtasks for the user's request.\n"
                    "Validate consistency across every worker's contribution, preserve ALL concrete code, formulas, test outputs, "
                    "and technical details (do NOT collapse rich content into a tiny high-level outline), and synthesize ONE "
                    "thorough, publication-ready final response.\n\n"
                    f"Original User Request:\n{prompt}\n\n"
                    f"Worker Subtask Contributions:\n{sections_text[:8500]}"
                    f"{sb_block}"
                    + ("\n/no_think" if is_qwen3 else "")
                )
                res = self.core.engine.chat_completion(
                    [
                        {"role": "system", "content": "You are jelSI Mesh Leader Synthesizer. Preserve full concrete code, details, and verified test outputs."},
                        {"role": "user", "content": synth_prompt},
                    ],
                    temperature=0.3,
                    max_tokens=1800,
                )
                final_output = str(res.get("content") or "").strip()
            except Exception:
                pass

        if not final_output:
            final_output = (
                f"## jelMesh Collaborative Result\n"
                f"**Leader:** {election['leader_name']} (Score: {election['leader_score']}) · "
                f"**Verified Subtasks:** {completed_count}/{len(tasks)}\n\n"
                + sections_text
            )
        elif sandbox_reports and "Sandbox PASS" not in final_output and not any(t["sandbox_stdout"][:40] in final_output for t in tasks if t.get("sandbox_stdout")):
            final_output += "\n\n---\n### Verified Offline Sandbox Test Results\n" + "\n\n".join(sandbox_reports)

        # Compile tangible deliverables if the prompt explicitly asked for a .kpkg OR Office/PDF/Chart/Diagram file!
        artifacts: list[dict[str, Any]] = []
        wants_kpkg = bool(detect_skill_pack_intent(prompt) or re.search(r"\b(?:\.kpkg|kpkg|knowledge\s+pack(?:age)?)\b", prompt, re.IGNORECASE))
        if wants_kpkg and getattr(self.core, "kpkg", None) is not None:
            try:
                intent = detect_skill_pack_intent(prompt)
                topic_clean = (intent["topic"] if intent else re.sub(r"\b(create|build|make|generate|compile|a|an|the|new|\.kpkg|kpkg|knowledge\s+pack(?:age)?|with|about|on|for)\b", " ", prompt, flags=re.IGNORECASE))
                topic_clean = re.sub(r"\s+", " ", topic_clean).strip(" .,:;-") or "Collaborative Knowledge Pack"
                pack_name = (intent["pack_name"] if intent else (topic_clean[0].upper() + topic_clean[1:]))[:72]
                pid = slugify_pack_id(pack_name)
                kpkg_dir = Path(getattr(self.core.kpkg, "kpkg_dir", KPKG_DIR))
                kpkg_dir.mkdir(parents=True, exist_ok=True)
                out_kpkg = kpkg_dir / f"{pid}.kpkg"
                tmp_kpkg = kpkg_dir / f".tmp_{pid}_{os.getpid()}.kpkg"
                docs = [
                    {
                        "title": f"{t['title']} ({t['assigned_node_name']})",
                        "source": f"jelmesh:{t['assigned_node_name']}",
                        "text": t["output"],
                    }
                    for t in tasks
                    if len(str(t.get("output") or "").strip()) >= 20
                ]
                docs.append({"title": f"{pack_name} — Synthesized Master Reference", "source": f"jelmesh-leader:{election['leader_name']}", "text": final_output})
                self.core.kpkg.unmount(pid)
                try:
                    compiled = compile_kpkg(
                        output_path=tmp_kpkg,
                        package_id=pid,
                        name=pack_name,
                        description=f"Collaboratively researched & verified by jelMesh ({len(tasks)} subtasks, Leader: {election['leader_name']}).",
                        identity=self.core.identity,
                        documents=docs,
                        trigger_keywords=[w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", topic_clean)[:12]],
                        domain=slugify_pack_id(topic_clean.split()[0] if topic_clean.split() else "general")[:24],
                        privacy="shareable",
                    )
                    tmp_kpkg.replace(out_kpkg)
                finally:
                    tmp_kpkg.unlink(missing_ok=True)
                if hasattr(self.core, "apply_kpkg_training"):
                    try:
                        self.core.apply_kpkg_training(out_kpkg, force=True)
                    except Exception:
                        self.core.kpkg.mount_file(out_kpkg)
                artifacts.append({
                    "kind": "kpkg",
                    "label": f"Knowledge Pack: {out_kpkg.name}",
                    "filename": out_kpkg.name,
                    "size_kb": round(out_kpkg.stat().st_size / 1024, 1),
                    "download_url": f"/api/kpkg/{out_kpkg.name}/download",
                })
                final_output = (
                    f"> **✅ Built, Signed & Mounted Knowledge Pack:** `{out_kpkg.name}` ({round(out_kpkg.stat().st_size / 1024, 1)} KB · {len(docs)} chapters · Ready in Knowledge Packs!)\n\n"
                    + final_output
                )
            except Exception as kexc:
                final_output += f"\n\n*(Note: .kpkg auto-compile skipped: {kexc})*"

        doc_intent = detect_doc_output_intent(prompt)
        if doc_intent:
            try:
                deliv = generate_deliverable(
                    self.core,
                    fmt=doc_intent["format"],
                    topic=prompt[:90],
                    instructions=final_output[:2400],
                    exports_dir=getattr(self.core, "exports_dir", EXPORTS_DIR),
                )
                artifacts.append({
                    "kind": deliv["format"],
                    "label": f"{doc_intent['label']}: {deliv['filename']}",
                    "filename": deliv["filename"],
                    "size_kb": deliv["size_kb"],
                    "download_url": deliv["download_url"],
                })
                final_output = (
                    f"> **✅ Generated & Verified Deliverable:** `{deliv['filename']}` ({deliv['size_kb']} KB · Saved in `data/exports/`)\n\n"
                    + final_output
                )
            except Exception as dexc:
                final_output += f"\n\n*(Note: Deliverable auto-export skipped: {dexc})*"

        app_intent = detect_app_build_intent(prompt)
        desktop_install_info: dict[str, Any] | None = None
        install_to_desktop_flag = False
        built_app_name = ""
        if app_intent:
            try:
                install_to_desktop_flag = bool(app_intent.get("install_to_desktop", False))
                built_app_name = str(app_intent.get("app_name") or "")
                # Install directly onto Leader's Desktop ONLY when Leader is an intended output device
                leader_is_target = (not target_output_node_id) or target_output_node_id in ("self", "all", self.core.identity.node_id)
                app_res = build_app_deliverables(
                    self.core,
                    prompt=prompt,
                    tasks=tasks,
                    final_output=final_output,
                    exports_dir=getattr(self.core, "exports_dir", EXPORTS_DIR),
                    desktop_dir=getattr(self.core, "desktop_dir", None),
                    install_desktop=bool(install_to_desktop_flag and leader_is_target),
                )
                app_arts = app_res.get("artifacts") or []
                desktop_install_info = app_res.get("desktop_install")
                sb_rep = str(app_res.get("sandbox_report") or "").strip()
                if sb_rep and sb_rep[:60] not in final_output:
                    final_output += f"\n\n---\n### Verified Offline Python Sandbox Validation Results\n```\n{sb_rep}\n```"
                if app_arts:
                    artifacts.extend(app_arts)
                    art_summary = " · ".join(f"`{a['filename']}` ({a['size_kb']} KB)" for a in app_arts)
                    files_list = ", ".join(f"`{fn}`" for fn in (app_res.get("files") or [])[:8])
                    desk_line = ""
                    if desktop_install_info and desktop_install_info.get("installed"):
                        desk_line = f"> **🖥️ Installed Launchable Desktop App:** `{desktop_install_info['desktop_entry']}`\n"
                    final_output = (
                        f"> **✅ Built Runnable Application Deliverables:** {art_summary}\n"
                        f"{desk_line}"
                        f"> **Included Files:** {files_list or 'Project files'}\n\n"
                        + final_output
                    )
            except Exception as aexc:
                final_output += f"\n\n*(Note: Application bundle packaging skipped: {aexc})*"

        verification = {
            "all_tasks_completed": completed_count == len(tasks),
            "verified_tasks": completed_count,
            "total_tasks": len(tasks),
            "verified_by": election["leader_name"],
            "checks": checks,
            "artifacts": artifacts,
            "install_to_desktop": install_to_desktop_flag,
            "app_name": built_app_name,
            "desktop_install": desktop_install_info,
            "verified_at": datetime.now(timezone.utc).isoformat(),
        }
        return verification, final_output

    def _broadcast_receipts(self, job: dict[str, Any], participants: list[dict[str, Any]]) -> None:
        receipt = {
            "job_id": job["job_id"],
            "prompt": job["prompt"][:300],
            "status": job["status"],
            "leader_node_id": job["leader_node_id"],
            "leader_name": job["leader_name"],
            "leader_endpoint": job["leader_endpoint"],
            "election": job["election"],
            "tasks": [
                {
                    "task_id": t["task_id"],
                    "title": t["title"],
                    "assigned_node_id": t["assigned_node_id"],
                    "assigned_node_name": t["assigned_node_name"],
                    "status": t["status"],
                    "verified": t.get("verified", False),
                    "latency_ms": t.get("latency_ms", 0.0),
                }
                for t in job["tasks"]
            ],
            "verification": job["verification"],
            "output_sha256": job["output_sha256"],
        }
        peer_ep_map = {p["node_id"]: p.get("endpoint", "") for p in self.core.mesh.list_peers() if p.get("endpoint")}
        for p in participants:
            pid = p["node_id"]
            if pid == self.core.identity.node_id:
                continue
            ep = peer_ep_map.get(pid) or p.get("endpoint", "")
            if not ep:
                continue
            try:
                self._post_signed(ep, "/api/v1/cluster/collab/receipt", receipt, timeout=5.0)
            except Exception:
                pass

    def handle_list_jobs_remote(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Peer endpoint: list completed collaborative projects hosted by this node so peers can sync history."""
        self._verify_peer_request(payload, require_delegation=False)
        hosted = [
            {
                "job_id": j["job_id"],
                "prompt": j["prompt"][:300],
                "status": j["status"],
                "leader_node_id": j["leader_node_id"],
                "leader_name": j["leader_name"],
                "leader_endpoint": j["leader_endpoint"],
                "election": j["election"],
                "tasks": [
                    {
                        "task_id": t.get("task_id", ""),
                        "title": t.get("title", ""),
                        "assigned_node_id": t.get("assigned_node_id", ""),
                        "assigned_node_name": t.get("assigned_node_name", ""),
                        "status": t.get("status", "completed"),
                        "verified": bool(t.get("verified", False)),
                        "latency_ms": t.get("latency_ms", 0.0),
                    }
                    for t in (j.get("tasks") or [])
                ],
                "verification": j["verification"],
                "output_sha256": j["output_sha256"],
                "created_at": j["created_at"],
                "updated_at": j["updated_at"],
            }
            for j in self.store.list_jobs(limit=25)
            if j.get("role") == "leader" and j.get("status") == "completed"
        ]
        return {"jobs": hosted}

    def sync_jobs_from_peers(self, timeout: float = 3.0) -> int:
        """Pull completed collaborative project summaries from all online trusted peers so both nodes show full history."""
        cfg = self.core.config.get()
        inet_enabled = bool(cfg.get("internet", {}).get("enabled", False))
        peers = [
            p for p in self.core.mesh.list_peers()
            if p.get("trust") == "trusted" and p.get("endpoint") and (p.get("is_local", True) or inet_enabled)
        ]
        synced = 0

        def _sync_one(p: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
            try:
                res = self._post_signed(p["endpoint"], "/api/v1/cluster/collab/jobs/list", {}, timeout=timeout)
                return [(p, j) for j in (res.get("jobs") or []) if isinstance(j, dict) and j.get("job_id")]
            except Exception:
                return []

        if peers:
            with ThreadPoolExecutor(max_workers=min(6, len(peers))) as pool:
                for batch in pool.map(_sync_one, peers):
                    for p, j in batch:
                        existing = self.store.get_job(j["job_id"])
                        if existing and existing.get("is_cached_full") and existing.get("final_output"):
                            continue
                        # Always point leader_endpoint to the peer's reachable URL from our side!
                        leader_ep = p["endpoint"] if j.get("leader_node_id") == p["node_id"] else (j.get("leader_endpoint") or p["endpoint"])
                        leader_disp = p.get("display_name") or j.get("leader_name") or p["node_id"]
                        self.store.upsert_job({
                            "job_id": j["job_id"],
                            "prompt": j.get("prompt", ""),
                            "status": j.get("status", "completed"),
                            "role": "participant",
                            "leader_node_id": j.get("leader_node_id", p["node_id"]),
                            "leader_name": leader_disp if j.get("leader_node_id") == p["node_id"] else j.get("leader_name", ""),
                            "leader_endpoint": leader_ep,
                            "election": j.get("election") or {},
                            "tasks": j.get("tasks") or [],
                            "verification": j.get("verification") or {},
                            "final_output": "",
                            "output_sha256": j.get("output_sha256", ""),
                            "is_cached_full": False,
                            "created_at": j.get("created_at"),
                        })
                        synced += 1
        return synced

    def handle_receipt(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Peer endpoint: save lightweight receipt pointing to the Leader node so this node can fetch the output."""
        self._verify_peer_request(payload, require_delegation=False)
        saved = self.store.upsert_job({
            "job_id": payload["job_id"],
            "prompt": payload.get("prompt", ""),
            "status": payload.get("status", "completed"),
            "role": "participant",
            "leader_node_id": payload.get("leader_node_id", ""),
            "leader_name": payload.get("leader_name", ""),
            "leader_endpoint": payload.get("leader_endpoint", ""),
            "election": payload.get("election") or {},
            "tasks": payload.get("tasks") or [],
            "verification": payload.get("verification") or {},
            "final_output": "",
            "output_sha256": payload.get("output_sha256", ""),
            "is_cached_full": False,
        })
        return {"accepted": True, "job_id": saved["job_id"]}

    def handle_get_job_remote(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Leader endpoint: return full stored job & final output to an authenticated peer node."""
        self._verify_peer_request(payload, require_delegation=False)
        job = self.store.get_job(job_id)
        if not job:
            raise KeyError(f"Collaborative job '{job_id}' not found on this leader node.")
        return job

    def retrieve_job_output(self, job_id: str) -> dict[str, Any]:
        """Retrieve full output locally if hosted/cached/self-led, OR fetch from the remote Leader on demand."""
        job = self.store.get_job(job_id)
        if not job:
            raise KeyError(f"Collaborative job '{job_id}' not found.")

        def _backfill_from_tasks(rec: dict[str, Any]) -> dict[str, Any]:
            if rec.get("final_output"):
                return rec
            tasks = rec.get("tasks") or []
            chunks = [
                f"### {t.get('task_id', '')}: {t.get('title', 'Subtask')} ({t.get('assigned_node_name', 'Node')})\n{str(t.get('output') or '').strip()}"
                for t in tasks
                if str(t.get("output") or "").strip()
            ]
            if chunks:
                rec = dict(rec)
                rec["final_output"] = "\n\n---\n\n".join(chunks)
            return rec

        if job.get("is_cached_full") and job.get("final_output"):
            return job

        # NEVER call _post_signed back to ourselves — self is not in mesh.list_peers() and would return 403!
        self_id = self.core.identity.node_id
        if job.get("leader_node_id") == self_id or job.get("role") == "leader":
            return _backfill_from_tasks(job)

        if not job.get("leader_endpoint"):
            return _backfill_from_tasks(job)

        try:
            remote = self._post_signed(
                job["leader_endpoint"],
                f"/api/v1/cluster/collab/jobs/{job_id}/fetch",
                {"job_id": job_id},
                timeout=15.0,
            )
            remote["role"] = "participant"
            remote["is_cached_full"] = True
            return self.store.upsert_job(remote)
        except Exception as exc:
            # Graceful offline/permission fallback: always display locally stored project record & task outputs!
            fallback = _backfill_from_tasks(dict(job))
            fallback["remote_fetch_warning"] = f"Could not refresh from remote Leader ({exc}); showing local record."
            return fallback

    def _deliver_results_to_targets(
        self,
        job: dict[str, Any],
        participants: list[dict[str, Any]],
        target_output_node_id: str = "",
    ) -> list[str]:
        """Push the full job output + actual generated deliverable files (.zip/.html/.kpkg/.pdf/etc.) directly
        onto the user's chosen output destination node(s)."""
        leader_id = self.core.identity.node_id
        target = (target_output_node_id or "").strip()
        if not target or target == leader_id:
            return [job.get("leader_name") or leader_id]

        peer_ep_map = {p["node_id"]: p.get("endpoint", "") for p in self.core.mesh.list_peers() if p.get("endpoint")}
        peer_name_map = {p["node_id"]: (p.get("display_name") or p.get("node_name") or p["node_id"]) for p in self.core.mesh.list_peers()}

        target_nodes: list[tuple[str, str, str]] = []
        if target == "all":
            for p in participants:
                pid = p.get("node_id", "")
                if pid and pid != leader_id:
                    ep = peer_ep_map.get(pid) or p.get("endpoint", "")
                    if ep:
                        target_nodes.append((pid, peer_name_map.get(pid) or p.get("node_name", pid), ep))
        else:
            ep = peer_ep_map.get(target) or next((p.get("endpoint", "") for p in participants if p.get("node_id") == target), "")
            if ep:
                target_nodes.append((target, peer_name_map.get(target) or target, ep))

        if not target_nodes:
            return [job.get("leader_name") or leader_id]

        # Package artifact bytes (base64, capped at 15 MB per file) so target device gets real files on disk!
        artifact_blobs: list[dict[str, Any]] = []
        exports_dir = Path(getattr(self.core, "exports_dir", EXPORTS_DIR))
        kpkg_dir = Path(getattr(self.core.kpkg, "kpkg_dir", KPKG_DIR)) if getattr(self.core, "kpkg", None) else KPKG_DIR
        for art in (job.get("verification") or {}).get("artifacts") or []:
            fname = Path(str(art.get("filename", ""))).name
            if not fname:
                continue
            kind = "kpkg" if art.get("kind") == "kpkg" else "export"
            src_path = (kpkg_dir / fname) if kind == "kpkg" else (exports_dir / fname)
            if src_path.exists() and src_path.is_file() and src_path.stat().st_size <= 15 * 1024 * 1024:
                artifact_blobs.append({
                    "kind": kind,
                    "filename": fname,
                    "data_b64": base64.b64encode(src_path.read_bytes()).decode("ascii"),
                })

        delivered: list[str] = [job.get("leader_name") or leader_id] if target == "all" else []
        payload = {"job": job, "artifact_blobs": artifact_blobs}
        remote_installs: list[dict[str, Any]] = []
        for _pid, disp_name, ep in target_nodes:
            try:
                res = self._post_signed(ep, "/api/v1/cluster/collab/deliver", payload, timeout=30.0)
                if res.get("delivered"):
                    node_lbl = str(res.get("node_name") or disp_name)
                    delivered.append(node_lbl)
                    di = res.get("desktop_install")
                    if isinstance(di, dict) and di.get("installed"):
                        remote_installs.append({**di, "node_name": node_lbl})
            except Exception:
                pass
        if remote_installs:
            ver = job.setdefault("verification", {})
            ver["desktop_installs"] = remote_installs
            if not ver.get("desktop_install"):
                ver["desktop_install"] = remote_installs[0]
            banners = "".join(
                f"> **🖥️ Installed Launchable Desktop App on {ri['node_name']}:** `{ri['desktop_entry']}`\n"
                for ri in remote_installs
                if ri.get("desktop_entry") and ri["desktop_entry"] not in str(job.get("final_output") or "")
            )
            if banners:
                job["final_output"] = banners + "\n" + str(job.get("final_output") or "")
        return delivered or [job.get("leader_name") or leader_id]

    def handle_deliver_result(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Target Device endpoint: verify Leader signature, write full job + deliverable files straight to disk!"""
        self._verify_peer_request(payload, require_delegation=False)
        job = dict(payload.get("job") or {})
        if not job.get("job_id"):
            raise ValueError("Missing job_id in delivery payload.")

        exports_dir = Path(getattr(self.core, "exports_dir", EXPORTS_DIR))
        exports_dir.mkdir(parents=True, exist_ok=True)
        kpkg_dir = Path(getattr(self.core.kpkg, "kpkg_dir", KPKG_DIR)) if getattr(self.core, "kpkg", None) else KPKG_DIR
        kpkg_dir.mkdir(parents=True, exist_ok=True)

        saved_files: list[str] = []
        delivered_html_text = ""
        delivered_zip_files: dict[str, str] = {}
        for blob in (payload.get("artifact_blobs") or [])[:12]:
            fname = Path(str(blob.get("filename", ""))).name
            b64 = str(blob.get("data_b64", ""))
            kind = str(blob.get("kind", "export"))
            if not fname or not b64:
                continue
            raw = base64.b64decode(b64)
            if kind == "kpkg" and fname.endswith(".kpkg"):
                dest = kpkg_dir / fname
                dest.write_bytes(raw)
                saved_files.append(str(dest))
                if getattr(self.core, "kpkg", None):
                    try:
                        if hasattr(self.core, "apply_kpkg_training"):
                            self.core.apply_kpkg_training(dest, force=True)
                        else:
                            self.core.kpkg.mount_file(dest)
                    except Exception:
                        pass
            else:
                dest = exports_dir / fname
                dest.write_bytes(raw)
                saved_files.append(str(dest))
                if fname.endswith(".html") and not delivered_html_text:
                    delivered_html_text = raw.decode("utf-8", errors="ignore")
                elif fname.endswith(".zip"):
                    try:
                        with zipfile.ZipFile(dest, "r") as zf:
                            for zn in zf.namelist()[:30]:
                                if not zn.endswith("/") and ".." not in zn:
                                    delivered_zip_files[zn] = zf.read(zn).decode("utf-8", errors="ignore")
                    except Exception:
                        pass

        job["role"] = "participant"
        job["is_cached_full"] = True
        ver = dict(job.get("verification") or {})
        ver["local_saved_paths"] = saved_files
        my_name = self.core.config.get().get("cluster", {}).get("node_name", "jelSI-Local-Node")

        # If the user asked to install this app on their Desktop, install it right onto THIS target device's Desktop!
        desktop_install = None
        if ver.get("install_to_desktop") and delivered_html_text:
            try:
                app_name = str(ver.get("app_name") or "jelSI Desktop App")
                desktop_install = install_app_to_desktop(
                    app_name,
                    delivered_html_text,
                    delivered_zip_files,
                    app_install_root=exports_dir / "installed_apps",
                    desktop_dir=getattr(self.core, "desktop_dir", None),
                )
                ver["desktop_install"] = desktop_install
                if desktop_install.get("installed"):
                    desk_banner = f"> **🖥️ Installed Launchable Desktop App on {my_name}:** `{desktop_install['desktop_entry']}`\n\n"
                    if desktop_install["desktop_entry"] not in str(job.get("final_output") or ""):
                        job["final_output"] = desk_banner + str(job.get("final_output") or "")
            except Exception as exc:
                ver["desktop_install"] = {"installed": False, "error": str(exc)}

        job["verification"] = ver
        self.store.upsert_job(job)
        with self._lock:
            self._last_completed_job_id = str(job["job_id"])
        return {
            "delivered": True,
            "job_id": job["job_id"],
            "node_name": my_name,
            "saved_files": saved_files,
            "desktop_install": desktop_install,
        }

    def execute_as_leader(
        self,
        *,
        job_id: str,
        prompt: str,
        participants: list[dict[str, Any]],
        election: dict[str, Any],
        target_output_node_id: str = "",
        selected_model: str = "",
        interactive_drop_handling: bool = False,
        on_progress: Callable[[str, int, str, dict[str, Any] | None], None] | None = None,
    ) -> dict[str, Any]:
        """Run full Leader lifecycle: plan -> delegate -> collect -> verify -> synthesize -> store -> notify peers."""
        def _emit(stage: str, pct: int, msg: str, extra: dict[str, Any] | None = None) -> None:
            if on_progress:
                try:
                    on_progress(stage, pct, msg, extra)
                except Exception:
                    pass

        with self._lock:
            self._active_jobs += 1
            self._live_state = {"active_job_id": job_id, "node_states": {}}
            self._active_participants = list(participants)

        def _check_cancel(cur_tasks: list[dict[str, Any]] | None = None) -> None:
            if self.is_job_cancelled(job_id):
                _push_live("cancelled", 0, "Project cancelled by user.", cur_tasks or [])
                raise MeshCancelledError(f"Collaborative project '{job_id}' was cancelled by user.")

        leader_id = self.core.identity.node_id
        leader_name = election.get("leader_name", "jelSI-Local-Node")
        self._set_node_state(leader_id, "planning", "Planning task list", is_leader=True)

        def _push_live(stage_lbl: str, pct: int, msg: str, task_list: list[dict[str, Any]]) -> None:
            snap = {
                "job_id": job_id,
                "prompt": prompt[:260],
                "stage": stage_lbl,
                "pct": pct,
                "message": msg,
                "leader_node_id": leader_id,
                "leader_name": leader_name,
                "election": election,
                "tasks": task_list,
            }
            with self._lock:
                if stage_lbl in ("completed", "failed", "cancelled"):
                    self._live_job = None
                    if stage_lbl == "completed":
                        self._last_completed_job_id = job_id
                else:
                    self._live_job = snap
            self._broadcast_live_update(participants, snap)
            _emit(stage_lbl, pct, msg, {"election": election, "tasks": task_list, "job_id": job_id})

        try:
            # Synthetic Self-Awareness inside Collaborate: if directed to upgrade/fix jelSI's own codebase,
            # inspect real source files, ask clarifying questions if vague, or apply backed-up & syntax-verified patches!
            if getattr(self.core, "self_coder", None) is not None and detect_self_modification_intent(prompt):
                _push_live("self_code", 35, f"Leader {leader_name} inspecting jelSI source files & safety gates...", [])
                sc = self.core.self_coder.handle_self_code_prompt(prompt)
                if sc.get("handled"):
                    sc_task = {
                        "task_id": "T1",
                        "title": "jelSI Self-Code Inspection, Patch & Syntax Verification",
                        "instructions": prompt[:320],
                        "assigned_node_id": leader_id,
                        "assigned_node_name": leader_name,
                        "status": "completed",
                        "verified": sc.get("status") in ("applied", "rolled_back", "needs_clarification"),
                        "latency_ms": 0.0,
                        "error": "" if sc.get("status") != "apply_failed" else "Patch blocked by safety gate",
                        "output": str(sc.get("content") or ""),
                    }
                    ver_obj = {
                        "verified_tasks": 1 if sc_task["verified"] else 0,
                        "total_tasks": 1,
                        "self_code_status": sc.get("status", ""),
                        "self_code_result": sc.get("self_code_result"),
                        "artifacts": [],
                        "target_output_node_id": target_output_node_id or leader_id,
                        "delivered_to": [leader_name],
                    }
                    saved = self.store.upsert_job({
                        "job_id": job_id,
                        "prompt": prompt,
                        "status": "completed",
                        "role": "leader",
                        "leader_node_id": leader_id,
                        "leader_name": leader_name,
                        "leader_endpoint": self.my_endpoint(),
                        "election": election,
                        "tasks": [sc_task],
                        "verification": ver_obj,
                        "final_output": str(sc.get("content") or ""),
                        "is_cached_full": True,
                    })
                    self._broadcast_receipts(saved, participants)
                    self._set_node_state(leader_id, "done", f"Self-code ({sc.get('status', 'done')})", is_leader=True)
                    _push_live(
                        "completed",
                        100,
                        f"Self-code workflow complete ({sc.get('status', 'done')}).",
                        [
                            {
                                "task_id": "T1",
                                "title": sc_task["title"],
                                "instructions": sc_task["instructions"],
                                "assigned_node_id": leader_id,
                                "assigned_node_name": leader_name,
                                "status": "completed",
                                "verified": sc_task["verified"],
                                "latency_ms": 0.0,
                                "error": sc_task["error"],
                                "output_preview": sc_task["output"][:180],
                            }
                        ],
                    )
                    return saved

            _check_cancel([])
            # PHASE 1: Leader establishes the full task list FIRST (before assigning nodes)
            _push_live("planning", 18, f"Leader {leader_name} establishing collaborative task list...", [])
            raw_tasks = self.decompose_prompt(prompt, participants)
            _check_cancel([])
            unassigned_preview = [
                {
                    "task_id": rt["task_id"],
                    "title": rt["title"],
                    "instructions": rt.get("instructions", "")[:320],
                    "assigned_node_id": "",
                    "assigned_node_name": "Pending assignment...",
                    "status": "planned",
                    "verified": False,
                    "latency_ms": 0.0,
                    "error": "",
                    "output_preview": "",
                }
                for rt in raw_tasks
            ]
            _push_live(
                "planned",
                26,
                f"Task list ready ({len(raw_tasks)} tasks). Assigning across {len(participants)} connected node(s)...",
                unassigned_preview,
            )

            # PHASE 2: Assign tasks proportionally across ALL online nodes (including Leader)
            _check_cancel(unassigned_preview)
            tasks = self.assign_tasks(raw_tasks, participants, leader_node_id=leader_id)

            self.store.upsert_job({
                "job_id": job_id,
                "prompt": prompt,
                "status": "running",
                "role": "leader",
                "leader_node_id": leader_id,
                "leader_name": leader_name,
                "leader_endpoint": self.my_endpoint(),
                "election": election,
                "tasks": tasks,
                "verification": {},
                "final_output": "",
            })

            peer_ep_map = {p["node_id"]: p.get("endpoint", "") for p in self.core.mesh.list_peers() if p.get("endpoint")}
            for t in tasks:
                if t["assigned_node_id"] != leader_id and peer_ep_map.get(t["assigned_node_id"]):
                    t["assigned_endpoint"] = peer_ep_map[t["assigned_node_id"]]

            def _snapshot_tasks() -> list[dict[str, Any]]:
                return [
                    {
                        "task_id": t["task_id"],
                        "title": t["title"],
                        "instructions": str(t.get("instructions") or "")[:320],
                        "assigned_node_id": t["assigned_node_id"],
                        "assigned_node_name": t["assigned_node_name"],
                        "status": t["status"],
                        "verified": bool(t.get("verified", False)),
                        "latency_ms": t.get("latency_ms", 0.0),
                        "error": t.get("error", ""),
                        "output_preview": str(t.get("output") or "").strip()[:180],
                    }
                    for t in tasks
                ]

            _push_live(
                "assigned",
                34,
                f"Assigned {len(tasks)} tasks across {len(participants)} node(s) — executing in parallel...",
                _snapshot_tasks(),
            )

            dropped_nodes_seen: list[dict[str, Any]] = []
            drop_lock = threading.Lock()
            pause_state: dict[str, Any] = {"paused": False, "fallback_plan": None, "fallback_model_used": ""}

            def _apply_safe_lower_model(model_fname: str) -> str:
                mf = (model_fname or "").strip()
                if not mf or not getattr(self.core, "config", None):
                    return ""
                try:
                    local_ggufs = (
                        [m["filename"] for m in self.core.models.list_local_gguf(extra_dirs=self.core.storage.get_active_model_dirs())]
                        if (getattr(self.core, "models", None) and getattr(self.core, "storage", None))
                        else []
                    )
                    match = next((x for x in local_ggufs if x.lower() == mf.lower()), "")
                    if match:
                        self.core.config.update({"model": {"active_gguf": match}})
                        return match
                except Exception:
                    pass
                return mf

            if selected_model:
                _apply_safe_lower_model(selected_model)

            def _run_one(task: dict[str, Any]) -> dict[str, Any]:
                if self.is_job_cancelled(job_id):
                    task["status"] = "cancelled"
                    return task
                nid = task["assigned_node_id"]
                is_l = nid == leader_id
                task["status"] = "running"
                self._set_node_state(nid, "working", f"{task['task_id']}: {task['title'][:28]}", is_leader=is_l)
                _push_live("running", 42, f"{task['assigned_node_name']} working on {task['task_id']}: {task['title'][:44]}", _snapshot_tasks())
                t0 = time.perf_counter()
                if nid == leader_id:
                    out = self._run_local_subtask(task["instructions"])
                    if self.is_job_cancelled(job_id):
                        task["status"] = "cancelled"
                        return task
                    task["output"] = out
                    task["status"] = "completed"
                    task["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    self._set_node_state(nid, "done", f"Done {task['task_id']}", is_leader=is_l)
                    return task
                try:
                    clean_inst, _ = self.core.guardrails.sanitize_for_external(
                        task["instructions"], self.core.config.get().get("guardrails", {})
                    )
                    res = self._post_signed(
                        task["assigned_endpoint"],
                        "/api/v1/cluster/collab/execute-task",
                        {
                            "job_id": job_id,
                            "project_prompt": prompt[:240],
                            "task_id": task["task_id"],
                            "title": task["title"],
                            "instructions": clean_inst,
                        },
                        timeout=180.0,
                    )
                    if self.is_job_cancelled(job_id):
                        task["status"] = "cancelled"
                        return task
                    task["output"] = str(res.get("output") or "").strip()
                    task["status"] = "completed" if task["output"] else "failed"
                    task["latency_ms"] = float(res.get("latency_ms", round((time.perf_counter() - t0) * 1000.0, 1)))
                    self._set_node_state(nid, "done", f"Done {task['task_id']}", is_leader=is_l)
                    return task
                except Exception as exc:
                    if self.is_job_cancelled(job_id):
                        task["status"] = "cancelled"
                        return task
                    task["error"] = f"Peer dropped ({type(exc).__name__}: {exc})"
                    self._mark_peer_liveness(nid, online=False, collab_ready=False, reason=f"Dropped during task ({type(exc).__name__})")
                    self._set_node_state(nid, "offline", "Disconnected mid-project", is_leader=False)

                    with drop_lock:
                        dropped_info = {"node_id": nid, "node_name": task.get("assigned_node_name", nid), "reason": str(exc)[:140]}
                        if not any(d["node_id"] == nid for d in dropped_nodes_seen):
                            dropped_nodes_seen.append(dropped_info)
                        dropped_ids = {d["node_id"] for d in dropped_nodes_seen}
                        surviving = [p for p in participants if p["node_id"] not in dropped_ids]
                        local_models = []
                        try:
                            if getattr(self.core, "models", None) and getattr(self.core, "storage", None):
                                local_models = [m["filename"] for m in self.core.models.list_local_gguf(extra_dirs=self.core.storage.get_active_model_dirs())]
                        except Exception:
                            local_models = []
                        fb_plan = recommend_fallback_after_node_drop(
                            surviving,
                            list(dropped_nodes_seen),
                            previous_model=selected_model or str(self.core.config.get().get("model", {}).get("active_gguf", "")),
                            local_installed_models=local_models,
                        )
                        pause_state["fallback_plan"] = fb_plan

                        chosen_action = "continue"
                        chosen_model = fb_plan["default_fallback_model"]["filename"]
                        if interactive_drop_handling and not pause_state["paused"]:
                            ev = threading.Event()
                            with self._lock:
                                self._node_drop_waiters[job_id] = {"event": ev, "decision": None, "plan": fb_plan}
                                if self._live_job:
                                    self._live_job["node_drop_alert"] = fb_plan
                            _emit(
                                "node_drop",
                                55,
                                fb_plan["message"],
                                {"job_id": job_id, "node_drop": fb_plan, "tasks": _snapshot_tasks()},
                            )
                            ev.wait(timeout=300.0)
                            with self._lock:
                                waiter = self._node_drop_waiters.pop(job_id, None)
                                if self._live_job:
                                    self._live_job.pop("node_drop_alert", None)
                            dec = (waiter or {}).get("decision") or {}
                            chosen_action = str(dec.get("action") or "continue").lower()
                            if dec.get("fallback_model"):
                                chosen_model = str(dec["fallback_model"])
                            if chosen_action == "cancel" or self.is_job_cancelled(job_id):
                                task["status"] = "cancelled"
                                return task
                            if chosen_action == "pause":
                                pause_state["paused"] = True
                                task["status"] = "paused"
                                return task

                        if pause_state["paused"]:
                            task["status"] = "paused"
                            return task

                        applied_model = _apply_safe_lower_model(chosen_model)
                        pause_state["fallback_model_used"] = applied_model or chosen_model

                    task["assigned_node_name"] = f"{leader_name} (Fallback: {pause_state['fallback_model_used'] or 'Lower Tier'})"
                    task["output"] = self._run_local_subtask(task["instructions"])
                    task["status"] = "completed"
                    task["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    return task

            done_so_far = 0
            with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as pool:
                futs = [pool.submit(_run_one, t) for t in tasks]
                for fut in as_completed(futs):
                    finished_task = fut.result()
                    if self.is_job_cancelled(job_id):
                        _check_cancel(_snapshot_tasks())
                    done_so_far += 1
                    pct = 42 + int((done_so_far / max(1, len(tasks))) * 38)
                    _push_live(
                        "running",
                        pct,
                        f"Collected {done_so_far}/{len(tasks)} tasks ({finished_task['task_id']} from {finished_task['assigned_node_name']})...",
                        _snapshot_tasks(),
                    )

            _check_cancel(_snapshot_tasks())
            if pause_state["paused"]:
                fb = pause_state["fallback_plan"] or {}
                paused_ver = {
                    "paused_reason": fb.get("message") or "Node disconnected mid-project; paused by user.",
                    "dropped_nodes": list(dropped_nodes_seen),
                    "fallback_plan": fb,
                    "selected_model": selected_model,
                    "target_output_node_id": target_output_node_id or leader_id,
                }
                saved_paused = self.store.upsert_job({
                    "job_id": job_id,
                    "prompt": prompt,
                    "status": "paused",
                    "role": "leader",
                    "leader_node_id": leader_id,
                    "leader_name": leader_name,
                    "leader_endpoint": self.my_endpoint(),
                    "election": election,
                    "tasks": tasks,
                    "verification": paused_ver,
                    "final_output": f"Project paused because {', '.join(d['node_name'] for d in dropped_nodes_seen)} went offline. Resume when reconnected or continue with a lower-tier model.",
                    "is_cached_full": True,
                })
                _push_live("paused", 55, paused_ver["paused_reason"], _snapshot_tasks())
                return saved_paused

            self._set_node_state(leader_id, "verifying", "Compiling & verifying", is_leader=True)
            _push_live(
                "verifying",
                86,
                f"Leader {leader_name} collecting all {len(tasks)} outputs, running checks & compiling final result...",
                _snapshot_tasks(),
            )
            verification, final_output = self._verify_and_synthesize(
                prompt,
                tasks,
                election,
                target_output_node_id=target_output_node_id,
            )
            _check_cancel(_snapshot_tasks())

            verification["target_output_node_id"] = target_output_node_id or leader_id
            if selected_model:
                verification["selected_model"] = selected_model
            if dropped_nodes_seen:
                verification["node_drop_recovery"] = {
                    "dropped_nodes": list(dropped_nodes_seen),
                    "fallback_model_used": pause_state["fallback_model_used"],
                    "fallback_plan": pause_state["fallback_plan"],
                }
            saved = self.store.upsert_job({
                "job_id": job_id,
                "prompt": prompt,
                "status": "completed",
                "role": "leader",
                "leader_node_id": leader_id,
                "leader_name": leader_name,
                "leader_endpoint": self.my_endpoint(),
                "election": election,
                "tasks": tasks,
                "verification": verification,
                "final_output": final_output,
                "is_cached_full": True,
            })
            delivered_to = self._deliver_results_to_targets(saved, participants, target_output_node_id=target_output_node_id)
            verification["delivered_to"] = delivered_to
            saved = self.store.upsert_job({**saved, "verification": verification})
            self._broadcast_receipts(saved, participants)
            self._set_node_state(leader_id, "done", "Project compiled & delivered", is_leader=True)
            _push_live(
                "completed",
                100,
                f"Mesh project complete ({verification['verified_tasks']}/{verification['total_tasks']} verified · Output saved to {', '.join(delivered_to)}).",
                _snapshot_tasks(),
            )
            return saved
        except MeshCancelledError:
            self.store.upsert_job({
                "job_id": job_id,
                "prompt": prompt,
                "status": "cancelled",
                "role": "leader",
                "leader_node_id": leader_id,
                "leader_name": leader_name,
                "leader_endpoint": self.my_endpoint(),
                "election": election,
                "tasks": [],
                "verification": {"cancelled": True},
                "final_output": "*(Cancelled by user)*",
                "is_cached_full": True,
            })
            raise
        finally:
            with self._lock:
                self._active_jobs = max(0, self._active_jobs - 1)
                self._live_state["active_job_id"] = ""
                self._live_job = None
                self._active_participants = []

    def handle_remote_start(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Endpoint called when another node elected THIS node as the Leader."""
        self._verify_peer_request(payload, require_delegation=True)
        raw_parts = list(payload.get("participants") or [self.build_self_candidate()])
        self_id = self.core.identity.node_id
        # Verify every non-self participant is actually reachable before assigning tasks
        peer_ep_map = {p["node_id"]: p.get("endpoint", "") for p in self.core.mesh.list_peers() if p.get("endpoint")}
        verified_parts: list[dict[str, Any]] = []
        for p in raw_parts:
            pid = str(p.get("node_id") or "")
            if not pid or pid == self_id:
                verified_parts.append(p)
                continue
            ep = peer_ep_map.get(pid) or str(p.get("endpoint") or "")
            if not ep:
                continue
            try:
                res = self._post_signed(ep, "/api/v1/cluster/collab/probe", {}, timeout=2.5)
                if res.get("remote_delegation_ready") is True and res.get("available") is not False:
                    verified_parts.append({**p, "endpoint": ep})
            except Exception:
                self._mark_peer_liveness(pid, online=False, collab_ready=False, reason="Offline / unreachable from Leader")
        if not any(p.get("node_id") == self_id for p in verified_parts):
            verified_parts.insert(0, self.build_self_candidate())
        return self.execute_as_leader(
            job_id=str(payload.get("job_id") or ("mesh-" + uuid.uuid4().hex[:10])),
            prompt=str(payload.get("prompt", "")).strip(),
            participants=verified_parts,
            election=dict(payload.get("election") or {}),
            target_output_node_id=str(payload.get("target_output_node_id") or ""),
            selected_model=str(payload.get("selected_model") or "").strip(),
            interactive_drop_handling=bool(payload.get("interactive_drop_handling", False)),
        )

    def run_collaborative_prompt(
        self,
        prompt: str,
        *,
        include_peer_ids: list[str] | None = None,
        target_output_node_id: str = "",
        selected_model: str = "",
        interactive_drop_handling: bool = False,
        tie_margin: float = TIE_MARGIN,
        on_progress: Callable[[str, int, str, dict[str, Any] | None], None] | None = None,
    ) -> dict[str, Any]:
        """Entry point when the user runs a prompt in jelMesh Collaborative Mode."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Prompt is required for collaborative mesh execution.")

        resolved_target = (target_output_node_id or "").strip()
        if resolved_target in ("", "self"):
            resolved_target = self.core.identity.node_id

        def _emit(stage: str, pct: int, msg: str, extra: dict[str, Any] | None = None) -> None:
            if on_progress:
                try:
                    on_progress(stage, pct, msg, extra)
                except Exception:
                    pass

        job_id = "mesh-" + uuid.uuid4().hex[:10]
        with self._lock:
            self._live_state["active_job_id"] = job_id
        _emit("probe", 8, "Checking live node availability & compute scores across jelMesh...", {"job_id": job_id})
        participants, skipped_peers = self.probe_participants_detailed(include_peer_ids=include_peer_ids)
        if self.is_job_cancelled(job_id):
            _emit("cancelled", 0, "Project cancelled by user.", {"job_id": job_id})
            raise MeshCancelledError(f"Collaborative project '{job_id}' was cancelled by user.")

        # If target output device went offline/unavailable, fall back safely to local device
        online_ids = {p["node_id"] for p in participants}
        if resolved_target not in ("all", self.core.identity.node_id) and resolved_target not in online_ids:
            resolved_target = self.core.identity.node_id

        # Elect strictly among verified-online participants; if a remote Leader goes offline during handoff,
        # EXCLUDE that offline node completely and re-elect cleanly among remaining online nodes!
        while True:
            if self.is_job_cancelled(job_id):
                _emit("cancelled", 0, "Project cancelled by user.", {"job_id": job_id})
                raise MeshCancelledError(f"Collaborative project '{job_id}' was cancelled by user.")

            election = elect_leader(participants, tie_margin=tie_margin)
            election["skipped_peers"] = list(skipped_peers)
            with self._lock:
                self._active_participants = list(participants)
                liveness_snap = dict(self._peer_liveness)

            tie_note = f" (random tie-break within {election['tie_margin_pct']}%)" if election["tie_broken_randomly"] else ""
            skip_note = (
                f" · {len(skipped_peers)} unavailable node(s) excluded: " + "; ".join(f"{s['node_name']} ({s['reason']})" for s in skipped_peers)
                if skipped_peers
                else ""
            )
            _emit(
                "elected",
                16,
                f"Elected Leader: {election['leader_name']} (Score {election['leader_score']}){tie_note}{skip_note}",
                {"election": election, "skipped_peers": list(skipped_peers), "liveness": liveness_snap, "job_id": job_id},
            )

            if election["leader_node_id"] == self.core.identity.node_id:
                return self.execute_as_leader(
                    job_id=job_id,
                    prompt=clean_prompt,
                    participants=participants,
                    election=election,
                    target_output_node_id=resolved_target,
                    selected_model=selected_model,
                    interactive_drop_handling=interactive_drop_handling,
                    on_progress=on_progress,
                )

            # Remote peer verified online & won Leader -> subscribe to live updates and hand off!
            _emit(
                "planning",
                20,
                f"Handing orchestration to online Leader {election['leader_name']}...",
                {"election": election, "skipped_peers": list(skipped_peers), "liveness": liveness_snap, "job_id": job_id},
            )

            def _relay_live(snap: dict[str, Any]) -> None:
                _emit(
                    str(snap.get("stage") or "running"),
                    int(snap.get("pct") or 40),
                    str(snap.get("message") or "Leader coordinating jelMesh..."),
                    {
                        "election": snap.get("election") or election,
                        "tasks": snap.get("tasks") or [],
                        "job_id": job_id,
                    },
                )

            with self._lock:
                self._live_listeners[job_id] = _relay_live
                self._live_job = {
                    "job_id": job_id,
                    "prompt": clean_prompt[:260],
                    "stage": "planning",
                    "pct": 20,
                    "message": f"Handing orchestration to online Leader {election['leader_name']}...",
                    "leader_node_id": election["leader_node_id"],
                    "leader_name": election["leader_name"],
                    "election": election,
                    "tasks": [],
                }
            try:
                remote_job = self._post_signed(
                    election["leader_endpoint"],
                    "/api/v1/cluster/collab/start",
                    {
                        "job_id": job_id,
                        "prompt": clean_prompt,
                        "participants": participants,
                        "election": election,
                        "target_output_node_id": resolved_target,
                        "selected_model": selected_model,
                        "interactive_drop_handling": interactive_drop_handling,
                    },
                    timeout=300.0,
                )
                if self.is_job_cancelled(job_id) or remote_job.get("status") == "cancelled":
                    _emit("cancelled", 0, "Project cancelled by user.", {"job_id": job_id})
                    raise MeshCancelledError(f"Collaborative project '{job_id}' was cancelled by user.")
                remote_job["role"] = "participant"
                remote_job["is_cached_full"] = True
                saved = self.store.upsert_job(remote_job)
                with self._lock:
                    self._live_job = None
                    self._live_state["active_job_id"] = ""
                    self._last_completed_job_id = job_id
                _emit("done", 100, f"Completed by Leader {election['leader_name']}!", {"job": saved, "election": election, "tasks": saved.get("tasks", [])})
                return saved
            except MeshCancelledError:
                raise
            except Exception as exc:
                if self.is_job_cancelled(job_id):
                    _emit("cancelled", 0, "Project cancelled by user.", {"job_id": job_id})
                    raise MeshCancelledError(f"Collaborative project '{job_id}' was cancelled by user.")
                # Remote peer went offline right during handoff -> EXCLUDE IT COMPLETELY and re-elect!
                dead_id = election["leader_node_id"]
                dead_name = election["leader_name"]
                reason = f"Went offline during leader handoff ({type(exc).__name__})"
                self._mark_peer_liveness(dead_id, online=False, collab_ready=False, reason=reason)
                participants = [p for p in participants if p["node_id"] != dead_id]
                if not any(p["node_id"] == self.core.identity.node_id for p in participants):
                    participants.insert(0, self.build_self_candidate())
                skipped_peers.append({"node_id": dead_id, "node_name": dead_name, "reason": reason})
                if resolved_target == dead_id:
                    resolved_target = self.core.identity.node_id
                _emit(
                    "probe",
                    14,
                    f"{dead_name} became unavailable — excluding from mesh & re-electing among online nodes...",
                    {"skipped_peers": list(skipped_peers), "liveness": dict(self._peer_liveness), "job_id": job_id},
                )
            finally:
                with self._lock:
                    self._live_listeners.pop(job_id, None)

    def run_mesh_consensus(
        self,
        prompt: str,
        *,
        local_draft: str = "",
        max_peers: int = 2,
        timeout: float = 65.0,
    ) -> dict[str, Any]:
        """Parallel Best-of-N Mesh Consensus: draft simultaneously across idle online peers & pick/synthesize the strongest verified answer."""
        from ..core.cognitive_gate import analyze_prompt_goal, verify_draft_against_goal
        from ..core.reasoning_router import (
            build_self_consistency_tiebreaker,
            extract_concise_answer_signature,
            inspect_response_defects,
        )

        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Consensus prompt cannot be empty.")

        liveness = self.probe_all_peers_liveness(timeout=1.8)
        idle_peers: list[dict[str, Any]] = []
        for p in self.core.mesh.list_peers():
            pid = p["node_id"]
            lv = liveness.get(pid) or {}
            prof = lv.get("compute_profile") or {}
            if lv.get("online") and lv.get("collab_ready") and int(prof.get("active_jobs", 0) or 0) == 0:
                idle_peers.append({
                    "node_id": pid,
                    "node_name": p.get("nickname") or p.get("node_name") or pid,
                    "endpoint": str(p.get("endpoint") or "").rstrip("/"),
                    "compute_score": float(prof.get("compute_score", 100.0) or 100.0),
                })
        idle_peers.sort(key=lambda x: x["compute_score"], reverse=True)
        selected_peers = idle_peers[: max(1, int(max_peers))]

        self_cand = self.build_self_candidate()
        candidates: list[dict[str, Any]] = []
        cid_job = f"consensus-{secrets.token_hex(4)}"

        def _draft_on_peer(idx: int, peer_info: dict[str, Any]) -> dict[str, Any] | None:
            perspective = (
                "Provide a thorough, accurate, self-verified answer addressing every requirement cleanly."
                if idx == 0
                else "Independently solve and verify every detail, edge case, and constraint of this request."
            )
            try:
                res = self._post_signed(
                    peer_info["endpoint"],
                    "/api/v1/cluster/collab/execute-task",
                    {
                        "job_id": cid_job,
                        "project_prompt": clean_prompt[:240],
                        "task_id": f"C{idx + 1}",
                        "title": "Parallel Consensus Draft",
                        "instructions": f"{clean_prompt}\n\n[Verification Focus: {perspective}]",
                    },
                    timeout=timeout,
                )
                out = str(res.get("output") or "").strip()
                bad_markers = (
                    "[worker execution error",
                    "has not been trained yet",
                    "no gguf model is currently",
                    "llama-server binary not found",
                )
                if out and not any(bm in out.lower() for bm in bad_markers):
                    return {
                        "node_id": peer_info["node_id"],
                        "node_name": peer_info["node_name"],
                        "compute_score": peer_info["compute_score"],
                        "is_self": False,
                        "output": out,
                    }
            except Exception:
                pass
            return None

        def _draft_local() -> str:
            if local_draft.strip():
                return local_draft.strip()
            return self._execute_local_subtask("Local Consensus Draft", clean_prompt).strip()

        with ThreadPoolExecutor(max_workers=max(2, len(selected_peers) + 1)) as pool:
            fut_local = pool.submit(_draft_local)
            fut_peers = [pool.submit(_draft_on_peer, i, p) for i, p in enumerate(selected_peers)]
            loc_out = fut_local.result()
            if loc_out:
                candidates.append({
                    "node_id": self_cand["node_id"],
                    "node_name": self_cand["node_name"],
                    "compute_score": float(self_cand.get("compute_score", 100.0)),
                    "is_self": True,
                    "output": loc_out,
                })
            for fp in fut_peers:
                pr = fp.result()
                if pr:
                    candidates.append(pr)

        if not candidates:
            return {"used_mesh_consensus": False, "winner_output": local_draft, "candidates": []}

        goal = analyze_prompt_goal(clean_prompt)
        for c in candidates:
            txt = c["output"]
            ver = verify_draft_against_goal(goal, txt, [])
            ast_defects = inspect_response_defects(clean_prompt, txt)
            score = 100.0
            if ver.get("truncated"):
                score -= 35.0
            score -= 22.0 * len(ver.get("defects") or [])
            score -= 20.0 * len(ast_defects)
            if len(txt) < 60:
                score -= 25.0
            c["quality_score"] = round(max(0.0, score), 1)
            c["defects"] = list(ver.get("defects") or []) + list(ast_defects)
            c["answer_sig"] = extract_concise_answer_signature(txt)

        candidates.sort(key=lambda x: (x["quality_score"], x["compute_score"], len(x["output"])), reverse=True)
        winner = candidates[0]
        peer_participated = any(not c["is_self"] for c in candidates)
        final_out = winner["output"]
        tie_broken = False

        # If >= 2 high-scoring candidates disagree on concise signature and local engine is running, run tie-breaker
        if len(candidates) >= 2 and peer_participated:
            c0, c1 = candidates[0], candidates[1]
            if (
                abs(c0["quality_score"] - c1["quality_score"]) <= 10.0
                and c0["answer_sig"]
                and c1["answer_sig"]
                and c0["answer_sig"] != c1["answer_sig"]
                and getattr(self.core, "engine", None)
                and self.core.engine.is_running()
            ):
                try:
                    tb_msgs = build_self_consistency_tiebreaker(clean_prompt, c0["output"], c1["output"])
                    ml = (self.core.engine.status().get("active_model") or "").lower()
                    if "qwen3" in ml or "qwen-3" in ml:
                        tb_msgs[-1]["content"] += "\n/no_think"
                    tb_res = self.core.engine.chat_completion(tb_msgs, temperature=0.15, max_tokens=700)
                    tb_txt = str(tb_res.get("content") or "").strip()
                    if len(tb_txt) >= 40:
                        final_out = tb_txt
                        tie_broken = True
                except Exception:
                    pass

        return {
            "used_mesh_consensus": peer_participated,
            "peer_count": sum(1 for c in candidates if not c["is_self"]),
            "winner_node_id": winner["node_id"],
            "winner_node_name": winner["node_name"],
            "winner_score": winner["quality_score"],
            "tie_broken": tie_broken,
            "winner_output": final_out,
            "candidates": [
                {
                    "node_id": c["node_id"],
                    "node_name": c["node_name"],
                    "is_self": c["is_self"],
                    "quality_score": c["quality_score"],
                    "defects": c["defects"],
                    "preview": c["output"][:280],
                }
                for c in candidates
            ],
        }
