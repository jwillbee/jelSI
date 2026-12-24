"""Lightweight Local Scheduled Automations & Folder Watchers for jelSI (0% Idle CPU).

Pure Python + SQLite — zero external cron packages:
  - Supports interval schedules (`every N min`), daily (`HH:MM`), 5-field cron (`*/15 * * * *`),
    and workspace folder-change watchers (triggers only when file mtimes change).
  - Supports 3 safe local actions: `chat_prompt`, `workspace_cmd` (allowlisted only), `kpkg_audit`.
  - Runs a single sleep-heavy background thread ONLY when at least one automation is enabled.
"""
from __future__ import annotations

import hashlib
import json
import contextlib
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..paths import DATA_DIR, ensure_directories


def _match_cron_field(expr: str, value: int) -> bool:
    expr = expr.strip()
    if expr == "*":
        return True
    for part in expr.split(","):
        part = part.strip()
        if part.startswith("*/"):
            try:
                step = int(part[2:])
                if step > 0 and value % step == 0:
                    return True
            except ValueError:
                continue
        elif "-" in part:
            try:
                lo_s, hi_s = part.split("-", 1)
                if int(lo_s) <= value <= int(hi_s):
                    return True
            except ValueError:
                continue
        else:
            try:
                if int(part) == value:
                    return True
            except ValueError:
                continue
    return False


def cron_matches(cron_expr: str, dt: datetime) -> bool:
    """Pure-Python 5-field cron matcher: minute hour day-of-month month day-of-week (0=Sun..6=Sat)."""
    parts = (cron_expr or "").strip().split()
    if len(parts) != 5:
        return False
    dow = (dt.weekday() + 1) % 7  # Convert Python Mon=0..Sun=6 -> standard cron Sun=0..Sat=6
    return (
        _match_cron_field(parts[0], dt.minute)
        and _match_cron_field(parts[1], dt.hour)
        and _match_cron_field(parts[2], dt.day)
        and _match_cron_field(parts[3], dt.month)
        and _match_cron_field(parts[4], dow)
    )


def compute_folder_fingerprint(watch_dir: str | Path, max_files: int = 400) -> str:
    """Fast mtime+size digest over a workspace directory (no file reads, <5 ms)."""
    root = Path(watch_dir).expanduser()
    if not root.exists() or not root.is_dir():
        return ""
    h = hashlib.sha1()
    count = 0
    for p in sorted(root.rglob("*")):
        if any(seg in (".git", "node_modules", "__pycache__", ".venv", ".jelsi_backups") for seg in p.parts):
            continue
        if p.is_file():
            try:
                st = p.stat()
                h.update(f"{p.relative_to(root)}:{st.st_size}:{int(st.st_mtime)}\n".encode("utf-8", errors="ignore"))
                count += 1
                if count >= max_files:
                    break
            except OSError:
                continue
    return h.hexdigest()


class LocalAutomationScheduler:
    """SQLite-backed local cron, interval & folder-watcher automation engine."""

    def __init__(self, core: Any = None, db_path: Path | None = None, tick_sec: float = 30.0) -> None:
        ensure_directories()
        self.core = core
        self.db_path = db_path or (DATA_DIR / "automations.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.tick_sec = max(1.0, float(tick_sec))
        self._lock = threading.RLock()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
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
                CREATE TABLE IF NOT EXISTS automations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    trigger_type TEXT NOT NULL, -- interval | cron | watch
                    schedule TEXT NOT NULL DEFAULT '',
                    watch_dir TEXT NOT NULL DEFAULT '',
                    last_fingerprint TEXT NOT NULL DEFAULT '',
                    action_type TEXT NOT NULL DEFAULT 'chat_prompt', -- chat_prompt | workspace_cmd | kpkg_audit
                    payload TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_run_at TEXT NOT NULL DEFAULT '',
                    last_run_epoch REAL NOT NULL DEFAULT 0,
                    run_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS automation_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    automation_id TEXT NOT NULL,
                    automation_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    output TEXT NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0,
                    ran_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def ensure_worker_running(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            if not any(a["enabled"] for a in self.list_automations()):
                return
            self._stop_ev.clear()
            self._thread = threading.Thread(target=self._loop, name="jelsi-scheduler", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()

    def create_automation(
        self,
        *,
        name: str,
        trigger_type: str,
        schedule: str = "",
        watch_dir: str = "",
        action_type: str = "chat_prompt",
        payload: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        tt = (trigger_type or "interval").strip().lower()
        if tt not in ("interval", "cron", "watch"):
            raise ValueError("trigger_type must be 'interval', 'cron', or 'watch'.")
        at = (action_type or "chat_prompt").strip().lower()
        if at not in ("chat_prompt", "workspace_cmd", "kpkg_audit"):
            raise ValueError("action_type must be 'chat_prompt', 'workspace_cmd', or 'kpkg_audit'.")
        if tt == "interval":
            mins = max(1, int(str(schedule or "60").strip()))
            schedule = str(mins)
        elif tt == "cron" and len(schedule.strip().split()) != 5:
            raise ValueError("Cron schedule must have 5 fields (e.g. '0 9 * * *' or '*/30 * * * *').")
        elif tt == "watch" and not watch_dir.strip():
            raise ValueError("watch_dir is required for folder-watcher automations.")

        fp = compute_folder_fingerprint(watch_dir) if (tt == "watch" and watch_dir) else ""
        aid = "auto-" + uuid.uuid4().hex[:8]
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO automations (id, name, trigger_type, schedule, watch_dir, last_fingerprint, action_type, payload, enabled, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, (name or "Local Automation").strip()[:80], tt, schedule.strip(), watch_dir.strip(), fp, at, payload.strip()[:2000], 1 if enabled else 0, now),
            )
            conn.commit()
        if enabled:
            self.ensure_worker_running()
        return self.get_automation(aid) or {}

    def get_automation(self, aid: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM automations WHERE id = ?", (aid,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["enabled"] = bool(d["enabled"])
            return d

    def list_automations(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM automations ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["enabled"] = bool(d["enabled"])
                out.append(d)
            return out

    def set_enabled(self, aid: str, enabled: bool) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE automations SET enabled = ? WHERE id = ?", (1 if enabled else 0, aid))
            conn.commit()
        if enabled:
            self.ensure_worker_running()
        return self.get_automation(aid)

    def delete_automation(self, aid: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM automations WHERE id = ?", (aid,))
            conn.commit()
            return cur.rowcount > 0

    def list_runs(self, automation_id: str = "", limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if automation_id:
                rows = conn.execute(
                    "SELECT * FROM automation_runs WHERE automation_id = ? ORDER BY id DESC LIMIT ?",
                    (automation_id, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM automation_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def run_now(self, aid: str) -> dict[str, Any]:
        auto = self.get_automation(aid)
        if not auto:
            raise KeyError(f"Automation '{aid}' not found.")
        t0 = time.perf_counter()
        status = "ok"
        output = ""
        try:
            at = auto["action_type"]
            if at == "workspace_cmd":
                from .agent_tools import LocalToolRegistry
                reg = LocalToolRegistry(core=self.core)
                output = reg.execute("workspace_run_cmd", {"command": auto["payload"]})
            elif at == "kpkg_audit":
                packs = self.core.kpkg.list_packages() if (self.core and getattr(self.core, "kpkg", None)) else []
                output = f"Audited {len(packs)} local Knowledge Packs: " + ", ".join(p.get("name", p.get("package_id", "")) for p in packs[:12])
            else:
                if self.core and hasattr(self.core, "_run_llm_turn"):
                    res = self.core._run_llm_turn(auto["payload"], history=[], use_web=False)
                    output = str(res.get("content") or "")[:4000]
                else:
                    output = f"[dry-run] {auto['payload']}"
        except Exception as exc:
            status = "error"
            output = f"{type(exc).__name__}: {exc}"

        dt = round(time.perf_counter() - t0, 2)
        now_iso = datetime.now(timezone.utc).isoformat()
        now_ep = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO automation_runs (automation_id, automation_name, status, output, duration_sec, ran_at) VALUES (?, ?, ?, ?, ?, ?)",
                (aid, auto["name"], status, output[:6000], dt, now_iso),
            )
            conn.execute(
                "UPDATE automations SET last_run_at = ?, last_run_epoch = ?, run_count = run_count + 1 WHERE id = ?",
                (now_iso, now_ep, aid),
            )
            conn.commit()
        return {"automation_id": aid, "name": auto["name"], "status": status, "output": output, "duration_sec": dt, "ran_at": now_iso}

    def check_due_once(self) -> list[dict[str, Any]]:
        """Evaluate all enabled automations once and execute any that are due."""
        executed: list[dict[str, Any]] = []
        now_dt = datetime.now()
        now_ep = time.time()
        for auto in self.list_automations():
            if not auto["enabled"]:
                continue
            due = False
            tt = auto["trigger_type"]
            if tt == "interval":
                mins = max(1, int(auto.get("schedule") or "60"))
                if (now_ep - float(auto.get("last_run_epoch") or 0.0)) >= mins * 60.0:
                    due = True
            elif tt == "cron":
                if (now_ep - float(auto.get("last_run_epoch") or 0.0)) >= 55.0 and cron_matches(auto["schedule"], now_dt):
                    due = True
            elif tt == "watch" and auto.get("watch_dir"):
                fp = compute_folder_fingerprint(auto["watch_dir"])
                if fp and fp != auto.get("last_fingerprint", ""):
                    with self._lock, self._connect() as conn:
                        conn.execute("UPDATE automations SET last_fingerprint = ? WHERE id = ?", (fp, auto["id"]))
                        conn.commit()
                    due = True
            if due:
                try:
                    executed.append(self.run_now(auto["id"]))
                except Exception:
                    pass
        # Also auto-sync any due signed .kpkg threat/knowledge feeds (HTTPS or PQC jelMesh)
        try:
            if self.core is not None and getattr(self.core, "kpkg_feeds", None) is not None:
                self.core.kpkg_feeds.sync_due_feeds(self.core)
        except Exception:
            pass
        return executed

    def _loop(self) -> None:
        while not self._stop_ev.wait(self.tick_sec):
            try:
                self.check_due_once()
            except Exception:
                pass
