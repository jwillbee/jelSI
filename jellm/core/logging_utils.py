"""Structured Local Rotating Logger for jelSI Core & Future Variants (100% offline, pythonw-safe).

Writes compact JSON-lines entries to `data/logs/jelsi.log` (5 MB x 5 rotating backups) so
desktop, headless, jelSOAR, and mesh nodes always have inspectable operational diagnostics.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from ..paths import APP_LOG_PATH, ensure_directories

_LOG_LOCK = threading.Lock()
_LOGGERS: dict[str, logging.Logger] = {}


def get_jelsi_logger(log_path: Path = APP_LOG_PATH) -> logging.Logger:
    """Return a thread-safe rotating file logger bound to `log_path`."""
    ensure_directories()
    key = str(Path(log_path).resolve())
    with _LOG_LOCK:
        existing = _LOGGERS.get(key)
        if existing is not None:
            return existing
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger(f"jelsi.{abs(hash(key))}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = RotatingFileHandler(
                str(log_path),
                maxBytes=5 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)
        _LOGGERS[key] = logger
        return logger


def close_jelsi_loggers() -> None:
    """Close and flush all active rotating file handlers (clean Windows shutdown & test teardown)."""
    with _LOG_LOCK:
        for logger in list(_LOGGERS.values()):
            for h in list(logger.handlers):
                try:
                    h.flush()
                    h.close()
                except Exception:
                    pass
                logger.removeHandler(h)
        _LOGGERS.clear()


def log_event(
    category: str,
    event: str,
    *,
    level: str = "INFO",
    log_path: Path = APP_LOG_PATH,
    **fields: Any,
) -> dict[str, Any]:
    """Emit a structured JSON-line event to the rotating jelSI log file."""
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": str(level or "INFO").upper(),
        "category": str(category or "core"),
        "event": str(event or ""),
    }
    if fields:
        # Keep log lines compact and JSON-safe
        safe_fields: dict[str, Any] = {}
        for k, v in fields.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                safe_fields[k] = v[:500] if isinstance(v, str) and len(v) > 500 else v
            else:
                try:
                    safe_fields[k] = json.loads(json.dumps(v, default=str))
                except Exception:
                    safe_fields[k] = str(v)[:300]
        record["data"] = safe_fields
    try:
        logger = get_jelsi_logger(log_path)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        lvl = getattr(logging, record["level"], logging.INFO)
        logger.log(lvl, line)
    except Exception:
        pass
    return record


def read_recent_logs(limit: int = 150, category: str = "", log_path: Path = APP_LOG_PATH) -> list[dict[str, Any]]:
    """Read the most recent structured log entries from `jelsi.log`."""
    p = Path(log_path)
    if not p.exists():
        return []
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    cat_f = (category or "").strip().lower()
    for ln in reversed(lines):
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if not isinstance(obj, dict):
                continue
        except Exception:
            obj = {"ts": "", "level": "INFO", "category": "raw", "event": ln[:400]}
        if cat_f and str(obj.get("category", "")).lower() != cat_f:
            continue
        out.append(obj)
        if len(out) >= max(1, min(1000, int(limit))):
            break
    out.reverse()
    return out
