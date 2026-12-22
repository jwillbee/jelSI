"""Modular System, Spellcheck & Rotating Log Diagnostic Routes for jelSI."""
from __future__ import annotations

from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ..core.logging_utils import read_recent_logs
from ..core.spellcheck import check_text_spelling
from ..paths import APP_LOG_PATH


def build_system_routes(core: Any) -> list[Route]:
    """Return modular system utility & diagnostic routes."""

    async def spellcheck_ep(request: Request):
        body = await request.json()
        text = str(body.get("text", ""))
        raw_ign = body.get("ignored")
        ignored = {str(w).strip().lower() for w in raw_ign} if isinstance(raw_ign, list) else None
        issues = check_text_spelling(text, ignored=ignored)
        return JSONResponse({"issues": issues})

    async def system_logs_ep(request: Request):
        limit = int(request.query_params.get("limit", "120") or 120)
        category = str(request.query_params.get("category", "") or "").strip()
        entries = read_recent_logs(limit=limit, category=category)
        return JSONResponse({
            "log_path": str(APP_LOG_PATH),
            "count": len(entries),
            "entries": entries,
        })

    return [
        Route("/api/spellcheck", spellcheck_ep, methods=["POST"]),
        Route("/api/system/logs", system_logs_ep, methods=["GET"]),
    ]
