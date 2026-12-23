"""Modular System, Edition/Profile, Scoped API Key, Spellcheck & Log Diagnostic Routes for jelSI."""
from __future__ import annotations

import asyncio
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ..core.api_auth import VALID_SCOPES
from ..core.logging_utils import log_event, read_recent_logs
from ..core.resources import compute_hive_scaling_ladder, probe_hardware
from ..core.spellcheck import check_text_spelling
from ..editions import get_active_edition, list_editions
from ..paths import APP_LOG_PATH


def build_system_routes(core: Any) -> list[Route]:
    """Return modular system utility, edition management, API auth, and diagnostic routes."""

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

    async def editions_list_ep(_request: Request):
        active = core.get_active_edition()
        return JSONResponse({
            "active_edition": active.to_dict(),
            "editions": list_editions(),
        })

    async def editions_activate_ep(request: Request):
        body = await request.json()
        eid = str(body.get("edition_id") or "").strip().lower()
        if not eid:
            return JSONResponse({"error": "edition_id is required."}, status_code=400)
        manifest = get_active_edition(eid)
        if manifest.edition_id != eid:
            return JSONResponse({"error": f"Unknown edition '{eid}'."}, status_code=404)
        core.config.update({"app": {"edition": manifest.edition_id}})
        log_event("edition", "activated", edition_id=manifest.edition_id)
        return JSONResponse({"active_edition": manifest.to_dict()})

    async def auth_keys_list_ep(_request: Request):
        return JSONResponse({
            "valid_scopes": list(VALID_SCOPES),
            "keys": core.api_keys.list_keys(),
        })

    async def auth_keys_create_ep(request: Request):
        body = await request.json()
        name = str(body.get("name") or "Integration Key").strip()
        scopes = body.get("scopes") if isinstance(body.get("scopes"), list) else ["chat", "kpkg:read"]
        scope_id = str(body.get("scope_id") or "").strip()
        try:
            created = core.api_keys.create_key(name=name, scopes=scopes, scope_id=scope_id)
            log_event("api_auth", "key_created", key_id=created["key_id"], name=created["name"], scopes=created["scopes"])
            return JSONResponse(created)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def auth_keys_revoke_ep(request: Request):
        key_id = str(request.path_params["key_id"]).strip()
        ok = core.api_keys.revoke_key(key_id)
        if ok:
            log_event("api_auth", "key_revoked", key_id=key_id)
        return JSONResponse({"revoked": ok, "key_id": key_id})

    async def memory_tier_status_ep(_request: Request):
        ed = core.get_active_edition()
        hp = getattr(core, "hot_pool", None)
        sc = getattr(core, "scout", None)
        eng_status = core.engine.status() if getattr(core, "engine", None) else {}
        return JSONResponse({
            "edition_id": ed.edition_id,
            "edition_hot_pool_mb": ed.hot_pool_mb,
            "scout_graph": ed.scout_graph,
            "hot_pool": hp.telemetry() if hp is not None else {},
            "scout": sc.status() if sc is not None else {},
            "moe_model_active": bool(
                core.engine.detect_moe_model(str(eng_status.get("active_model") or ""))
                if getattr(core, "engine", None)
                else False
            ),
        })

    async def memory_tier_prestage_ep(request: Request):
        body = await request.json()
        queries = body.get("queries") if isinstance(body.get("queries"), list) else []
        state = str(body.get("state") or "").strip()
        sc = getattr(core, "scout", None)
        if sc is None:
            return JSONResponse({"error": "Memory tier Scout is not initialized."}, status_code=503)
        if state and not queries:
            ed = core.get_active_edition()
            queries = list(ed.scout_graph.get(state, [state]))
        if not queries:
            return JSONResponse({"error": "Provide 'queries' (list) or 'state' (str) to prestage."}, status_code=400)
        res = await asyncio.to_thread(sc.prestage_sync, core.kpkg, [str(q) for q in queries[:6]])
        return JSONResponse({"ok": True, **res, "hot_pool": core.hot_pool.telemetry()})

    async def scaling_ladder_ep(_request: Request):
        hw = probe_hardware()
        peer_rams: list[float] = []
        if getattr(core, "mesh", None) is not None:
            for p in core.mesh.list_peers():
                if p.get("trust") == "trusted":
                    nc = p.get("node_card") or {}
                    ram = float(nc.get("ram_total_gb") or nc.get("ram_gb") or 0.0)
                    if ram > 0:
                        peer_rams.append(ram)
        ladder = compute_hive_scaling_ladder(float(hw.get("ram_total_gb", 16.0)), rpc_peer_ram_gbs=peer_rams)
        return JSONResponse({"hardware": hw, "scaling_ladder": ladder})

    return [
        Route("/api/spellcheck", spellcheck_ep, methods=["POST"]),
        Route("/api/system/logs", system_logs_ep, methods=["GET"]),
        Route("/api/system/memory-tier", memory_tier_status_ep, methods=["GET"]),
        Route("/api/system/memory-tier/prestage", memory_tier_prestage_ep, methods=["POST"]),
        Route("/api/system/scaling-ladder", scaling_ladder_ep, methods=["GET"]),
        Route("/api/editions", editions_list_ep, methods=["GET"]),
        Route("/api/editions/activate", editions_activate_ep, methods=["POST"]),
        Route("/api/auth/keys", auth_keys_list_ep, methods=["GET"]),
        Route("/api/auth/keys", auth_keys_create_ep, methods=["POST"]),
        Route("/api/auth/keys/{key_id:str}", auth_keys_revoke_ep, methods=["DELETE"]),
    ]
