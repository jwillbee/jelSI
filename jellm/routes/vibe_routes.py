"""Modular Vibe Project Workspace, Live Preview & Deploy Export Routes."""
from __future__ import annotations

import asyncio
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route


def build_vibe_routes(core: Any) -> list[Route]:
    async def projects_list_ep(_request: Request):
        return JSONResponse({"projects": core.vibe.list_projects()})

    async def projects_create_ep(request: Request):
        body = await request.json()
        name = str(body.get("name") or "Untitled App").strip()
        template = str(body.get("template") or "web_static").strip()
        description = str(body.get("description") or "").strip()
        try:
            proj = await asyncio.to_thread(core.vibe.create_project, name, template, description)
            return JSONResponse(proj)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def project_get_ep(request: Request):
        pid = str(request.path_params["project_id"]).strip()
        try:
            return JSONResponse(core.vibe.get_project(pid))
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def project_read_file_ep(request: Request):
        pid = str(request.path_params["project_id"]).strip()
        rel = str(request.query_params.get("path") or "").strip()
        try:
            content = await asyncio.to_thread(core.vibe.read_file, pid, rel)
            return JSONResponse({"project_id": pid, "path": rel, "content": content})
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def project_apply_ep(request: Request):
        pid = str(request.path_params["project_id"]).strip()
        body = await request.json()
        raw_files = body.get("files")
        if isinstance(raw_files, dict):
            files = raw_files
        elif isinstance(raw_files, list):
            files = {
                str(it.get("path", "")).strip(): str(it.get("content", ""))
                for it in raw_files
                if isinstance(it, dict) and str(it.get("path", "")).strip()
            }
        else:
            files = {}
        message = str(body.get("message") or "Multi-file edit").strip()
        try:
            res = await asyncio.to_thread(core.vibe.apply_files, pid, files, message=message)
            return JSONResponse(res)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def project_rollback_ep(request: Request):
        pid = str(request.path_params["project_id"]).strip()
        try:
            res = await asyncio.to_thread(core.vibe.rollback_last_checkpoint, pid)
            return JSONResponse(res)
        except (FileNotFoundError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def project_preview_start_ep(request: Request):
        pid = str(request.path_params["project_id"]).strip()
        try:
            return JSONResponse(core.vibe.start_preview(pid))
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

    async def project_preview_stop_ep(request: Request):
        pid = str(request.path_params["project_id"]).strip()
        return JSONResponse(core.vibe.stop_preview(pid))

    async def project_export_ep(request: Request):
        pid = str(request.path_params["project_id"]).strip()
        body = await request.json() if await request.body() else {}
        target = str(body.get("target") or "static_zip").strip()
        try:
            res = await asyncio.to_thread(core.vibe.export_project, pid, target)
            return JSONResponse(res)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

    return [
        Route("/api/projects", projects_list_ep, methods=["GET"]),
        Route("/api/projects", projects_create_ep, methods=["POST"]),
        Route("/api/projects/{project_id:str}", project_get_ep, methods=["GET"]),
        Route("/api/projects/{project_id:str}/file", project_read_file_ep, methods=["GET"]),
        Route("/api/projects/{project_id:str}/apply", project_apply_ep, methods=["POST"]),
        Route("/api/projects/{project_id:str}/rollback", project_rollback_ep, methods=["POST"]),
        Route("/api/projects/{project_id:str}/preview/start", project_preview_start_ep, methods=["POST"]),
        Route("/api/projects/{project_id:str}/preview/stop", project_preview_stop_ep, methods=["POST"]),
        Route("/api/projects/{project_id:str}/export", project_export_ep, methods=["POST"]),
    ]
