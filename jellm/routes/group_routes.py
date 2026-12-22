"""Modular Named jelMesh Groups & TLP-Safe Pack Auto-Sync Routes."""
from __future__ import annotations

import asyncio
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route


def build_group_routes(core: Any) -> list[Route]:
    async def groups_list_ep(_request: Request):
        return JSONResponse({"groups": core.mesh_groups.list_groups()})

    async def groups_create_ep(request: Request):
        body = await request.json()
        try:
            rec = core.mesh_groups.create_group(
                name=str(body.get("name") or ""),
                description=str(body.get("description") or ""),
                max_tlp=str(body.get("max_tlp") or "TLP:GREEN"),
                member_node_ids=list(body["member_node_ids"]) if isinstance(body.get("member_node_ids"), list) else None,
                shared_kpkg_ids=list(body["shared_kpkg_ids"]) if isinstance(body.get("shared_kpkg_ids"), list) else None,
                auto_sync_kpkgs=bool(body.get("auto_sync_kpkgs", True)),
            )
            return JSONResponse(rec)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def groups_patch_ep(request: Request):
        gid = str(request.path_params["group_id"]).strip()
        body = await request.json()
        try:
            rec = core.mesh_groups.update_group(
                gid,
                name=str(body["name"]) if "name" in body else None,
                description=str(body["description"]) if "description" in body else None,
                max_tlp=str(body["max_tlp"]) if "max_tlp" in body else None,
                member_node_ids=list(body["member_node_ids"]) if isinstance(body.get("member_node_ids"), list) else None,
                shared_kpkg_ids=list(body["shared_kpkg_ids"]) if isinstance(body.get("shared_kpkg_ids"), list) else None,
                auto_sync_kpkgs=bool(body["auto_sync_kpkgs"]) if "auto_sync_kpkgs" in body else None,
            )
            return JSONResponse(rec)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

    async def groups_delete_ep(request: Request):
        gid = str(request.path_params["group_id"]).strip()
        return JSONResponse({"deleted": core.mesh_groups.delete_group(gid), "group_id": gid})

    async def groups_share_kpkg_ep(request: Request):
        gid = str(request.path_params["group_id"]).strip()
        body = await request.json()
        pkg_id = str(body.get("package_id") or "").strip()
        try:
            rec = core.mesh_groups.share_kpkg_with_group(core, gid, pkg_id)
            return JSONResponse(rec)
        except PermissionError as exc:
            return JSONResponse({"error": str(exc)}, status_code=403)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def groups_sync_kpkgs_ep(request: Request):
        gid = str(request.path_params["group_id"]).strip()
        try:
            res = await asyncio.to_thread(core.mesh_groups.sync_group_kpkgs, core, gid)
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

    return [
        Route("/api/cluster/groups", groups_list_ep, methods=["GET"]),
        Route("/api/cluster/groups", groups_create_ep, methods=["POST"]),
        Route("/api/cluster/groups/{group_id:str}", groups_patch_ep, methods=["PATCH"]),
        Route("/api/cluster/groups/{group_id:str}", groups_delete_ep, methods=["DELETE"]),
        Route("/api/cluster/groups/{group_id:str}/share-kpkg", groups_share_kpkg_ep, methods=["POST"]),
        Route("/api/cluster/groups/{group_id:str}/sync-kpkgs", groups_sync_kpkgs_ep, methods=["POST"]),
    ]
