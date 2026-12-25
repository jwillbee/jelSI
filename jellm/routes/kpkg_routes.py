"""Modular `.kpkg` Portable Knowledge Package HTTP & SSE Routes."""
from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from ..core.logging_utils import log_event
from ..kpkg.auto_builder import (
    append_to_kpkg,
    audit_and_refine_kpkg,
    build_autonomous_kpkg,
    deepen_kpkg,
    plan_kpkg_curriculum,
    read_kpkg_chapters,
    refresh_kpkg_from_web,
    suggest_target_kpkgs,
)
from ..kpkg.package import KpkgSecurityError, compile_kpkg, sha256_file
from ..paths import ADAPTERS_DIR, KPKG_DIR


def _jellm_log() -> logging.Logger:
    return logging.getLogger("jellm")


def build_kpkg_routes(core: Any) -> list[Route]:
    """Return all `/api/kpkg/*` Starlette routes bound to `core`."""

    async def kpkg_plan_ep(request: Request):
        body = await request.json()
        topic = str(body.get("topic", "")).strip()
        depth = str(body.get("depth", "standard")).strip().lower()
        try:
            plan = await asyncio.to_thread(plan_kpkg_curriculum, core, topic, depth)
            return JSONResponse(plan)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def kpkg_auto_build_stream_ep(request: Request):
        body = await request.json()
        topic = str(body.get("topic", "")).strip()
        if not topic:
            return JSONResponse({"error": "Topic is required to build a Knowledge Pack."}, status_code=400)
        depth = str(body.get("depth", "standard")).strip().lower()
        use_web = bool(body.get("use_web", True))
        use_mesh = bool(body.get("use_mesh", True))
        local_folder = str(body.get("local_folder", "")).strip()
        raw_seeds = body.get("seed_urls")
        if isinstance(raw_seeds, str):
            seed_urls = [u.strip() for u in re.split(r"[\n,\s]+", raw_seeds) if u.strip().startswith(("http://", "https://"))]
        elif isinstance(raw_seeds, list):
            seed_urls = [str(u).strip() for u in raw_seeds if str(u).strip().startswith(("http://", "https://"))]
        else:
            seed_urls = []
        peer_connector_id = str(body.get("peer_connector_id", "")).strip()
        custom_chapters = body.get("custom_chapters") if isinstance(body.get("custom_chapters"), list) else None
        privacy = str(body.get("privacy", "shareable")).strip().lower()

        async def _stream():
            q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _emit(stage: str, pct: int, message: str) -> None:
                loop.call_soon_threadsafe(q.put_nowait, ("progress", {"stage": stage, "pct": pct, "message": message}))

            def _worker() -> None:
                try:
                    log_event("kpkg", "auto_build_start", topic=topic, depth=depth, use_web=use_web)
                    res = build_autonomous_kpkg(
                        core,
                        topic=topic,
                        depth=depth,
                        use_web=use_web,
                        local_folder=local_folder,
                        seed_urls=seed_urls or None,
                        use_mesh=use_mesh,
                        peer_connector_id=peer_connector_id,
                        custom_chapters=custom_chapters,
                        privacy=privacy,
                        on_progress=_emit,
                    )
                    log_event("kpkg", "auto_build_done", filename=res.get("filename"), rigor=res.get("avg_rigor_score"))
                    loop.call_soon_threadsafe(q.put_nowait, ("done", res))
                except Exception as exc:
                    log_event("kpkg", "auto_build_error", level="ERROR", topic=topic, error=str(exc))
                    loop.call_soon_threadsafe(q.put_nowait, ("error", {"error": str(exc)}))
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            threading.Thread(target=_worker, name="jellm-kpkg-autobuild", daemon=True).start()
            while True:
                item = await q.get()
                if item is None:
                    break
                ev, data = item
                yield f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    async def kpkg_suggest_target_ep(request: Request):
        body = await request.json()
        prompt = str(body.get("prompt", ""))
        answer = str(body.get("answer", ""))
        suggestions = await asyncio.to_thread(suggest_target_kpkgs, core, prompt, answer)
        return JSONResponse({"suggestions": suggestions})

    async def kpkg_append_ep(request: Request):
        body = await request.json()
        try:
            res = await asyncio.to_thread(
                append_to_kpkg,
                core,
                title=str(body.get("title", "")),
                content=str(body.get("content", "")),
                source=str(body.get("source", "chat")),
                target_filename=str(body.get("target_filename", "")),
                create_new_name=str(body.get("create_new_name", "")),
                domain=str(body.get("domain", "general")),
                extra_keywords=list(body.get("keywords", [])) if isinstance(body.get("keywords"), list) else None,
            )
            return JSONResponse(res)
        except (ValueError, KpkgSecurityError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": f"Failed to update Knowledge Pack: {exc}"}, status_code=500)

    async def kpkg_chapters_ep(request: Request):
        filename = Path(request.path_params["filename"]).name
        target = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR)) / filename
        if not target.exists():
            return JSONResponse({"error": f"Knowledge Pack '{filename}' not found."}, status_code=404)
        try:
            data = await asyncio.to_thread(read_kpkg_chapters, target)
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def kpkg_download_ep(request: Request):
        filename = Path(request.path_params["filename"]).name
        target = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR)) / filename
        if not target.exists() or target.suffix.lower() != ".kpkg":
            return JSONResponse({"error": f"Knowledge Pack '{filename}' not found."}, status_code=404)
        return FileResponse(
            str(target),
            media_type="application/octet-stream",
            filename=filename,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    async def kpkg_deepen_ep(request: Request):
        filename = Path(request.path_params["filename"]).name
        focus = ""
        try:
            body = await request.json()
            focus = str(body.get("focus", "") or "").strip()
        except Exception:
            pass
        try:
            res = await asyncio.to_thread(deepen_kpkg, core, filename, focus)
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": f"Deepen pack failed: {exc}"}, status_code=500)

    async def kpkg_deepen_stream_ep(request: Request):
        filename = Path(request.path_params["filename"]).name
        focus = ""
        num_modules = 3
        try:
            body = await request.json()
            focus = str(body.get("focus", "") or "").strip()
            if body.get("num_modules"):
                num_modules = max(1, min(5, int(body["num_modules"])))
        except Exception:
            pass

        async def _stream():
            q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _emit(stage: str, pct: int, message: str) -> None:
                loop.call_soon_threadsafe(q.put_nowait, ("progress", {"stage": stage, "pct": pct, "message": message}))

            def _worker() -> None:
                try:
                    log_event("kpkg", "deepen_start", filename=filename, num_modules=num_modules)
                    res = deepen_kpkg(
                        core,
                        filename,
                        focus,
                        num_modules=num_modules,
                        rigor_level="mastery",
                        on_progress=_emit,
                    )
                    log_event("kpkg", "deepen_done", filename=filename, chapters=res.get("chapter_count"))
                    loop.call_soon_threadsafe(q.put_nowait, ("done", res))
                except Exception as exc:
                    log_event("kpkg", "deepen_error", level="ERROR", filename=filename, error=str(exc))
                    loop.call_soon_threadsafe(q.put_nowait, ("error", {"error": str(exc)}))
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            threading.Thread(target=_worker, name="jellm-kpkg-deepen", daemon=True).start()
            while True:
                item = await q.get()
                if item is None:
                    break
                ev, data = item
                yield f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    async def kpkg_refine_ep(request: Request):
        filename = Path(request.path_params["filename"]).name
        peer_id = ""
        try:
            body = await request.json()
            peer_id = str(body.get("peer_connector_id", "") or "").strip()
        except Exception:
            pass
        try:
            res = await asyncio.to_thread(audit_and_refine_kpkg, core, filename, peer_connector_id=peer_id)
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": f"Self-audit refine failed: {exc}"}, status_code=500)

    async def kpkg_refine_stream_ep(request: Request):
        filename = Path(request.path_params["filename"]).name
        peer_id = ""
        try:
            body = await request.json()
            peer_id = str(body.get("peer_connector_id", "") or "").strip()
        except Exception:
            pass

        async def _stream():
            q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _emit(stage: str, pct: int, message: str) -> None:
                loop.call_soon_threadsafe(q.put_nowait, ("progress", {"stage": stage, "pct": pct, "message": message}))

            def _worker() -> None:
                try:
                    log_event("kpkg", "refine_start", filename=filename)
                    res = audit_and_refine_kpkg(core, filename, peer_connector_id=peer_id, on_progress=_emit)
                    log_event("kpkg", "refine_done", filename=filename, rigor_after=res.get("rigor_after"))
                    loop.call_soon_threadsafe(q.put_nowait, ("done", res))
                except Exception as exc:
                    log_event("kpkg", "refine_error", level="ERROR", filename=filename, error=str(exc))
                    loop.call_soon_threadsafe(q.put_nowait, ("error", {"error": str(exc)}))
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            threading.Thread(target=_worker, name="jellm-kpkg-refine", daemon=True).start()
            while True:
                item = await q.get()
                if item is None:
                    break
                ev, data = item
                yield f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    async def kpkg_refresh_ep(request: Request):
        filename = Path(request.path_params["filename"]).name
        try:
            res = await asyncio.to_thread(refresh_kpkg_from_web, core, filename)
            return JSONResponse(res)
        except PermissionError as exc:
            return JSONResponse({"error": str(exc)}, status_code=403)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": f"Refresh failed: {exc}"}, status_code=500)

    async def kpkg_list(_request: Request):
        trained_map = core.get_trained_kpkg_map()
        pkgs = core.kpkg.list_packages()
        for p in pkgs:
            is_mounted = bool(p.get("mounted"))
            p["active"] = is_mounted
            pid = str(p.get("package_id", ""))
            sha = str(p.get("sha256", ""))
            p["trained"] = bool(pid and sha and trained_map.get(pid) == sha)
        return JSONResponse({"packages": pkgs})

    async def kpkg_compile_ep(request: Request):
        body = await request.json()
        pkg_id = str(body.get("package_id", "")).strip()
        name = str(body.get("name", "")).strip() or pkg_id
        desc = str(body.get("description", "")).strip()
        domain = str(body.get("domain", "general")).strip() or "general"
        privacy = str(body.get("privacy", "shareable")).strip()
        kws_raw = body.get("trigger_keywords", "")
        kws = [k.strip() for k in (kws_raw.split(",") if isinstance(kws_raw, str) else kws_raw) if k.strip()]

        include_grounding = bool(body.get("include_grounding", True))
        extra_text = str(body.get("text", "")).strip()
        docs: list[dict[str, Any]] = []
        if include_grounding:
            for d in core.grounding.list_documents():
                if d["enabled"]:
                    chunks = core.grounding.list_chunks(d["id"])
                    if chunks:
                        docs.append(
                            {
                                "title": d["title"],
                                "source": d["source"],
                                "text": "\n\n".join(c["content"] for c in chunks),
                            }
                        )
        if extra_text:
            docs.append({"title": f"{name} Corpus", "source": "manual", "text": extra_text})
        raw_docs = body.get("documents")
        if isinstance(raw_docs, list):
            for idx_d, d_item in enumerate(raw_docs):
                if isinstance(d_item, dict) and str(d_item.get("text", "")).strip():
                    docs.append({
                        "title": str(d_item.get("title") or f"{name} Document {idx_d + 1}").strip(),
                        "source": str(d_item.get("source") or "api").strip(),
                        "text": str(d_item.get("text", "")).strip(),
                    })

        lora_name = str(body.get("lora_filename", "")).strip()
        lora_path = (ADAPTERS_DIR / Path(lora_name).name) if lora_name else None

        sanity_checks = []
        if body.get("include_sanity_checks", True):
            for c in core.eval_bench.list_cases()[:5]:
                if c.get("expected_keywords"):
                    sanity_checks.append({"query": c["prompt"], "expect_substring": c["expected_keywords"][0]})

        base_sha = ""
        if bool(body.get("bind_base_model_sha256", False)):
            active_gguf = core.config.section("model").get("active_gguf", "")
            mpath = core.resolve_active_model_path(active_gguf)
            if mpath and mpath.exists():
                base_sha = await asyncio.to_thread(sha256_file, mpath)

        out_path = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR)) / f"{Path(pkg_id or name or 'package').name}.kpkg"
        raw_records = body.get("records") if isinstance(body.get("records"), list) else None
        version = str(body.get("version") or "1.0.0").strip()
        tlp = str(body.get("tlp") or "TLP:CLEAR").strip()
        feed_url = str(body.get("feed_url") or "").strip()
        try:
            compiled = await asyncio.to_thread(
                compile_kpkg,
                out_path,
                pkg_id or name,
                name,
                desc,
                core.identity,
                docs or None,
                lora_path,
                None,
                kws,
                core.config.section("model").get("active_gguf", "qwen2.5-3b"),
                base_sha,
                sanity_checks or None,
                domain,
                privacy,
                records=raw_records,
                version=version,
                tlp=tlp,
                feed_url=feed_url,
            )
            mounted = core.kpkg.mount_file(Path(compiled["path"]))
            training = None
            try:
                training = await asyncio.to_thread(core.apply_kpkg_training, Path(compiled["path"]), False)
            except Exception as exc:
                _jellm_log().warning("Compile auto-sync warning: %s", exc)
            return JSONResponse({
                "compiled": {k: v for k, v in compiled.items() if k != "manifest"},
                "mounted": mounted,
                "training": training,
            })
        except (ValueError, KpkgSecurityError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def kpkg_upload_ep(request: Request):
        form = await request.form()
        upload = form.get("file")
        if not upload or not hasattr(upload, "read"):
            return JSONResponse({"error": "No .kpkg file provided."}, status_code=400)
        raw = await upload.read()
        fname = getattr(upload, "filename", "package.kpkg")
        kdir = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR))
        try:
            res = await asyncio.to_thread(core.kpkg.import_kpkg_bytes, fname, raw, True)
            imported_file = kdir / Path(res.get("filename", fname)).name
            if imported_file.exists():
                try:
                    res["training"] = await asyncio.to_thread(core.apply_kpkg_training, imported_file, False)
                    res["trained"] = True
                except Exception as exc:
                    _jellm_log().warning("Upload auto-sync warning: %s", exc)
            res["active"] = bool(res.get("mounted", True))
            return JSONResponse(res)
        except (KpkgSecurityError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def kpkg_toggle_ep(request: Request):
        body = await request.json()
        active = bool(body.get("active", True))
        fname = Path(str(body.get("filename", ""))).name
        pkg_id = str(body.get("package_id", "")).strip()
        kdir = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR))
        if active:
            if not fname:
                return JSONResponse({"error": "filename is required to activate a Knowledge Pack."}, status_code=400)
            target = kdir / fname
            if not target.exists():
                return JSONResponse({"error": f"Knowledge Pack not found: {fname}"}, status_code=404)
            try:
                info = core.kpkg.mount_file(target)
                train_res = await asyncio.to_thread(core.apply_kpkg_training, target, False)
                info["active"] = True
                info["trained"] = True
                info["training"] = train_res
                return JSONResponse(info)
            except Exception as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
        else:
            if not pkg_id and fname:
                for p in core.kpkg.list_packages():
                    if p.get("filename") == fname:
                        pkg_id = str(p.get("package_id", ""))
                        break
            ok = core.kpkg.unmount(pkg_id) if pkg_id else False
            return JSONResponse({"active": False, "unmounted": ok, "package_id": pkg_id})

    async def kpkg_mount_ep(request: Request):
        body = await request.json()
        fname = Path(str(body.get("filename", ""))).name
        target = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR)) / fname
        try:
            res = core.kpkg.mount_file(target)
            try:
                res["training"] = await asyncio.to_thread(core.apply_kpkg_training, target, False)
                res["trained"] = True
            except Exception as exc:
                _jellm_log().warning("Mount auto-sync warning: %s", exc)
            res["active"] = True
            return JSONResponse(res)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def kpkg_unmount_ep(request: Request):
        body = await request.json()
        ok = core.kpkg.unmount(str(body.get("package_id", "")))
        return JSONResponse({"unmounted": ok, "active": False})

    async def kpkg_delete_ep(request: Request):
        fname = request.path_params["filename"]
        return JSONResponse({"deleted": core.kpkg.delete_package(fname)})

    async def kpkg_route_test_ep(request: Request):
        body = await request.json()
        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            return JSONResponse({"error": "Prompt is required."}, status_code=400)
        routed = core.kpkg.route_and_retrieve(prompt, top_k=4)
        routed["suggested_peers"] = core.mesh.find_matching_peers(prompt)
        return JSONResponse(routed)

    async def kpkg_apply_training_ep(request: Request):
        body = await request.json()
        filename = str(body.get("filename", "")).strip()
        if not filename:
            return JSONResponse({"error": "filename is required."}, status_code=400)
        pkg_path = Path(getattr(core.kpkg, "kpkg_dir", KPKG_DIR)) / Path(filename).name
        if not pkg_path.exists():
            return JSONResponse({"error": f"Package not found: {filename}"}, status_code=404)
        try:
            res = await asyncio.to_thread(core.apply_kpkg_training, pkg_path, True)
            return JSONResponse(res)
        except (ValueError, KpkgSecurityError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            _jellm_log().exception("kpkg_apply_training failed for %s", filename)
            return JSONResponse({"error": f"Failed to sync Knowledge Pack: {exc}"}, status_code=500)

    async def kpkg_records_lookup_ep(request: Request):
        body = await request.json()
        hits = core.kpkg.lookup_records(
            value=str(body.get("value") or ""),
            record_type=str(body.get("record_type") or body.get("type") or ""),
            tag=str(body.get("tag") or ""),
            min_confidence=int(body.get("min_confidence") or 0),
            max_tlp=str(body.get("max_tlp") or "TLP:RED"),
            allowed_package_ids=list(body["package_ids"]) if isinstance(body.get("package_ids"), list) else None,
            limit=int(body.get("limit") or 50),
        )
        return JSONResponse({"count": len(hits), "records": hits})

    async def kpkg_records_enrich_ep(request: Request):
        body = await request.json()
        text = str(body.get("text") or "")
        if not text.strip():
            return JSONResponse({"error": "text is required for indicator enrichment."}, status_code=400)
        res = core.kpkg.extract_and_lookup_indicators(
            text,
            max_tlp=str(body.get("max_tlp") or "TLP:RED"),
            allowed_package_ids=list(body["package_ids"]) if isinstance(body.get("package_ids"), list) else None,
        )
        return JSONResponse(res)

    async def kpkg_feeds_list_ep(_request: Request):
        return JSONResponse({"feeds": core.kpkg_feeds.list_feeds()})

    async def kpkg_feeds_add_ep(request: Request):
        body = await request.json()
        try:
            rec = core.kpkg_feeds.add_feed(
                name=str(body.get("name") or ""),
                source_type=str(body.get("source_type") or "url"),
                url=str(body.get("url") or ""),
                peer_node_id=str(body.get("peer_node_id") or ""),
                package_id=str(body.get("package_id") or ""),
                expected_author_pubkey_b64=str(body.get("expected_author_pubkey_b64") or ""),
                auto_update=bool(body.get("auto_update", True)),
            )
            return JSONResponse(rec)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def kpkg_feeds_delete_ep(request: Request):
        fid = str(request.path_params["feed_id"]).strip()
        return JSONResponse({"deleted": core.kpkg_feeds.remove_feed(fid), "feed_id": fid})

    async def kpkg_feeds_sync_ep(request: Request):
        fid = str(request.path_params["feed_id"]).strip()
        try:
            res = await asyncio.to_thread(core.kpkg_feeds.sync_feed, core, fid)
            return JSONResponse(res)
        except (PermissionError, KpkgSecurityError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=403)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": f"Feed sync failed: {exc}"}, status_code=502)

    return [
        Route("/api/kpkg/list", kpkg_list, methods=["GET"]),
        Route("/api/kpkg/records/lookup", kpkg_records_lookup_ep, methods=["POST"]),
        Route("/api/kpkg/records/enrich", kpkg_records_enrich_ep, methods=["POST"]),
        Route("/api/kpkg/feeds", kpkg_feeds_list_ep, methods=["GET"]),
        Route("/api/kpkg/feeds", kpkg_feeds_add_ep, methods=["POST"]),
        Route("/api/kpkg/feeds/{feed_id:str}", kpkg_feeds_delete_ep, methods=["DELETE"]),
        Route("/api/kpkg/feeds/{feed_id:str}/sync", kpkg_feeds_sync_ep, methods=["POST"]),
        Route("/api/kpkg/plan", kpkg_plan_ep, methods=["POST"]),
        Route("/api/kpkg/auto-build/stream", kpkg_auto_build_stream_ep, methods=["POST"]),
        Route("/api/kpkg/suggest-target", kpkg_suggest_target_ep, methods=["POST"]),
        Route("/api/kpkg/append", kpkg_append_ep, methods=["POST"]),
        Route("/api/kpkg/compile", kpkg_compile_ep, methods=["POST"]),
        Route("/api/kpkg/upload", kpkg_upload_ep, methods=["POST"]),
        Route("/api/kpkg/toggle", kpkg_toggle_ep, methods=["POST"]),
        Route("/api/kpkg/mount", kpkg_mount_ep, methods=["POST"]),
        Route("/api/kpkg/unmount", kpkg_unmount_ep, methods=["POST"]),
        Route("/api/kpkg/route-test", kpkg_route_test_ep, methods=["POST"]),
        Route("/api/kpkg/apply-training", kpkg_apply_training_ep, methods=["POST"]),
        Route("/api/kpkg/{filename:str}/chapters", kpkg_chapters_ep, methods=["GET"]),
        Route("/api/kpkg/{filename:str}/download", kpkg_download_ep, methods=["GET"]),
        Route("/api/kpkg/{filename:str}/refresh", kpkg_refresh_ep, methods=["POST"]),
        Route("/api/kpkg/{filename:str}/deepen", kpkg_deepen_ep, methods=["POST"]),
        Route("/api/kpkg/{filename:str}/deepen/stream", kpkg_deepen_stream_ep, methods=["POST"]),
        Route("/api/kpkg/{filename:str}/refine", kpkg_refine_ep, methods=["POST"]),
        Route("/api/kpkg/{filename:str}/refine/stream", kpkg_refine_stream_ep, methods=["POST"]),
        Route("/api/kpkg/{filename:str}", kpkg_delete_ep, methods=["DELETE"]),
    ]
