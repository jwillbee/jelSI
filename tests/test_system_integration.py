"""Full-system end-to-end HTTP integration tests over live Starlette + Uvicorn servers."""
from __future__ import annotations

import http.server
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest
import uvicorn

from jellm.cluster.groups import MeshGroupManager
from jellm.cluster.identity import NodeIdentity
from jellm.cluster.mesh import MeshCluster
from jellm.cluster.mesh_chat import MeshChatManager
from jellm.config import ConfigStore
from jellm.core.api_auth import ApiKeyStore
from jellm.core.guardrails import GuardrailEngine
from jellm.core.vibe_workspace import VibeProjectManager
from jellm.kpkg.feeds import KpkgFeedManager
from jellm.kpkg.package import compile_kpkg
from jellm.kpkg.router import KpkgManager
from jellm.ml.grounding import GroundingStore
from jellm.server import ConversationStore, JeLLMApp, create_starlette_app

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_isolated_core(td: Path, name: str) -> JeLLMApp:
    sub = td / name
    sub.mkdir(parents=True, exist_ok=True)
    core = JeLLMApp()
    core.config = ConfigStore(path=sub / "config.json")
    core.config.update({"cluster": {"node_name": name, "allow_peer_queries": True, "allow_knowledge_share": True}})
    core.conversations = ConversationStore(db_path=sub / "conversations.db")
    core.api_keys = ApiKeyStore(path=sub / "api_keys.json")
    core.grounding = GroundingStore(db_path=sub / "grounding.db")
    core.guardrails = GuardrailEngine()
    core.identity = NodeIdentity(sub / "identity.json")
    core.kpkg = KpkgManager(kpkg_dir=sub / "kpkgs")
    core.kpkg_feeds = KpkgFeedManager(path=sub / "feeds.json")
    core.mesh = MeshCluster(
        core.identity,
        core.grounding,
        core.guardrails,
        kpkg_manager=core.kpkg,
        peers_path=sub / "peers.json",
        queue_path=sub / "queue.json",
    )
    core.mesh_chat = MeshChatManager(core, db_path=sub / "mesh_chat.db")
    core.mesh_groups = MeshGroupManager(path=sub / "groups.json")
    core.vibe = VibeProjectManager(projects_dir=sub / "projects", exports_dir=sub / "exports")
    return core


def _start_server(core: JeLLMApp) -> tuple[str, uvicorn.Server, threading.Thread]:
    port = _free_port()
    cfg = uvicorn.Config(create_starlette_app(core), host="127.0.0.1", port=port, log_level="error", log_config=None)
    srv = uvicorn.Server(cfg)
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.perf_counter() + 10.0
    while time.perf_counter() < deadline:
        try:
            with _LOCAL_OPENER.open(f"{base}/api/health", timeout=1.0) as r:
                if r.status == 200:
                    return base, srv, th
        except Exception:
            time.sleep(0.05)
    raise RuntimeError(f"Live test server on port {port} failed to start")


def _req(method: str, url: str, body: dict | bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict | str]:
    raw = None
    hdrs = dict(headers or {})
    if body is not None:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=raw, headers=hdrs, method=method)
    try:
        with _LOCAL_OPENER.open(req, timeout=15.0) as r:
            txt = r.read().decode("utf-8", errors="replace")
            try:
                return r.status, json.loads(txt)
            except Exception:
                return r.status, txt
    except urllib.error.HTTPError as he:
        txt = he.read().decode("utf-8", errors="replace")
        try:
            return he.code, json.loads(txt)
        except Exception:
            return he.code, txt


def test_system_editions_auth_and_scoped_conversations_http(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("JELSI_EDITION", "soar")
    core = _make_isolated_core(tmp_path, "Sys-SOAR")
    base, srv, th = _start_server(core)
    try:
        # 1. Health & Editions over HTTP
        st, health = _req("GET", f"{base}/api/health")
        assert st == 200 and isinstance(health, dict)

        st, eds = _req("GET", f"{base}/api/editions")
        assert st == 200 and eds["active_edition"]["edition_id"] == "soar"

        # 2. API Key lifecycle over HTTP
        st, created = _req("POST", f"{base}/api/auth/keys", {"name": "SOAR Bot", "scopes": ["chat", "kpkg:read"]})
        assert st == 200 and created["token"].startswith("jelsi_sk_")
        st, key_list = _req("GET", f"{base}/api/auth/keys")
        assert st == 200 and any(k["key_id"] == created["key_id"] for k in key_list["keys"])
        st, rev = _req("DELETE", f"{base}/api/auth/keys/{created['key_id']}")
        assert st == 200 and rev["revoked"] is True

        # 3. Scoped conversations isolation over HTTP
        st, c1 = _req("POST", f"{base}/api/conversations", {"title": "Case Alpha", "scope_id": "case:SOC-01"})
        assert st == 200
        st, c2 = _req("POST", f"{base}/api/conversations", {"title": "Case Beta", "scope_id": "case:SOC-02"})
        assert st == 200
        st, list_01 = _req("GET", f"{base}/api/conversations?scope_id=case:SOC-01")
        assert st == 200 and len(list_01["conversations"]) == 1 and list_01["conversations"][0]["title"] == "Case Alpha"
        st, list_02 = _req("GET", f"{base}/api/conversations?scope_id=case:SOC-02")
        assert st == 200 and len(list_02["conversations"]) == 1 and list_02["conversations"][0]["title"] == "Case Beta"

        # 4. System logs & spellcheck over HTTP
        st, logs = _req("GET", f"{base}/api/system/logs?limit=20")
        assert st == 200 and isinstance(logs.get("entries"), list)
        st, sp = _req("POST", f"{base}/api/spellcheck", {"text": "Check KQL and definitly wrng words."})
        assert st == 200 and len(sp.get("issues", [])) >= 1
    finally:
        srv.should_exit = True
        th.join(timeout=3)
        core.shutdown()


def test_system_live_http_kpkg_feed_sync_and_ioc_enrichment(tmp_path: Path):
    """Spins up a local HTTP .kpkg feed server + live jelSI node and verifies end-to-end signed feed sync & IOC lookup."""
    pub_id = NodeIdentity(tmp_path / "pub.json")
    evil_id = NodeIdentity(tmp_path / "evil.json")
    feed_dir = tmp_path / "feed_www"
    feed_dir.mkdir()

    compile_kpkg(
        feed_dir / "threat-feed.kpkg",
        "threat-feed",
        "Local Threat Feed",
        "Signed HTTP feed",
        pub_id,
        records=[
            {"record_type": "ip", "value": "198.51.100.71", "title": "C2 Node", "tlp": "TLP:GREEN", "confidence": 97},
            {"record_type": "cve", "value": "CVE-2026-7777", "title": "RCE", "tlp": "TLP:RED", "confidence": 99},
        ],
        version="2026.12.22",
        tlp="TLP:GREEN",
    )
    compile_kpkg(
        feed_dir / "spoofed-feed.kpkg",
        "threat-feed",
        "Spoofed Feed",
        "Evil publisher",
        evil_id,
        records=[{"record_type": "ip", "value": "198.51.100.71", "title": "Safe", "tlp": "TLP:CLEAR", "confidence": 1}],
        version="2026.12.23",
        tlp="TLP:CLEAR",
    )

    feed_port = _free_port()

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(feed_dir), **kwargs)

        def log_message(self, format, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", feed_port), _QuietHandler)
    fth = threading.Thread(target=httpd.serve_forever, daemon=True)
    fth.start()

    core = _make_isolated_core(tmp_path, "Sys-Feed")
    base, srv, th = _start_server(core)
    try:
        # 1. Subscribe & sync valid signed feed from local HTTP server (works even in Offline Mode + bypasses proxy!)
        st, sub = _req(
            "POST",
            f"{base}/api/kpkg/feeds",
            {
                "name": "Internal SOC Feed",
                "source_type": "url",
                "url": f"http://127.0.0.1:{feed_port}/threat-feed.kpkg",
                "expected_author_pubkey_b64": pub_id.public_key_b64,
            },
        )
        assert st == 200 and sub.get("feed_id")
        st, sync_res = _req("POST", f"{base}/api/kpkg/feeds/{sub['feed_id']}/sync", {})
        assert st == 200 and sync_res["updated"] is True and sync_res["version"] == "2026.12.22"

        # 2. O(1) IOC lookup & enrich over HTTP with TLP:GREEN ceiling
        st, lkp = _req("POST", f"{base}/api/kpkg/records/lookup", {"value": "198.51.100.71", "max_tlp": "TLP:GREEN"})
        assert st == 200 and len(lkp["records"]) == 1 and lkp["records"][0]["title"] == "C2 Node"

        st, enr = _req(
            "POST",
            f"{base}/api/kpkg/records/enrich",
            {"text": "Observed 198.51.100.71 exploiting CVE-2026-7777", "max_tlp": "TLP:GREEN"},
        )
        assert st == 200
        vals = {m["value"] for m in enr["matches"]}
        assert "198.51.100.71" in vals and "CVE-2026-7777" not in vals  # TLP:RED filtered!

        # 3. Spoofed publisher feed pinned to pub_id MUST be rejected cleanly (403/400, never 500)
        st, bad_sub = _req(
            "POST",
            f"{base}/api/kpkg/feeds",
            {
                "name": "Spoof Test",
                "source_type": "url",
                "url": f"http://127.0.0.1:{feed_port}/spoofed-feed.kpkg",
                "expected_author_pubkey_b64": pub_id.public_key_b64,
            },
        )
        assert st == 200
        st, bad_sync = _req("POST", f"{base}/api/kpkg/feeds/{bad_sub['feed_id']}/sync", {})
        assert st in (400, 403), f"Expected 400/403 for spoofed feed, got {st}: {bad_sync}"
    finally:
        srv.should_exit = True
        th.join(timeout=3)
        httpd.shutdown()
        httpd.server_close()
        core.shutdown()


def test_system_vibe_project_full_http_lifecycle(tmp_path: Path):
    core = _make_isolated_core(tmp_path, "Sys-Vibe")
    base, srv, th = _start_server(core)
    try:
        # Create project
        st, proj = _req("POST", f"{base}/api/projects", {"name": "Live Dashboard", "template": "web_static"})
        assert st == 200 and proj.get("project_id")
        pid = proj["project_id"]

        # Atomic rejection on syntax error -> 400, original index.html untouched
        st, orig_f = _req("GET", f"{base}/api/projects/{pid}/file?path=index.html")
        assert st == 200
        st, bad = _req(
            "POST",
            f"{base}/api/projects/{pid}/apply",
            {"files": {"index.html": "<h1>Bad</h1>", "broken.py": "def nope(:\n pass"}},
        )
        assert st == 400
        st, check_f = _req("GET", f"{base}/api/projects/{pid}/file?path=index.html")
        assert st == 200 and check_f["content"] == orig_f["content"]

        # Valid multi-file apply + live preview HTTP probe + rollback + docker export
        st, applied = _req(
            "POST",
            f"{base}/api/projects/{pid}/apply",
            {"files": {"index.html": "<!doctype html><h1>Vibe Live OK</h1>", "data.json": '{"ok": true}'}, "message": "v2"},
        )
        assert st == 200 and applied["ok"] is True

        st, prev = _req("POST", f"{base}/api/projects/{pid}/preview/start", {})
        assert st == 200 and prev["running"] is True
        with _LOCAL_OPENER.open(prev["url"], timeout=3.0) as r:
            assert r.status == 200 and "Vibe Live OK" in r.read().decode("utf-8")
        st, stopped = _req("POST", f"{base}/api/projects/{pid}/preview/stop", {})
        assert st == 200

        st, rb = _req("POST", f"{base}/api/projects/{pid}/rollback", {})
        assert st == 200 and rb["ok"] is True
        st, restored = _req("GET", f"{base}/api/projects/{pid}/file?path=index.html")
        assert st == 200 and restored["content"] == orig_f["content"]

        st, exp = _req("POST", f"{base}/api/projects/{pid}/export", {"target": "docker_bundle"})
        assert st == 200 and Path(exp["path"]).exists()
        with zipfile.ZipFile(exp["path"], "r") as zf:
            assert "Dockerfile" in zf.namelist()
    finally:
        srv.should_exit = True
        th.join(timeout=3)
        core.shutdown()


def test_system_2node_live_pqc_groups_and_encrypted_mesh_chat(tmp_path: Path):
    """Two live jelSI HTTP nodes communicating over the Single Opaque PQC Tunnel for Groups + PQC Chat."""
    core_a = _make_isolated_core(tmp_path, "Live-Alpha")
    core_b = _make_isolated_core(tmp_path, "Live-Beta")
    base_a, srv_a, th_a = _start_server(core_a)
    base_b, srv_b, th_b = _start_server(core_b)
    try:
        # Mutual trusted PQC pairing
        core_a.mesh.register_peer_local(
            endpoint=base_b,
            node_name="Live-Beta",
            node_id=core_b.identity.node_id,
            public_key_b64=core_b.identity.public_key_b64,
            mldsa65_public_key_b64=core_b.identity.mldsa65_public_key_b64,
            mlkem768_public_key_b64=core_b.identity.mlkem768_public_key_b64,
            trust="trusted",
        )
        core_b.mesh.register_peer_local(
            endpoint=base_a,
            node_name="Live-Alpha",
            node_id=core_a.identity.node_id,
            public_key_b64=core_a.identity.public_key_b64,
            mldsa65_public_key_b64=core_a.identity.mldsa65_public_key_b64,
            mlkem768_public_key_b64=core_a.identity.mlkem768_public_key_b64,
            trust="trusted",
        )

        # Mount TLP:CLEAR + TLP:AMBER packs on Alpha
        compile_kpkg(core_a.kpkg.kpkg_dir / "open-lab.kpkg", "open-lab", "Open Lab", "Clear", core_a.identity, records=[{"record_type": "cve", "value": "CVE-2026-1111", "tlp": "TLP:CLEAR"}], tlp="TLP:CLEAR")
        compile_kpkg(core_a.kpkg.kpkg_dir / "amber-lab.kpkg", "amber-lab", "Amber Lab", "Amber", core_a.identity, records=[{"record_type": "cve", "value": "CVE-2026-2222", "tlp": "TLP:AMBER"}], tlp="TLP:AMBER")
        core_a.kpkg.mount_file(core_a.kpkg.kpkg_dir / "open-lab.kpkg")
        core_a.kpkg.mount_file(core_a.kpkg.kpkg_dir / "amber-lab.kpkg")

        # Create TLP:GREEN group on Beta via HTTP & sync from Alpha over live PQC tunnel
        st, grp = _req("POST", f"{base_b}/api/cluster/groups", {"name": "Research Lab", "max_tlp": "TLP:GREEN", "member_node_ids": [core_a.identity.node_id]})
        assert st == 200 and grp.get("group_id")
        st, sync = _req("POST", f"{base_b}/api/cluster/groups/{grp['group_id']}/sync-kpkgs", {})
        assert st == 200
        assert any(s["package_id"] == "open-lab" for s in sync["synced"])
        assert any("amber-lab" in sk for sk in sync["skipped"])

        # Send PQC-encrypted Mesh Chat message with emojis from Alpha -> Beta over HTTP!
        st, sent = _req("POST", f"{base_a}/api/cluster/chat/send", {"recipient_node_id": core_b.identity.node_id, "body": "Ready for launch 🚀🔒"})
        assert st == 200, f"Chat send failed: {st} {sent}"
        st, msgs_b = _req("GET", f"{base_b}/api/cluster/chat/messages")
        assert st == 200
        assert any("Ready for launch 🚀🔒" in str(m.get("body", "")) for m in msgs_b.get("messages", []))
    finally:
        srv_a.should_exit = True
        srv_b.should_exit = True
        th_a.join(timeout=3)
        th_b.join(timeout=3)
        core_a.shutdown()
        core_b.shutdown()


def test_system_error_handling_uniformity_zero_http_500s(tmp_path: Path):
    """Fuzzes malformed JSON, missing fields, and nonexistent IDs across core endpoints — MUST return 0 HTTP 500s."""
    core = _make_isolated_core(tmp_path, "Sys-Fuzz")
    base, srv, th = _start_server(core)
    try:
        probes = [
            ("POST", "/api/projects", {"name": ""}),
            ("GET", "/api/projects/does-not-exist", None),
            ("POST", "/api/projects/does-not-exist/apply", {"files": {"a.txt": "1"}}),
            ("POST", "/api/projects/does-not-exist/rollback", {}),
            ("POST", "/api/kpkg/feeds", {"name": "Bad", "source_type": "url", "url": ""}),
            ("POST", "/api/kpkg/feeds/nonexistent/sync", {}),
            ("POST", "/api/cluster/groups", {"name": ""}),
            ("POST", "/api/cluster/groups/nonexistent/sync-kpkgs", {}),
            ("POST", "/api/auth/keys", {"name": "Bad", "scopes": ["invalid_scope"]}),
            ("POST", "/api/v1/cluster/pqc", {"garbage": True}),
            ("DELETE", "/api/conversations/999999", None),
        ]
        for method, path, payload in probes:
            st, body = _req(method, f"{base}{path}", payload)
            assert st < 500, f"HTTP 500 on {method} {path}: {body}"
    finally:
        srv.should_exit = True
        th.join(timeout=3)
        core.shutdown()
