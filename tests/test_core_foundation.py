"""Fast (<2s) Foundation Tests for jelSI Core: Config Migrations, SQLite Schema Versioning,
Structured Rotating Logs, and Modular Route Builders."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from jellm.config import CONFIG_SCHEMA_VERSION, ConfigStore
from jellm.core.logging_utils import log_event, read_recent_logs
from jellm.server import ConversationStore


def test_config_schema_migration_and_defaults(tmp_path: Path):
    cfg_path = tmp_path / "config.json"
    # Simulate a legacy v0 config with old branding & agent.max_steps=4
    cfg_path.write_text(
        json.dumps({
            "app": {"name": "jelLM", "code_workspace_dir": "C:/repo/jeLLM"},
            "agent": {"max_steps": 4, "workspace_dir": ""},
            "model": {"assistant_name": "jelLM", "system_prompt": "You are jelLM (the jel Language Model)."},
        }),
        encoding="utf-8",
    )
    store = ConfigStore(path=cfg_path)
    data = store.get()
    assert data["schema_version"] == CONFIG_SCHEMA_VERSION
    assert data["app"]["name"] == "jelSI"
    assert data["app"]["edition"] == "core"
    assert data["agent"]["max_steps"] == 15
    assert data["agent"]["workspace_dir"] == "C:/repo/jeLLM"
    assert "jel Synaptic Intelligence" in data["model"]["system_prompt"]

    # Saved file on disk should persist migrated schema_version
    persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == CONFIG_SCHEMA_VERSION


def test_conversation_db_user_version_and_scope_id_migration(tmp_path: Path):
    db_path = tmp_path / "conversations.db"
    store = ConversationStore(db_path=db_path)
    c = store.create("Test Session")
    assert c["id"] >= 1
    with sqlite3.connect(str(db_path)) as conn:
        uv = conn.execute("PRAGMA user_version").fetchone()[0]
        cols = [r[1] for r in conn.execute("PRAGMA table_info(conversations)").fetchall()]
    assert uv >= 2
    assert "scope_id" in cols and "summary" in cols


def test_structured_rotating_local_logger(tmp_path: Path):
    log_path = tmp_path / "logs" / "jelsi.log"
    log_event("kpkg", "build_start", log_path=log_path, topic="KQL")
    log_event("pqc_tunnel", "rejected", level="WARNING", log_path=log_path, sender_id="rogue-1")
    log_event("kpkg", "build_done", log_path=log_path, rigor=94)

    all_entries = read_recent_logs(limit=50, log_path=log_path)
    assert len(all_entries) == 3
    assert all_entries[1]["level"] == "WARNING"
    assert all_entries[1]["data"]["sender_id"] == "rogue-1"

    kpkg_only = read_recent_logs(limit=50, category="kpkg", log_path=log_path)
    assert len(kpkg_only) == 2
    assert kpkg_only[0]["event"] == "build_start"
    assert kpkg_only[1]["data"]["rigor"] == 94


def test_edition_manifest_discovery_and_activation(tmp_path: Path):
    from jellm.editions import get_active_edition, load_editions

    ed_dir = tmp_path / "editions"
    ed_dir.mkdir()
    (ed_dir / "medical-lab.json").write_text(
        json.dumps({
            "edition_id": "medical-lab",
            "display_name": "jelSI · BioLab",
            "subtitle": "Clinical Literature Assistant",
            "enabled_tabs": ["chat", "kpkg", "settings"],
            "enabled_tool_groups": ["core", "kpkg", "citations"],
            "system_prompt_overlay": "EDITION PROFILE (BioLab): Cite PMIDs.",
        }),
        encoding="utf-8",
    )
    all_eds = load_editions(custom_dir=ed_dir)
    assert {"core", "soar", "vibe", "research", "medical-lab"}.issubset(all_eds.keys())
    assert all_eds["soar"].is_builtin is True
    assert "IOCs" in all_eds["soar"].system_prompt_overlay
    bio = get_active_edition("medical-lab", custom_dir=ed_dir)
    assert bio.display_name == "jelSI · BioLab" and bio.is_builtin is False


def _asgi_call(app, method: str, path: str, body: dict | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    import asyncio

    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    hdr_list = [(b"content-type", b"application/json")]
    for k, v in (headers or {}).items():
        hdr_list.append((k.lower().encode("latin-1"), v.encode("latin-1")))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": hdr_list,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8420),
    }
    sent = {"body": False}
    status_box = {"code": 500}
    chunks: list[bytes] = []

    async def receive():
        if not sent["body"]:
            sent["body"] = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg["type"] == "http.response.start":
            status_box["code"] = int(msg["status"])
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    asyncio.run(app(scope, receive, send))
    raw_resp = b"".join(chunks).decode("utf-8", errors="ignore")
    try:
        parsed = json.loads(raw_resp) if raw_resp else {}
    except Exception:
        parsed = {"raw": raw_resp}
    return status_box["code"], parsed


def test_scoped_api_key_auth_and_isolated_case_sessions(tmp_path: Path):
    from jellm.core.api_auth import ApiKeyStore
    from jellm.server import JeLLMApp, create_starlette_app

    core = JeLLMApp()
    core.config = ConfigStore(path=tmp_path / "cfg.json")
    core.conversations = ConversationStore(db_path=tmp_path / "conv.db")
    core.api_keys = ApiKeyStore(path=tmp_path / "api_keys.json")

    try:
        # 1. Edition switching & prompt overlay
        core.config.update({"app": {"edition": "soar"}})
        assert core.get_active_edition().edition_id == "soar"
        assert "EDITION PROFILE (jelSI-SOAR)" in core._build_static_system_prompt()

        # 2. Scoped API key creation — plaintext token MUST NOT appear on disk!
        created = core.api_keys.create_key(
            name="jelSOAR-Case-1042",
            scopes=["chat", "kpkg:read"],
            scope_id="case-1042",
        )
        token = created["token"]
        assert token.startswith("jelsi_sk_")
        raw_disk = (tmp_path / "api_keys.json").read_text(encoding="utf-8")
        assert token not in raw_disk

        # Enable hardened loopback auth to test full middleware enforcement
        core.config.update({"api": {"require_auth_on_loopback": True}})
        app = create_starlette_app(core)

        # /api/health stays public & reports active edition
        st, h = _asgi_call(app, "GET", "/api/health")
        assert st == 200 and h["edition"] == "soar"

        # Unauthenticated call to /api/conversations -> 401
        assert _asgi_call(app, "GET", "/api/conversations")[0] == 401
        # Invalid token -> 401
        assert _asgi_call(app, "GET", "/api/conversations", headers={"Authorization": "Bearer jelsi_sk_invalid"})[0] == 401
        # Valid chat-scoped token calling admin endpoint /api/config -> 403
        assert _asgi_call(app, "GET", "/api/config", headers={"Authorization": f"Bearer {token}"})[0] == 403

        # 3. Case-scoped conversation isolation!
        core.conversations.create("Case 1043 Secret", scope_id="case-1043")
        st_c, r_create = _asgi_call(
            app,
            "POST",
            "/api/conversations",
            body={"title": "Case 1042 Triage", "scope_id": "case-9999"},  # bound key MUST force case-1042!
            headers={"Authorization": f"Bearer {token}"},
        )
        assert st_c == 200 and r_create["scope_id"] == "case-1042"

        st_l, r_list = _asgi_call(app, "GET", "/api/conversations", headers={"Authorization": f"Bearer {token}"})
        assert st_l == 200
        titles = [c["title"] for c in r_list["conversations"]]
        assert titles == ["Case 1042 Triage"]
        assert "Case 1043 Secret" not in titles
    finally:
        core.shutdown()

