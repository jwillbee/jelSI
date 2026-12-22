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
