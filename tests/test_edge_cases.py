"""Deep unit & boundary edge-case tests across jelSI core subsystems."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


def test_logging_utils_concurrent_writes_malformed_tolerance_and_handle_close(tmp_path: Path):
    from jellm.core.logging_utils import close_jelsi_loggers, log_event, read_recent_logs

    log_file = tmp_path / "jelsi_test.log"

    def _write(i: int) -> None:
        log_event("unit_test", f"evt_{i}", idx=i, log_path=log_file)

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_write, range(48)))
        # Append a corrupted non-JSON line to ensure read_recent_logs tolerates it gracefully
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write("{corrupted_json_line_not_valid\n")
        entries = read_recent_logs(limit=100, log_path=log_file)
        assert len(entries) >= 48
        assert all(isinstance(e, dict) for e in entries)
    finally:
        close_jelsi_loggers()
    # Must unlink cleanly on Windows without WinError 32
    log_file.unlink()
    assert not log_file.exists()


def test_editions_custom_overlay_corrupt_json_and_unknown_fallback(tmp_path: Path, monkeypatch):
    from jellm.editions import get_active_edition, load_editions

    ed_dir = tmp_path / "editions"
    ed_dir.mkdir()
    # Valid custom edition overlay
    (ed_dir / "cyber_lab.json").write_text(
        json.dumps({
            "edition_id": "cyber_lab",
            "display_name": "jelSI Cyber Lab",
            "subtitle": "Custom SOC Lab",
            "description": "Custom SOC Lab Edition",
            "default_theme": "midnight",
        }),
        encoding="utf-8",
    )
    # Corrupt JSON file must be ignored gracefully without crashing load_editions()
    (ed_dir / "broken.json").write_text("{not valid json", encoding="utf-8")

    eds = load_editions(custom_dir=ed_dir)
    assert "core" in eds and "soar" in eds and "vibe" in eds and "research" in eds
    assert "cyber_lab" in eds and eds["cyber_lab"].display_name == "jelSI Cyber Lab"

    active = get_active_edition("nonexistent_edition_xyz", custom_dir=ed_dir)
    assert active.edition_id == "core"

    active_custom = get_active_edition("cyber_lab", custom_dir=ed_dir)
    assert active_custom.edition_id == "cyber_lab"


def test_api_auth_concurrent_lifecycle_and_malformed_tokens(tmp_path: Path):
    from jellm.core.api_auth import ApiKeyStore

    store = ApiKeyStore(path=tmp_path / "keys.json")
    # Reject invalid scopes & malformed tokens
    with pytest.raises(ValueError):
        store.create_key("Bad Scope", scopes=["not_a_real_scope"])
    assert store.verify_token("") is None
    assert store.verify_token("wrong_prefix_123456") is None
    assert store.verify_token("jelsi_sk_invalid_random_token") is None

    created: list[dict] = []

    def _mk(i: int) -> dict:
        return store.create_key(f"worker-{i}", scopes=["chat", "kpkg:read"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        created = list(pool.map(_mk, range(12)))

    assert len(store.list_keys()) == 12
    # Concurrent verification
    def _verify(rec: dict) -> bool:
        ok_chat = store.verify_token(rec["token"], required_scope="chat") is not None
        no_admin = store.verify_token(rec["token"], required_scope="admin") is None
        return ok_chat and no_admin

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_verify, created))
    assert all(results)

    # Revoke half, verify revoked fail and remaining succeed
    for rec in created[:6]:
        assert store.revoke_key(rec["key_id"]) is True
    for rec in created[:6]:
        assert store.verify_token(rec["token"]) is None
    for rec in created[6:]:
        assert store.verify_token(rec["token"], required_scope="kpkg:read") is not None


def test_pqc_bucket_padding_timestamp_skew_and_replay_guard(tmp_path: Path):
    from jellm.cluster.identity import NodeIdentity
    from jellm.cluster.pqc import ReplayGuard, pqc_tunnel_open, pqc_tunnel_seal

    id_a = NodeIdentity(tmp_path / "a.json")
    id_b = NodeIdentity(tmp_path / "b.json")

    # 1. Traffic-obfuscation size-bucket padding: two very different small payloads map to identical bucket size
    env_tiny = pqc_tunnel_seal(
        id_a,
        recipient_id=id_b.node_id,
        recipient_mlkem768_pub_b64=id_b.mlkem768_public_key_b64,
        inner_route="/api/v1/cluster/chat/receive",
        inner_payload={"m": "hi"},
    )
    env_med = pqc_tunnel_seal(
        id_a,
        recipient_id=id_b.node_id,
        recipient_mlkem768_pub_b64=id_b.mlkem768_public_key_b64,
        inner_route="/api/v1/cluster/kpkg/catalog",
        inner_payload={"requester_node_id": id_a.node_id, "notes": "A" * 400},
    )
    assert len(env_tiny["envelope"]["ciphertext_b64"]) == len(env_med["envelope"]["ciphertext_b64"])

    # 2. Stale timestamp skew (>300s) MUST be rejected before decryption
    stale = dict(env_tiny)
    stale["ts"] = (datetime.now(timezone.utc) - timedelta(seconds=600)).isoformat()
    with pytest.raises(PermissionError, match="skew"):
        pqc_tunnel_open(
            id_b,
            stale,
            expected_sender_pub_b64=id_a.public_key_b64,
            expected_sender_mldsa65_pub_b64=id_a.mldsa65_public_key_b64,
        )

    # 3. ReplayGuard TTL expiration (minimum TTL floor is 30s)
    rg = ReplayGuard(ttl_seconds=30, max_entries=256)
    assert rg.check_and_record("m1", now_ts=100.0) is True
    assert rg.check_and_record("m1", now_ts=115.0) is False  # replay within 30s TTL
    assert rg.check_and_record("m2", now_ts=101.0) is True
    # Advance past 30s TTL -> m1 is expired and accepted again
    assert rg.check_and_record("m4", now_ts=135.0) is True
    assert rg.check_and_record("m1", now_ts=136.0) is True


def test_kpkg_v2_tlp_hierarchy_unicode_and_ioc_extractor_edges(tmp_path: Path):
    from jellm.cluster.identity import NodeIdentity
    from jellm.kpkg.package import compile_kpkg
    from jellm.kpkg.router import KpkgManager

    ident = NodeIdentity(tmp_path / "k.json")
    mgr = KpkgManager(kpkg_dir=tmp_path / "kpkgs")
    try:
        sha = "a" * 64
        p = mgr.kpkg_dir / "edge-intel.kpkg"
        compile_kpkg(
            p,
            "edge-intel",
            "Edge Intel",
            "Unicode & TLP test",
            ident,
            records=[
                {"record_type": "ip", "value": "198.51.100.88", "title": "C2 Server 🚨", "tlp": "TLP:CLEAR", "confidence": 95},
                {"record_type": "hash", "value": sha, "title": "Dropper SHA256", "tlp": "TLP:GREEN", "confidence": 92},
                {"record_type": "cve", "value": "CVE-2026-4242", "title": "Zero-Day", "tlp": "TLP:AMBER", "confidence": 88},
                {"record_type": "domain", "value": "evil-c2.example.net", "title": "Restricted Domain", "tlp": "TLP:AMBER+STRICT", "confidence": 99},
                {"record_type": "ip", "value": "203.0.113.200", "title": "Eyes Only", "tlp": "TLP:RED", "confidence": 100},
            ],
            version="2.1.0",
            tlp="TLP:CLEAR",
        )
        mgr.mount_file(p)

        # Empty text returns cleanly with 0 matches
        empty = mgr.extract_and_lookup_indicators("", max_tlp="TLP:RED")
        assert empty["matches"] == []

        # Strict TLP ceiling ladder
        blob = f"IOCs: 198.51.100.88, 198.51.100.88, {sha}, cve-2026-4242, evil-c2.example.net, 203.0.113.200"
        m_clear = {m["value"] for m in mgr.extract_and_lookup_indicators(blob, max_tlp="TLP:CLEAR")["matches"]}
        m_green = {m["value"] for m in mgr.extract_and_lookup_indicators(blob, max_tlp="TLP:GREEN")["matches"]}
        m_amber = {m["value"] for m in mgr.extract_and_lookup_indicators(blob, max_tlp="TLP:AMBER")["matches"]}
        m_red = {m["value"] for m in mgr.extract_and_lookup_indicators(blob, max_tlp="TLP:RED")["matches"]}

        assert m_clear == {"198.51.100.88"}
        assert m_green == {"198.51.100.88", sha}
        assert "CVE-2026-4242" in m_amber and "203.0.113.200" not in m_amber
        assert "203.0.113.200" in m_red
    finally:
        mgr.close_all()


def test_spellcheck_tech_terms_and_code_exclusions():
    from jellm.core.spellcheck import check_text_spelling

    # Technical & cybersecurity terms should NOT be flagged as misspelled
    clean_tech = "Run KQL queries in jelSI using SIEM, SOAR, MISP, PQC, GGUF, and LoRA on https://example.com/api `mySnake_case`."
    res_clean = check_text_spelling(clean_tech)
    flagged_words = {m["word"].lower() for m in res_clean}
    for term in ("kql", "jelsi", "siem", "soar", "misp", "pqc", "gguf", "lora"):
        assert term not in flagged_words

    # Clear misspellings SHOULD be caught with suggestions
    typo = check_text_spelling("This is definitly a recieve seperate problem.")
    assert len(typo) >= 2


def test_config_corrupt_json_recovery_and_migration_idempotency(tmp_path: Path):
    from jellm.config import CONFIG_SCHEMA_VERSION, ConfigStore

    # Corrupt JSON file must recover cleanly to defaults without crashing
    bad_cfg = tmp_path / "corrupt_config.json"
    bad_cfg.write_text("{truncated: [1, 2", encoding="utf-8")
    cs = ConfigStore(path=bad_cfg)
    data = cs.get()
    assert data["schema_version"] == CONFIG_SCHEMA_VERSION
    assert isinstance(data.get("cluster"), dict)

    # Legacy jelLM branding & v1 schema migrate cleanly and idempotently
    leg_cfg = tmp_path / "legacy.json"
    leg_cfg.write_text(json.dumps({"cluster": {"node_name": "jelLM-Local-Node"}, "internet": {"enabled": True}}), encoding="utf-8")
    cs2 = ConfigStore(path=leg_cfg)
    d2 = cs2.get()
    assert d2["schema_version"] == CONFIG_SCHEMA_VERSION
    assert d2["internet"]["enabled"] is True
    assert "jelLM" not in d2["cluster"]["node_name"]
    # Reloading again is idempotent
    cs3 = ConfigStore(path=leg_cfg)
    assert cs3.get()["schema_version"] == CONFIG_SCHEMA_VERSION
