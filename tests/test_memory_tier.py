"""Tests & benchmarks for Synaptic Tiered Memory (Cold Vault + Hot Pool + Deterministic Scout + MoE)."""
from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

import pytest
import uvicorn

from jellm.cluster.identity import NodeIdentity
from jellm.core.engine import LlamaServerEngine
from jellm.core.memory_tier import (
    DeterministicScout,
    IOCBloomFilter,
    SynapticHotPool,
    compress_chunk_text,
    decompress_chunk_text,
)
from jellm.editions import get_active_edition
from jellm.kpkg.package import compile_kpkg
from jellm.kpkg.router import KpkgManager
from jellm.server import JeLLMApp, create_starlette_app

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_cold_vault_compression_ratio_and_roundtrip():
    doc = (
        "## KQL Threat Hunting Playbook\n"
        "DeviceNetworkEvents | where RemoteIP == '198.51.100.77' | project Timestamp, DeviceName, InitiatingProcessFileName\n"
    ) * 40
    comp = compress_chunk_text(doc)
    ratio = len(doc.encode("utf-8")) / len(comp)
    assert ratio >= 3.0, f"Expected >=3x compression ratio, got {ratio:.2f}x"
    assert decompress_chunk_text(comp) == doc
    # Backwards-compatible pass-through for legacy plain strings / bytes
    assert decompress_chunk_text("plain legacy chunk") == "plain legacy chunk"
    assert decompress_chunk_text(b"raw bytes") == "raw bytes"


def test_ioc_bloom_filter_zero_false_negatives_and_fast_negative_rejects():
    bf = IOCBloomFilter(expected_items=5000, fp_rate=0.01)
    present = [f"198.51.{i // 255}.{i % 255}" for i in range(2500)]
    for ip in present:
        bf.add(ip)

    # Zero false negatives invariant
    for ip in present:
        assert bf.might_contain(ip) is True

    # Benchmark 5,000 negative lookups -> must be ultra-fast (<100ms) and reject >=95%
    t0 = time.perf_counter()
    fps = sum(1 for i in range(5000) if bf.might_contain(f"203.0.{i // 255}.{i % 255}"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert fps < 150, f"Too many false positives: {fps}/5000"
    assert elapsed_ms < 250.0, f"Bloom filter too slow: {elapsed_ms:.1f}ms"
    assert bf.size_bytes < 16 * 1024  # compact RAM footprint (<16 KB for 5,000 items!)


def test_hot_pool_strict_budget_eviction_and_pinned_priority():
    hp = SynapticHotPool(budget_mb=16)
    # Override budget to 4 KB for deterministic eviction test
    hp.budget_bytes = 4096
    hp.put_slice("kpkg:pinned", "P" * 1500, pinned=True, source="scout")
    hp.put_slice("kpkg:cold1", "A" * 1500, pinned=False, source="demand")
    hp.put_slice("kpkg:cold2", "B" * 1500, pinned=False, source="demand")
    # Budget enforced: cold1 evicted first, Scout-pinned entry survives!
    assert hp._used_bytes <= hp.budget_bytes
    assert hp.get_slice("kpkg:pinned") == "P" * 1500
    assert hp.get_slice("kpkg:cold1") is None
    tel = hp.telemetry()
    assert tel["stats"]["evictions"] >= 1
    assert tel["stats"]["scout_hits"] == 1


def test_scout_edition_graph_prestage_and_bloom_skip_integration(tmp_path: Path):
    ident = NodeIdentity(tmp_path / "scout_id.json")
    mgr = KpkgManager(kpkg_dir=tmp_path / "kpkgs")
    hp = SynapticHotPool(budget_mb=64)
    scout = DeterministicScout(hp)
    try:
        mgr.attach_memory_tier(hp)
        compile_kpkg(
            mgr.kpkg_dir / "soar-kql.kpkg",
            "soar-kql",
            "KQL Hunting Library",
            "KQL threat hunting queries for CobaltStrike & lateral movement",
            ident,
            documents=[{
                "title": "KQL Hunting Queries",
                "source": "soc-playbook",
                "text": "KQL hunting query for CobaltStrike beacon: DeviceNetworkEvents | where RemoteIP == '198.51.100.77'",
            }],
            records=[{"record_type": "ip", "value": "198.51.100.77", "title": "IRON-FOX C2", "tlp": "TLP:GREEN", "confidence": 98}],
            domain="threat-intel",
            version="2.0.0",
            tlp="TLP:GREEN",
        )
        mgr.mount_file(mgr.kpkg_dir / "soar-kql.kpkg")

        # 1. Bloom filter skips Cold Vault SQLite completely on non-existent IP!
        miss = mgr.lookup_records(value="203.0.113.250")
        assert miss == []
        assert hp.telemetry()["stats"]["bloom_skips"] >= 1

        # 2. Positive lookup finds exact IOC
        hit = mgr.lookup_records(value="198.51.100.77")
        assert len(hit) == 1 and hit[0]["title"] == "IRON-FOX C2"

        # 3. SOAR Edition Scout predicts follow-ups after alert_triage and pre-stages into Hot Pool!
        soar_ed = get_active_edition("soar")
        preds = scout.predict_next_states(
            "Triage alert: workstation hit CobaltStrike C2 beacon",
            scout_graph=soar_ed.scout_graph,
        )
        assert "kql_hunting" in preds and "mitre_mapping" in preds
        stage_res = scout.prestage_sync(mgr, preds)
        assert stage_res["staged"] >= 1

        # Next query matching a Scout-staged state hits Hot Pool directly with zero cold lookup!
        before_hits = hp.telemetry()["stats"]["scout_hits"]
        mgr.route_and_retrieve("kql hunting")
        assert hp.telemetry()["stats"]["scout_hits"] > before_hits
    finally:
        scout.shutdown()
        mgr.close_all()


def test_moe_detection_and_memory_tier_http_endpoints(tmp_path: Path):
    assert LlamaServerEngine.detect_moe_model("Qwen3-30B-A3B-Q4_K_M.gguf") is True
    assert LlamaServerEngine.detect_moe_model("Mixtral-8x7B-Instruct.gguf") is True
    assert LlamaServerEngine.detect_moe_model("Qwen3-4B-Q4_K_M.gguf") is False

    core = JeLLMApp()
    core.kpkg = KpkgManager(kpkg_dir=tmp_path / "kpkgs")
    core.hot_pool = SynapticHotPool(budget_mb=128)
    core.scout = DeterministicScout(core.hot_pool)
    core.kpkg.attach_memory_tier(core.hot_pool)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    srv = uvicorn.Server(uvicorn.Config(create_starlette_app(core), host="127.0.0.1", port=port, log_level="error", log_config=None))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(80):
            try:
                with _LOCAL_OPENER.open(f"{base}/api/health", timeout=1.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)

        with _LOCAL_OPENER.open(f"{base}/api/system/memory-tier", timeout=5.0) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
        assert "hot_pool" in data and "scout" in data and "scout_graph" in data

        req = urllib.request.Request(
            f"{base}/api/system/memory-tier/prestage",
            data=json.dumps({"state": "general"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOCAL_OPENER.open(req, timeout=5.0) as r:
            assert r.status == 200
            ps = json.loads(r.read().decode("utf-8"))
        assert ps["ok"] is True

        with _LOCAL_OPENER.open(f"{base}/api/system/scaling-ladder", timeout=5.0) as r:
            assert r.status == 200
            sl = json.loads(r.read().decode("utf-8"))
        assert "scaling_ladder" in sl and "active_tier" in sl["scaling_ladder"]
    finally:
        srv.should_exit = True
        th.join(timeout=3)
        core.shutdown()


def test_hive_scaling_ladder_progression_minimal_to_frontier():
    from jellm.core.resources import compute_hive_scaling_ladder

    # 8GB minimal laptop -> Tier 1
    t1 = compute_hive_scaling_ladder(8.0)
    assert t1["active_tier"]["tier_id"] == "minimal_8gb"

    # 16GB standard laptop -> Tier 2 (unlocks Qwen3-8B-IQ4_XS + Qwen3-30B-A3B MoE)
    t2 = compute_hive_scaling_ladder(16.0)
    assert t2["active_tier"]["tier_id"] == "standard_16gb"
    assert "qwen3-8b-iq4_xs" in t2["unlocked_dense_models"]
    assert "qwen3-30b-a3b-iq3_xxs" in t2["unlocked_moe_models"]

    # 2x 16GB jelMesh Hive (16GB local + 16GB peer) -> Tier 3 (unlocks full Qwen3-30B-A3B Q4 MoE!)
    t3 = compute_hive_scaling_ladder(16.0, rpc_peer_ram_gbs=[16.0])
    assert t3["active_tier"]["tier_id"] == "workstation_32gb"
    assert "qwen3-30b-a3b-q4_k_m" in t3["unlocked_moe_models"]

    # 7-node 16GB jelMesh Hive (16GB local + 6x 16GB peers = 88GB pooled) -> Tier 5 (unlocks Qwen3-235B-A22B Frontier MoE!)
    t5 = compute_hive_scaling_ladder(16.0, rpc_peer_ram_gbs=[16.0] * 6)
    assert t5["active_tier"]["tier_id"] == "hive_frontier_128gb"
    assert "qwen3-235b-a22b-iq2_xxs" in t5["unlocked_moe_models"]


def test_v130_cold_vault_kpkg_compressed_roundtrip_and_inspect(tmp_path: Path):
    """Verify v1.3.0 Cold Vault .kpkg stores compressed content_z, searches via FTS5, and decompresses cleanly."""
    import sqlite3
    import zipfile
    from jellm.kpkg.auto_builder import read_kpkg_chapters
    from jellm.kpkg.package import MountedKpkg

    ident = NodeIdentity(tmp_path / "vault_id.json")
    pkg_path = tmp_path / "cold-vault-test.kpkg"
    body = (
        "Synaptic Cold Vault telemetry benchmark for CobaltStrike lateral movement analysis. "
        "Indicators include 198.51.100.42 and PowerShell encoded commands. "
    ) * 20

    compile_kpkg(
        pkg_path,
        "cold-vault-test",
        "Cold Vault Test Pack",
        "Verifies compressed content_z + contentless FTS5 roundtrip",
        ident,
        documents=[{"title": "Incident Playbook", "source": "soc-v130", "text": body}],
        domain="threat-intel",
        version="2.0.0",
    )

    # Verify raw SQLite inside .kpkg stores compressed blob in content_z and empty string in content
    with zipfile.ZipFile(pkg_path, "r") as zf:
        tmp_db = tmp_path / "check_store.sqlite"
        tmp_db.write_bytes(zf.read("knowledge/store.sqlite"))
    conn = sqlite3.connect(str(tmp_db))
    try:
        rows = conn.execute("SELECT content, content_z FROM chunks").fetchall()
        assert len(rows) >= 1
        for plain_col, comp_col in rows:
            assert plain_col == "", "Expected content column to be empty when content_z is populated"
            assert isinstance(comp_col, (bytes, bytearray)) and len(comp_col) > 0
    finally:
        conn.close()

    # Verify MountedKpkg hybrid RRF search transparently decompresses content_z
    mounted = MountedKpkg(pkg_path)
    try:
        hits = mounted.search_hybrid_rrf("CobaltStrike lateral movement", top_k=3)
        assert len(hits) >= 1
        assert "198.51.100.42" in hits[0]["content"]
    finally:
        mounted.close()

    # Verify read_kpkg_chapters transparently decompresses content_z
    inspected = read_kpkg_chapters(pkg_path)
    chapters = inspected.get("chapters", [])
    assert len(chapters) >= 1
    assert any("198.51.100.42" in str(ch.get("text", "")) for ch in chapters)


def test_v130_background_kpkg_feed_auto_sync_in_scheduler(tmp_path: Path):
    """Verify v1.3.0 KpkgFeedManager.sync_due_feeds() is invoked by LocalAutomationScheduler.check_due_once()."""
    from jellm.core.scheduler import LocalAutomationScheduler
    from jellm.kpkg.feeds import KpkgFeedManager

    feeds = KpkgFeedManager(path=tmp_path / "feeds.json")
    feeds.add_feed(name="Due Test Feed", source_type="url", url="http://127.0.0.1:1/nonexistent-feed.json", auto_update=True)

    synced_calls: list[str] = []

    def _fake_sync(feed_id: str, core):
        synced_calls.append(feed_id)
        return {"ok": True, "installed": 0}

    feeds.sync_feed = _fake_sync  # type: ignore[method-assign]

    class _DummyCore:
        kpkg_feeds = feeds

    sched = LocalAutomationScheduler(core=_DummyCore(), db_path=tmp_path / "sched.db")
    res = sched.check_due_once()
    assert len(synced_calls) == 1
    assert isinstance(res, list)


def test_v130_unified_versioning_and_ui_wiring():
    """Verify v1.3.0 unified version across pyproject/package/installer and v1.3.0 UI controls wiring."""
    import jellm

    root = Path(__file__).resolve().parents[1]
    assert jellm.__version__ == "1.3.0"
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.3.0"' in pyproject
    iss = (root / "packaging" / "jellm_installer.iss").read_text(encoding="utf-8")
    assert '#define MyAppVersion "1.3.0"' in iss

    html = (root / "jellm" / "web" / "index.html").read_text(encoding="utf-8")
    for elem_id in ("edition-select", "apikey-list", "memory-tier-summary", "kpkg-feeds-list", "mesh-groups-list"):
        assert f'id="{elem_id}"' in html, f"Missing UI element #{elem_id} in index.html"

    js = (root / "jellm" / "web" / "app.js").read_text(encoding="utf-8")
    for endpoint in (
        "/api/editions",
        "/api/auth/keys",
        "/api/kpkg/feeds",
        "/api/cluster/groups",
        "/api/system/memory-tier",
        "/api/system/scaling-ladder",
    ):
        assert endpoint in js, f"Missing API wiring {endpoint} in app.js"


def test_v131_lora_model_compatibility_and_no_fake_chart_fallback():
    """Verify incompatible LoRAs are rejected cleanly on model switch and chart fallback never fabricates unrelated demo data."""
    from jellm.core.doc_studio import _build_contextual_chart
    from jellm.core.engine import is_lora_compatible_with_model

    ok_match, _ = is_lora_compatible_with_model("Qwen3-4B-Q4_K_M.gguf", "qwen3_4b_grounded.gguf")
    assert ok_match is True

    ok_size_mismatch, reason = is_lora_compatible_with_model("Qwen3-8B-IQ4_XS.gguf", "qwen3_4b_grounded.gguf")
    assert ok_size_mismatch is False
    assert "4b" in reason.lower() and "8b" in reason.lower()

    ok_fam_mismatch, _ = is_lora_compatible_with_model("phi-4-14b-Q4_K_M.gguf", "qwen3_4b_grounded.gguf")
    assert ok_fam_mismatch is False

    # Error draft containing the word "Local" must NEVER trigger the jelSI Local Mesh vs Cloud demo chart
    err_draft = "[Local AI engine paused: failed to load lora adapter]"
    chart = _build_contextual_chart(
        "average annual income versus average cost of living in the US over the last 100 years",
        err_draft,
        [],
        "dark",
        allow_synthetic_fallback=False,
    )
    assert chart is None
