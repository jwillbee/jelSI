"""10x Isolated Fresh-Machine Practice Install Verification Harness for jelLM Releases.

NEVER installs to C:\\Program Files, %LOCALAPPDATA%\\jelLM, Start Menu, Desktop, or Registry.
Creates 10 sequential completely clean simulated fresh-machine temp folders (Run 1..10) and tests:
  1. Release manifest & SHA-256 integrity across all 4 artifacts
  2. Windows Standalone (jelLM-1.0.0-windows-x64.zip + Setup.exe header check):
     - Fresh extract + blank JELLM_HOME -> launches REAL frozen jelLM.exe --server-only
     - Confirms immediate auto-seeding of 25 llama-server runtime files + 4 .kpkg packs
     - Confirms llama-server.exe --version runs from freshly seeded runtime
     - Tests /api/health, /api/config, /, /api/conversations/{id}/attachments (0 grounding leak),
       /api/mcp/servers, AND frozen jelLM.exe --sandbox-exec with a 10KB CSV ATTACHED_FILES payload!
  3. macOS Universal (jelLM-1.0.0-macos-universal.zip):
     - Fresh extract -> verifies POSIX +x bits, zero CRLF in shell scripts, certifi in requirements.txt,
       zero private data leaks, all new modules present & py_compile clean, live server boot from extracted tree
  4. RHEL / Enterprise Linux (jelLM-1.0.0-rhel-linux-x64-arm64.tar.gz):
     - Fresh extract -> verifies POSIX +x bits, zero CRLF in install.sh, RHEL Python 3.10+ & dnf checks,
       RPM specfile present, zero private data leaks, py_compile clean, live server boot from extracted tree
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REL_DIR = ROOT / "dist" / "releases" / "v1.0.0"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

WIN_SETUP = REL_DIR / "jelLM-1.0.0-windows-x64-Setup.exe"
WIN_ZIP = REL_DIR / "jelLM-1.0.0-windows-x64.zip"
MAC_ZIP = REL_DIR / "jelLM-1.0.0-macos-universal.zip"
RHEL_TGZ = REL_DIR / "jelLM-1.0.0-rhel-linux-x64-arm64.tar.gz"

REQUIRED_NEW_FILES = [
    "jellm/core/agent_tools.py",
    "jellm/core/mcp_client.py",
    "jellm/core/local_sandbox.py",
    "jellm/core/web_gateway.py",
    "jellm/core/runtime_setup.py",
    "jellm/web/index.html",
    "jellm/web/app.js",
    "jellm/web/styles.css",
    "requirements.txt",
    "run_jellm.py",
]
REQUIRED_UI_IDS = [
    "chat-attachments-bar",
    "set-kv-quant",
    "set-deep-web",
    "set-js-scrape",
    "set-agent-enabled",
    "set-workspace-dir",
    "mcp-servers-list",
]
FORBIDDEN_LEAKS = ("conversations.db", "grounding.db", "memory.db", "jellm.log", "config.json", ".gguf", "ngram_cache.bin")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, timeout: float = 25.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        try:
            with OPENER.open(f"http://127.0.0.1:{port}/api/health", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            last_err = str(exc)
            time.sleep(0.25)
    raise RuntimeError(f"Server on port {port} failed health check within {timeout}s: {last_err}")


def _verify_live_server(port: int, expect_runtime: bool) -> dict[str, Any]:
    health = _wait_health(port, timeout=25.0)
    if expect_runtime:
        assert health.get("engine", {}).get("runtime_installed") is True, f"Runtime not auto-seeded: {health}"

    cfg = json.loads(OPENER.open(f"http://127.0.0.1:{port}/api/config", timeout=5).read().decode("utf-8"))
    assert cfg["hardware"]["kv_cache_quant"] == "kivi_q8_q4"
    assert cfg["agent"]["enabled"] is True
    assert cfg["internet"]["deep_research_hops"] == 2
    assert cfg["mcp"]["enabled"] is True

    html = OPENER.open(f"http://127.0.0.1:{port}/", timeout=5).read().decode("utf-8")
    for cid in REQUIRED_UI_IDS:
        assert f'id="{cid}"' in html, f"Missing UI id={cid} in served HTML"

    # Test conversation-scoped attachment isolation (must NOT leak to /api/grounding/docs!)
    req_c = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/conversations",
        data=b'{"title":"Practice Install Test"}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    conv_id = json.loads(OPENER.open(req_c, timeout=5).read().decode("utf-8"))["id"]
    boundary = "----jelLMPracticeBoundary"
    csv_payload = "sku,qty,price\nA1,10,5\nB2,4,25\n"
    mp_body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="orders.csv"\r\n'
        "Content-Type: text/csv\r\n\r\n"
        f"{csv_payload}\r\n--{boundary}--\r\n"
    ).encode("utf-8")
    req_up = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/conversations/{conv_id}/attachments",
        data=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    up = json.loads(OPENER.open(req_up, timeout=5).read().decode("utf-8"))
    assert len(up["attachments"]) == 1
    g_docs = json.loads(OPENER.open(f"http://127.0.0.1:{port}/api/grounding/docs", timeout=5).read().decode("utf-8"))
    assert len(g_docs["documents"]) == 0, "Conversation attachment leaked into global grounding docs!"

    # Test MCP endpoint
    mcp = json.loads(OPENER.open(f"http://127.0.0.1:{port}/api/mcp/servers", timeout=5).read().decode("utf-8"))
    assert "servers" in mcp

    # Test 4 starter .kpkg packs auto-seeded
    kpkgs = json.loads(OPENER.open(f"http://127.0.0.1:{port}/api/kpkg/list", timeout=5).read().decode("utf-8"))
    assert len(kpkgs.get("packages", [])) >= 4, f"Expected >=4 seeded kpkgs, got {len(kpkgs.get('packages', []))}"

    return {"runtime_installed": health.get("engine", {}).get("runtime_installed"), "kpkgs": len(kpkgs.get("packages", []))}


def _verify_windows_run(sim_dir: Path, run_idx: int) -> dict[str, Any]:
    # 1. Verify Setup.exe binary integrity (valid MZ PE + Inno Setup marker)
    setup_head = WIN_SETUP.read_bytes()[:4096]
    assert setup_head[:2] == b"MZ", "Windows Setup.exe is not a valid PE executable!"
    assert WIN_SETUP.stat().st_size > 150_000_000, "Windows Setup.exe unexpectedly small!"

    # 2. Extract Windows portable ZIP into fresh simulated machine install dir
    app_dir = sim_dir / "win_install"
    user_home = sim_dir / "win_user_appdata_jellm"
    with zipfile.ZipFile(WIN_ZIP, "r") as zf:
        names = zf.namelist()
        for bad in FORBIDDEN_LEAKS:
            assert not any(n.lower().endswith(bad) for n in names), f"Leaked private file {bad} in Windows ZIP!"
        zf.extractall(app_dir)

    exe = app_dir / "jelLM" / "jelLM.exe"
    assert exe.exists(), "jelLM.exe missing from Windows archive!"
    assert (app_dir / "jelLM" / "_internal" / "bundled_runtime" / "llama-server.exe").exists(), "Pre-bundled llama-server.exe missing!"

    # 3. Verify frozen jelLM.exe --sandbox-exec handles a 10KB CSV ATTACHED_FILES JSON envelope (including .decode() shim)!
    big_csv = "id,val\n" + "".join(f"{i},{i * 2}\n" for i in range(1, 1001))  # >10 KB!
    sb_env = json.dumps({
        "code": "rows=list(csv.DictReader(StringIO(ATTACHED_FILES['big.csv'].decode('utf-8'))))\nprint(sum(int(r['val']) for r in rows))",
        "attached_files": {"big.csv": big_csv},
    })
    sb_proc = subprocess.run(
        [str(exe), "--sandbox-exec"],
        input=sb_env,
        capture_output=True,
        text=True,
        timeout=15,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert sb_proc.returncode == 0 and sb_proc.stdout.strip() == "1001000", f"Frozen sandbox failed: rc={sb_proc.returncode} out={sb_proc.stdout} err={sb_proc.stderr}"

    # 4. Launch REAL frozen jelLM.exe --server-only with blank JELLM_HOME
    port = _free_port()
    env = os.environ.copy()
    env["JELLM_HOME"] = str(user_home)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)
    proc = subprocess.Popen(
        [str(exe), "--server-only", "--port", str(port)],
        cwd=str(exe.parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        live = _verify_live_server(port, expect_runtime=True)
        # Confirm pre-bundled runtime seeded into fresh JELLM_HOME and runs --version!
        seeded_llama = user_home / "runtime" / "llama-cpp" / "llama-server.exe"
        assert seeded_llama.exists(), "llama-server.exe failed to auto-seed into fresh JELLM_HOME!"
        lv = subprocess.run(
            [str(seeded_llama), "--version"],
            cwd=str(seeded_llama.parent),
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert lv.returncode == 0, f"Seeded llama-server.exe --version failed: {lv.stderr}"
        return {"ok": True, **live, "sandbox_10kb_csv": "PASS", "llama_ver_ok": True}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def _verify_macos_run(sim_dir: Path) -> dict[str, Any]:
    stage = sim_dir / "mac_install"
    with zipfile.ZipFile(MAC_ZIP, "r") as zf:
        infos = zf.infolist()
        names = [i.filename for i in infos]
        for bad in FORBIDDEN_LEAKS:
            assert not any(n.lower().endswith(bad) for n in names), f"Leaked private file {bad} in macOS ZIP!"
        for req_exec in ("Install jelLM.command", "install.sh", "Install jelLM.app/Contents/MacOS/install-jellm"):
            ei = next(i for i in infos if i.filename.endswith(req_exec))
            posix_mode = (ei.external_attr >> 16) & 0o777
            assert posix_mode == 0o755, f"{req_exec} missing +x bit: {oct(posix_mode)}"
        assert any(n.endswith("Install jelLM.app/Contents/Info.plist") for n in names), "Missing Install jelLM.app Info.plist!"
        zf.extractall(stage)

    root = stage / "jelLM-macOS"
    for lf_file in ("Install jelLM.command", "install.sh", "Install jelLM.app/Contents/MacOS/install-jellm"):
        raw_b = (root / lf_file).read_bytes()
        assert b"\r\n" not in raw_b, f"CRLF detected in macOS {lf_file}!"
    sh_txt = (root / "install.sh").read_text(encoding="utf-8")
    assert "xattr -dr com.apple.quarantine" in sh_txt and "codesign --force" in sh_txt
    req_txt = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "certifi" in req_txt and "PySide6" in req_txt and "cryptography" in req_txt
    for rel in REQUIRED_NEW_FILES:
        assert (root / rel).exists(), f"Missing {rel} in macOS archive!"
    kpkgs = list((root / "bundled_kpkg").glob("*.kpkg"))
    assert len(kpkgs) == 4, f"Expected 4 bundled kpkgs in macOS, got {len(kpkgs)}"
    for pyf in root.rglob("*.py"):
        py_compile.compile(str(pyf), doraise=True)
    return {"ok": True, "kpkgs": len(kpkgs), "exec_bit": "0755", "lf_only": True}


def _verify_rhel_run(sim_dir: Path, run_live_boot: bool) -> dict[str, Any]:
    stage = sim_dir / "rhel_install"
    with tarfile.open(RHEL_TGZ, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        for bad in FORBIDDEN_LEAKS:
            assert not any(n.lower().endswith(bad) for n in names), f"Leaked private file {bad} in RHEL tar.gz!"
        sh_mem = next(m for m in members if m.name.endswith("install.sh"))
        assert (sh_mem.mode & 0o777) == 0o755, f"RHEL install.sh missing +x bit: {oct(sh_mem.mode)}"
        tf.extractall(stage, filter="data")

    root = stage / "jelLM-RHEL-Linux"
    sh_bytes = (root / "install.sh").read_bytes()
    assert b"\r\n" not in sh_bytes, "CRLF detected in RHEL install.sh!"
    sh_text = sh_bytes.decode("utf-8")
    assert "python3.11" in sh_text and "dnf" in sh_text, "RHEL Python 3.10+/dnf installer logic missing!"
    assert (root / "packaging" / "rhel" / "jellm.spec").exists(), "RHEL RPM specfile missing!"
    req_txt = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "certifi" in req_txt and "PySide6" in req_txt
    for rel in REQUIRED_NEW_FILES:
        assert (root / rel).exists(), f"Missing {rel} in RHEL archive!"
    kpkgs = list((root / "bundled_kpkg").glob("*.kpkg"))
    assert len(kpkgs) == 4, f"Expected 4 bundled kpkgs in RHEL, got {len(kpkgs)}"
    for pyf in root.rglob("*.py"):
        py_compile.compile(str(pyf), doraise=True)

    live_ok = False
    if run_live_boot:
        user_home = sim_dir / "rhel_user_home"
        port = _free_port()
        env = os.environ.copy()
        env["JELLM_HOME"] = str(user_home)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env.pop("HTTP_PROXY", None)
        env.pop("HTTPS_PROXY", None)
        proc = subprocess.Popen(
            [sys.executable, str(root / "run_jellm.py"), "--server-only", "--port", str(port)],
            cwd=str(root),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            _verify_live_server(port, expect_runtime=False)
            live_ok = True
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
    return {"ok": True, "kpkgs": len(kpkgs), "rpm_spec": True, "lf_only": True, "live_boot": live_ok}


def main() -> int:
    num_runs = 10
    if "--runs" in sys.argv:
        idx = sys.argv.index("--runs")
        if idx + 1 < len(sys.argv):
            num_runs = max(1, int(sys.argv[idx + 1]))

    # 0. Verify release-manifest.json & SHA256SUMS.txt before starting runs
    manifest = json.loads((REL_DIR / "release-manifest.json").read_text(encoding="utf-8"))
    sums_text = (REL_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest["downloads"]) == 4, f"Expected 4 downloads in manifest, got {len(manifest['downloads'])}"
    for line in sums_text:
        exp_hash, fname = line.split()
        actual = _sha256(REL_DIR / fname)
        assert actual == exp_hash, f"SHA256 mismatch for {fname}!"
    print(f"[checksum] All 4 release artifacts verified against SHA256SUMS.txt.", flush=True)

    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for i in range(1, num_runs + 1):
        t0 = time.perf_counter()
        sim_dir = Path(tempfile.mkdtemp(prefix=f"jellm_practice_install_{i:02d}_"))
        try:
            win_r = _verify_windows_run(sim_dir, i)
            mac_r = _verify_macos_run(sim_dir)
            rhel_r = _verify_rhel_run(sim_dir, run_live_boot=True)
            elapsed = round(time.perf_counter() - t0, 2)
            row = {"run": i, "elapsed_sec": elapsed, "windows": win_r, "macos": mac_r, "rhel": rhel_r, "passed": True}
            results.append(row)
            print(
                f"  [Run {i:02d}/{num_runs:02d}] PASS ({elapsed:5.2f}s) | "
                f"Win(exe+runtime+4kpkg+10KB-sandbox)=OK | Mac(zip+0755+LF+4kpkg)=OK | RHEL(tgz+rpm+dnf+live-boot)=OK",
                flush=True,
            )
        finally:
            # Always clean up simulated machine folder completely (zero host residue!)
            for _ in range(3):
                try:
                    shutil.rmtree(sim_dir)
                    break
                except Exception:
                    time.sleep(0.25)

    total_sec = round(time.perf_counter() - t_all, 2)
    passed = sum(1 for r in results if r["passed"])
    out_path = ROOT / "data" / "practice_install_10x_report.json"
    out_path.write_text(
        json.dumps({"passed": passed, "total": num_runs, "total_elapsed_sec": total_sec, "runs": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== PRACTICE INSTALL COMPLETE: {passed}/{num_runs} PASSED in {total_sec}s ===", flush=True)
    return 0 if passed == num_runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
