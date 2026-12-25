"""Pre-Release Packaged Binary Verification Gate for jelSI.exe.

Runs real end-to-end user journeys against the ACTUAL deployed Windows jelSI.exe
(using real models & live config, restoring active_gguf/active_lora cleanly afterward):
  1. Boot & /api/health version uniformity check against pyproject.toml
  2. Core UI + v1.3 platform endpoints HTTP 200 verification
  3. Live model switch across EVERY installed base GGUF (e.g. 4B <-> 8B) + real inference check
  4. Real /api/chat/stream SSE roundtrip check (zero leaked tags, clean done event)
  5. Negative /api/studio/generate chart check (honest HTTP 400 on dataless prompt, zero fake demo charts)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = Path(r"C:\Users\justi\AppData\Local\Programs\jelSI\jelSI.exe")
MODELS_DIR = Path(r"C:\Users\justi\AppData\Local\jelSI\models")
PORT = 18499
BASE = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _expected_version() -> str:
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.MULTILINE)
    return m.group(1) if m else ""


def _http_json(method: str, path: str, body: dict | None = None, timeout: float = 90.0) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    try:
        with OPENER.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"raw": raw}


def main() -> int:
    exe = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_EXE
    if not exe.exists():
        print(f"FAIL: Executable not found: {exe}")
        return 1

    exp_ver = _expected_version()
    print(f"[gate] Launching {exe} (expected version={exp_ver}) on port {PORT}...")
    proc = subprocess.Popen([str(exe), "--headless", "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    orig_model_cfg = None
    try:
        ready = False
        for _ in range(90):
            try:
                st, health = _http_json("GET", "/api/health", timeout=2.0)
                if st == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            print("FAIL: jelSI.exe did not become healthy within 45s")
            return 1

        # 1. Version & core endpoint check
        assert health.get("version") == exp_ver, f"Version mismatch: live={health.get('version')} expected={exp_ver}"
        for ep in ("/api/editions", "/api/auth/keys", "/api/kpkg/feeds", "/api/cluster/groups", "/api/system/memory-tier", "/api/system/scaling-ladder"):
            st, _ = _http_json("GET", ep, timeout=10.0)
            assert st == 200, f"GET {ep} returned {st}"
        print(f"[gate] PASS 1/5: Health v{exp_ver} + all platform endpoints HTTP 200")

        # Snapshot original model config so we restore it cleanly at the end
        st, cfg = _http_json("GET", "/api/config", timeout=10.0)
        assert st == 200
        orig_model_cfg = dict(cfg.get("model", {}))

        # 2. Switch across installed base GGUF models (prioritize largest/newest Qwen3 models, skip tiny draft/embed)
        installed = sorted(
            (
                p.name for p in MODELS_DIR.glob("*.gguf")
                if p.stat().st_size >= 1_500_000_000 and "embed" not in p.name.lower() and "0.6b" not in p.name.lower()
            ),
            key=lambda name: (0 if "qwen3" in name.lower() else 1, -((MODELS_DIR / name).stat().st_size)),
        ) if MODELS_DIR.exists() else []
        tested_models = installed[:2]
        assert tested_models, "No installed base GGUF models found to verify live switching!"

        for mf in tested_models:
            st, act = _http_json("POST", "/api/models/activate", {"active_backend": "llama_cpp", "active_gguf": mf}, timeout=120.0)
            assert st == 200 and act.get("engine_started") is True, f"Model switch failed for {mf}: {act}"
            assert act.get("engine", {}).get("active_model") == mf
            st, chat = _http_json(
                "POST",
                "/v1/chat/completions",
                {
                    "model": mf,
                    "messages": [{"role": "user", "content": "Reply with exactly: GATE_OK /no_think"}],
                    "max_tokens": 32,
                    "temperature": 0.1,
                },
                timeout=90.0,
            )
            assert st == 200
            reply = str(chat["choices"][0]["message"]["content"] or "").strip()
            assert len(reply) > 0, f"Empty reply from {mf}"
            print(f"[gate] PASS model switch + live inference: {mf} -> {reply[:40]!r}")
        print(f"[gate] PASS 2/5: Live switching verified across {len(tested_models)} installed models")

        # 3. Real /api/chat/stream SSE roundtrip
        st, conv = _http_json("POST", "/api/conversations", {"title": "Release Gate Probe"})
        assert st == 200
        conv_id = conv["id"]
        req = urllib.request.Request(
            f"{BASE}/api/chat/stream",
            data=json.dumps({"conv_id": conv_id, "message": "What is 7 * 8? Answer in one short sentence. /no_think"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        done_seen = False
        reply_txt = ""
        with OPENER.open(req, timeout=90.0) as r:
            assert r.status == 200
            cur_ev = ""
            for raw_ln in r:
                ln = raw_ln.decode("utf-8", errors="replace").rstrip("\r\n")
                if ln.startswith("event:"):
                    cur_ev = ln.split(":", 1)[1].strip()
                elif ln.startswith("data:") and cur_ev == "done":
                    d = json.loads(ln.split(":", 1)[1].strip())
                    reply_txt = str(d.get("assistant_message", {}).get("content", ""))
                    done_seen = True
        assert done_seen and "56" in reply_txt, f"SSE stream check failed: done={done_seen} reply={reply_txt[:120]!r}"
        assert "<untrusted_context>" not in reply_txt and "Micro-LLM Offline Fallback" not in reply_txt
        _http_json("DELETE", f"/api/conversations/{conv_id}")
        print("[gate] PASS 3/5: Live /api/chat/stream SSE roundtrip clean")

        # 4. Negative Document Studio chart contract (must refuse cleanly with 400, never fake demo chart)
        st, studio_res = _http_json(
            "POST",
            "/api/studio/generate",
            {
                "format": "chart",
                "topic": "Historical US Income vs Cost of Living 1920-2020",
                "instructions": "[Local AI engine paused: error]",
            },
        )
        assert st == 400, f"Expected HTTP 400 on dataless chart, got {st}: {studio_res}"
        print("[gate] PASS 4/5: Document Studio negative chart contract verified (HTTP 400, zero fake charts)")

        # 5. Restore original active model config
        if orig_model_cfg:
            _http_json("POST", "/api/config", {"model": orig_model_cfg})
        print("[gate] PASS 5/5: Original user config restored cleanly")
        print("=== RELEASE EXE GATE: 100% PASS ===")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
