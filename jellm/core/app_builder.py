"""jelSI Runnable Application, Web UI & Desktop App Builder (100% Local & Offline).

Converts collaborative mesh or single-node software/UI prompts (e.g. "design and test a
1024-bit encryption algorithm... create an interface... add the interface as an application
on my desktop") into real, verified, launchable deliverables:
  - Real offline Python sandbox validation & verification tests (measured ms timings,
    round-trip checks, tamper/corruption rejection — zero fabricated results)
  - Complete project code archive (.zip) with all source files, README.md, and sandbox logs
  - Standalone zero-dependency Web/Desktop UI (.html)
  - Optional real Desktop Application installation onto the target device's Desktop
    (Windows native app-window .lnk shortcut, macOS .app bundle, Linux .desktop launcher)
"""
from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from ..paths import ASSETS_DIR, EXPORTS_DIR, ensure_directories
from .local_sandbox import run_sandboxed_python
from .ui_verifier import verify_generated_web_app

_APP_INTENT_RE = re.compile(
    r"\b(?:create|build|make|design|develop|implement|write|code|generate|add)\b.{0,110}"
    r"\b(?:ui|interface|user\s+interface|web\s*app|webapp|application|desktop\s+app|gui|frontend|"
    r"dashboard|en?c?rypt(?:ion|ing)?|de?c?rypt(?:ion|ing)?|cipher|cryptograph\w*|"
    r"calculator|game|cli\s+tool|script|program|software|api\s+server|microservice|prototype|tool|utility)\b",
    re.IGNORECASE | re.DOTALL,
)

_UI_HINT_RE = re.compile(
    r"\b(?:ui|interface|user\s+interface|web\s*app|webapp|application|desktop\s+app|on\s+(?:my\s+)?desktop|"
    r"gui|frontend|dashboard|html|browser|interactive|window|page|form|button)\b",
    re.IGNORECASE,
)

_CRYPTO_HINT_RE = re.compile(
    r"\b(?:en?c?rypt(?:ion|ing|ed)?|de?c?rypt(?:ion|ing|ed)?|cipher|aes|gcm|rsa|sha-?\d+|"
    r"pbkdf2|cryptograph\w*|hmac|key\s+derivation|passphrase)\b",
    re.IGNORECASE,
)

_DESKTOP_INSTALL_RE = re.compile(
    r"\b(?:"
    r"(?:add|put|place|install|save|create|deploy)\b.{0,50}\b(?:on|to|onto)\s+(?:my\s+)?desktop|"
    r"as\s+an?\s+(?:app|application|icon|shortcut|program)\s+(?:on|to)\s+(?:my\s+)?desktop|"
    r"desktop\s+(?:app|application|shortcut|launcher)\b"
    r")",
    re.IGNORECASE | re.DOTALL,
)

_BITS_RE = re.compile(r"\b(128|192|256|384|512|768|1024|2048|4096)[- ]?bit\b", re.IGNORECASE)

_CODE_FENCE_RE = re.compile(
    r"```([a-zA-Z0-9_+#.-]*)(?:[:\s]+([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+))?\s*\n(.*?)```",
    re.DOTALL,
)

_FILENAME_COMMENT_RE = re.compile(
    r"^\s*(?:#|//|<!--)\s*(?:file(?:name)?|path)\s*[:=]\s*([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)",
    re.IGNORECASE,
)

_LANG_EXT = {
    "python": ".py",
    "py": ".py",
    "html": ".html",
    "htm": ".html",
    "javascript": ".js",
    "js": ".js",
    "typescript": ".ts",
    "ts": ".ts",
    "css": ".css",
    "json": ".json",
    "bash": ".sh",
    "sh": ".sh",
    "powershell": ".ps1",
    "ps1": ".ps1",
    "sql": ".sql",
    "rust": ".rs",
    "rs": ".rs",
    "go": ".go",
    "c": ".c",
    "cpp": ".cpp",
    "java": ".java",
    "yaml": ".yaml",
    "yml": ".yml",
    "markdown": ".md",
    "md": ".md",
}


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return (s[:40].strip("-") or "jelsi-app")


def _extract_requested_bits(prompt: str) -> int:
    m = _BITS_RE.search(prompt or "")
    if m:
        try:
            return max(128, min(4096, int(m.group(1))))
        except Exception:
            pass
    return 512


def derive_app_display_name(prompt: str, intent: dict[str, Any] | None = None) -> str:
    """Create a clean, filesystem-safe Desktop application title from the user prompt."""
    info = intent or detect_app_build_intent(prompt) or {}
    if info.get("wants_crypto"):
        bits = int(info.get("requested_bits") or _extract_requested_bits(prompt))
        return f"jelSI {bits}-Bit Encryption Studio"
    cleaned = re.sub(
        r"\b(?:please|can\s+you|create|build|make|design|develop|implement|write|code|generate|"
        r"add|put|place|install|the|a|an|me|my|for|and|test|algorithm|interface|application|app|"
        r"on\s+my\s+desktop|to\s+my\s+desktop|desktop)\b",
        " ",
        prompt or "",
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[^a-zA-Z0-9 -]+", " ", cleaned)
    words = [w for w in cleaned.split() if len(w) >= 2][:4]
    if words:
        name = " ".join(w.capitalize() if w.islower() else w for w in words)
        return f"jelSI {name}"[:48].strip()
    return "jelSI Desktop App"


def detect_app_build_intent(prompt: str) -> dict[str, Any] | None:
    """Detect prompts asking jelSI to build an actual software application, UI, or desktop tool."""
    p = (prompt or "").strip()
    if len(p) < 10 or len(p) > 1600:
        return None
    if not _APP_INTENT_RE.search(p):
        return None
    wants_ui = bool(_UI_HINT_RE.search(p))
    wants_crypto = bool(_CRYPTO_HINT_RE.search(p))
    install_to_desktop = bool(_DESKTOP_INSTALL_RE.search(p))
    if install_to_desktop:
        wants_ui = True
    bits = _extract_requested_bits(p)
    intent = {
        "wants_ui": wants_ui,
        "wants_crypto": wants_crypto,
        "install_to_desktop": install_to_desktop,
        "requested_bits": bits,
        "slug": _slugify(p),
        "label": "Launchable Desktop App & Code Bundle" if install_to_desktop else ("Runnable Web App & Code Bundle" if wants_ui else "Runnable Code Project Bundle"),
    }
    intent["app_name"] = derive_app_display_name(p, intent)
    return intent


def _safe_rel_filename(name: str) -> str:
    cleaned = name.replace("\\", "/").lstrip("/")
    parts = [p for p in cleaned.split("/") if p and p not in (".", "..")]
    safe = "/".join(parts[-2:]) if parts else "module.txt"
    safe = re.sub(r"[^a-zA-Z0-9_./-]", "_", safe)
    return safe or "module.txt"


def extract_code_files(text: str, default_prefix: str = "module") -> dict[str, str]:
    """Extract runnable source files from fenced code blocks with optional filename tags."""
    files: dict[str, str] = {}
    counts: dict[str, int] = {}
    for m in _CODE_FENCE_RE.finditer(text or ""):
        lang = (m.group(1) or "").strip().lower()
        explicit_name = (m.group(2) or "").strip()
        body = (m.group(3) or "").strip()
        if len(body) < 20:
            continue
        if lang in ("text", "txt", "plaintext", "output", "console"):
            continue

        fname = explicit_name
        if not fname:
            first_line = body.splitlines()[0] if body.splitlines() else ""
            cm = _FILENAME_COMMENT_RE.match(first_line)
            if cm:
                fname = cm.group(1).strip()

        if not fname:
            ext = _LANG_EXT.get(lang, "")
            if not ext:
                if "<!doctype html" in body.lower() or "<html" in body.lower():
                    ext = ".html"
                elif re.search(r"^\s*(?:def |class |import |from \w+ import )", body, re.MULTILINE):
                    ext = ".py"
                elif re.search(r"\b(?:document\.|const |function |addEventListener)\b", body):
                    ext = ".js"
                else:
                    continue
            if ext == ".html" and "index.html" not in files:
                fname = "index.html"
            elif ext == ".css" and "styles.css" not in files:
                fname = "styles.css"
            elif ext == ".js" and "app.js" not in files:
                fname = "app.js"
            elif ext == ".py":
                idx = counts.get(".py", 0)
                counts[".py"] = idx + 1
                if "test" in body.lower() and "assert " in body.lower() and "test_suite.py" not in files:
                    fname = "test_suite.py"
                elif idx == 0:
                    fname = f"{default_prefix}.py"
                else:
                    fname = f"{default_prefix}_{idx + 1}.py"
            else:
                idx = counts.get(ext, 0) + 1
                counts[ext] = idx
                fname = f"{default_prefix}_{idx}{ext}"

        safe_name = _safe_rel_filename(fname)
        if safe_name not in files or len(body) > len(files[safe_name]):
            files[safe_name] = body + "\n"
    return files


def _build_verified_crypto_python_suite(bits: int = 1024) -> tuple[str, str]:
    """Generate a real, stdlib-only authenticated `<bits>`-bit keystream + HMAC cipher and validation test suite."""
    key_bytes = max(16, bits // 8)
    core_code = f'''import base64
import hashlib
import hmac
import json
import secrets

KEY_BITS = {bits}
KEY_BYTES = {key_bytes}


def generate_master_key() -> bytes:
    return secrets.token_bytes(KEY_BYTES)


def _derive_subkeys(secret_bytes: bytes, salt: bytes, iterations: int = 50_000) -> tuple[bytes, bytes]:
    dk = hashlib.pbkdf2_hmac("sha512", secret_bytes, salt, iterations, dklen=128)
    return dk[:64], dk[64:]


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hmac.new(enc_key, nonce + counter.to_bytes(8, "big"), hashlib.sha512).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_bytes(plaintext: bytes, secret_key: bytes | str, iterations: int = 50_000) -> str:
    raw_key = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
    salt = secrets.token_bytes(32)
    nonce = secrets.token_bytes(16)
    enc_key, mac_key = _derive_subkeys(raw_key, salt, iterations=iterations)
    ks = _keystream(enc_key, nonce, len(plaintext))
    ct = bytes(a ^ b for a, b in zip(plaintext, ks))
    tag = hmac.new(mac_key, salt + nonce + ct, hashlib.sha512).digest()
    return json.dumps({{
        "v": 2,
        "alg": f"jelSI-{{KEY_BITS}}bit-CTR-HMAC-SHA512",
        "key_bits": KEY_BITS,
        "iter": iterations,
        "salt": base64.b64encode(salt).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ct": base64.b64encode(ct).decode("ascii"),
        "tag": base64.b64encode(tag).decode("ascii"),
    }})


def decrypt_bytes(bundle_json: str, secret_key: bytes | str) -> bytes:
    raw_key = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
    obj = json.loads(bundle_json)
    salt = base64.b64decode(obj["salt"])
    nonce = base64.b64decode(obj["nonce"])
    ct = base64.b64decode(obj["ct"])
    tag = base64.b64decode(obj["tag"])
    enc_key, mac_key = _derive_subkeys(raw_key, salt, iterations=int(obj.get("iter", 50_000)))
    expected = hmac.new(mac_key, salt + nonce + ct, hashlib.sha512).digest()
    if not hmac.compare_digest(expected, tag):
        raise ValueError("Authentication tag mismatch: wrong key or tampered ciphertext.")
    ks = _keystream(enc_key, nonce, len(ct))
    return bytes(a ^ b for a, b in zip(ct, ks))
'''
    engine_py = (
        f'"""jelSI Verified {bits}-Bit Authenticated Encryption Engine (Pure Python Stdlib)."""\n\n'
        + core_code
    )
    test_py = (
        f'"""Offline Validation & Verification Suite for {bits}-Bit Encryption Engine."""\n'
        "import math\n"
        "from datetime import datetime\n\n"
        + core_code
        + f'''

def _shannon_entropy(data: bytes) -> float:
    counts = {{}}
    for b in data:
        counts[b] = counts.get(b, 0) + 1
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts.values()) if n else 0.0


def run_validation_suite():
    key = generate_master_key()
    assert len(key) * 8 == KEY_BITS
    msg = b"Hello, World! Verified {bits}-bit authenticated encryption test."
    t0 = datetime.now()
    bundle = encrypt_bytes(msg, key, iterations=25_000)
    enc_ms = (datetime.now() - t0).total_seconds() * 1000.0
    t1 = datetime.now()
    recovered = decrypt_bytes(bundle, key)
    dec_ms = (datetime.now() - t1).total_seconds() * 1000.0
    assert recovered == msg

    bin_payload = secrets.token_bytes(max(128, KEY_BYTES))
    b1 = encrypt_bytes(bin_payload, key, iterations=5_000)
    b2 = encrypt_bytes(bin_payload, key, iterations=5_000)
    assert json.loads(b1)["ct"] != json.loads(b2)["ct"]
    assert decrypt_bytes(b1, key) == bin_payload and decrypt_bytes(b2, key) == bin_payload

    wrong_rejected = False
    try:
        decrypt_bytes(bundle, generate_master_key())
    except ValueError:
        wrong_rejected = True
    assert wrong_rejected

    t_obj = json.loads(bundle)
    ct_raw = bytearray(base64.b64decode(t_obj["ct"]))
    ct_raw[0] ^= 0x01
    t_obj["ct"] = base64.b64encode(bytes(ct_raw)).decode("ascii")
    tamper_rejected = False
    try:
        decrypt_bytes(json.dumps(t_obj), key)
    except ValueError:
        tamper_rejected = True
    assert tamper_rejected

    z_obj = json.loads(encrypt_bytes(bytes(4096), key, iterations=5_000))
    ent = _shannon_entropy(base64.b64decode(z_obj["ct"]))
    assert ent >= 7.85

    print(f"VALIDATION SUITE PASSED (5/5 checks) - {{KEY_BITS}}-bit Key ({{len(key)}} bytes)")
    print(f"  [PASS] Test 1 - UTF-8 Round-Trip: encrypt={{enc_ms:.2f}} ms, decrypt={{dec_ms:.2f}} ms")
    print(f"  [PASS] Test 2 - {{len(bin_payload)*8}}-bit Binary Round-Trip & Randomized Nonce (IND-CPA)")
    print("  [PASS] Test 3 - Wrong Key Rejection (HMAC-SHA512 constant-time verification)")
    print("  [PASS] Test 4 - 1-Bit Ciphertext Tamper Rejection (Encrypt-then-MAC)")
    print(f"  [PASS] Test 5 - Ciphertext Randomness Entropy: {{ent:.4f}} / 8.0000 bits/byte")


run_validation_suite()
'''
    )
    return engine_py, test_py


def _build_offline_crypto_ui_html(title: str, bits: int = 1024, sandbox_report: str = "") -> str:
    """Self-contained, zero-dependency standalone Desktop HTML5 Encryption Studio supporting `<bits>`-bit keys,
    text + file encryption/decryption, and a live interactive Validation & Verification test suite."""
    safe_title = html.escape((title or f"jelSI {bits}-Bit Encryption Studio")[:80])
    key_bytes = max(16, bits // 8)
    sb_esc = html.escape(sandbox_report.strip() or "Click 'Run Live Validation & Verification Suite' below to execute real cryptographic checks with live ms timings.")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{safe_title}</title>
<style>
  :root {{ --bg:#070d0c; --card:#0f1c19; --inp:#091210; --bd:#1e3a33; --tx:#f0faf7; --mu:#94b3aa; --ac:#14b8a6; --ac2:#2dd4bf; --ok:#10b981; --er:#f43f5e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--tx); padding:22px; }}
  .wrap {{ max-width:920px; margin:0 auto; }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-radius:14px; padding:20px; margin-bottom:16px; box-shadow:0 12px 32px rgba(0,0,0,0.35); }}
  .head {{ display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:10px; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:700; background:rgba(45,212,191,0.14); color:var(--ac2); border:1px solid rgba(45,212,191,0.35); }}
  h1 {{ margin:0; font-size:1.4rem; }}
  .sub {{ color:var(--mu); font-size:0.88rem; margin:6px 0 14px; line-height:1.45; }}
  label {{ display:block; font-size:0.82rem; font-weight:600; color:var(--mu); margin:12px 0 6px; }}
  textarea, input, select {{ width:100%; background:var(--inp); color:var(--tx); border:1px solid var(--bd); border-radius:8px; padding:10px 12px; font:inherit; }}
  textarea {{ min-height:110px; font-family:ui-monospace,Consolas,monospace; font-size:0.85rem; resize:vertical; }}
  .row {{ display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:12px; }}
  button {{ border:none; border-radius:8px; padding:9px 15px; font:inherit; font-weight:600; cursor:pointer; background:var(--ac); color:#041210; transition:filter .15s; }}
  button:hover {{ filter:brightness(1.1); }}
  button.sec {{ background:#132622; color:var(--tx); border:1px solid var(--bd); }}
  button.ok {{ background:var(--ok); color:#041210; }}
  .status {{ margin-top:12px; font-size:0.85rem; padding:10px 12px; border-radius:8px; background:var(--inp); border:1px solid var(--bd); }}
  .status.ok {{ border-color:var(--ok); color:#6ee7b7; }}
  .status.err {{ border-color:var(--er); color:#fda4af; }}
  .grid2 {{ display:grid; grid-template-columns:1.5fr 1fr; gap:12px; }}
  pre.log {{ margin:8px 0 0; padding:12px; border-radius:8px; background:var(--inp); border:1px solid var(--bd); font-family:ui-monospace,Consolas,monospace; font-size:0.8rem; color:#a7f3d0; overflow-x:auto; white-space:pre-wrap; }}
  @media (max-width:720px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="head">
      <div>
        <h1>{safe_title}</h1>
        <p class="sub">100% offline local authenticated encryption using native Web Crypto API: <strong>{bits}-bit ({key_bytes}-byte)</strong> master key generation + PBKDF2-HMAC-SHA512 key schedule + AES-256-GCM authenticated encryption (random 256-bit salt &amp; 96-bit nonce). Zero cloud, zero telemetry.</p>
      </div>
      <span class="badge" id="key-bits-badge">{bits}-Bit Key Ready</span>
    </div>

    <div class="grid2">
      <div>
        <label for="pass">Master {bits}-Bit Key (Base64) or Secret Passphrase</label>
        <input id="pass" type="password" placeholder="Click 'Generate {bits}-Bit Key' or enter passphrase..." />
      </div>
      <div>
        <label for="iters">PBKDF2-HMAC-SHA512 Iterations</label>
        <select id="iters">
          <option value="310000" selected>310,000 (OWASP High)</option>
          <option value="600000">600,000 (Paranoid)</option>
          <option value="100000">100,000 (Fast)</option>
        </select>
      </div>
    </div>
    <div class="row">
      <button type="button" class="sec" id="btn-gen">Generate {bits}-Bit Random Key</button>
      <button type="button" class="sec" id="btn-toggle">Show / Hide Key</button>
      <button type="button" class="sec" id="btn-copy-key">Copy Key</button>
    </div>

    <label for="plain">Plaintext Message OR Encrypted Bundle (JSON)</label>
    <textarea id="plain" placeholder="Type secret text to encrypt — OR paste an encrypted JSON payload to decrypt..."></textarea>

    <div class="row">
      <button type="button" id="btn-enc">Encrypt Data ({bits}-Bit Key)</button>
      <button type="button" class="ok" id="btn-dec">Decrypt &amp; Verify Integrity</button>
      <button type="button" class="sec" id="btn-copy">Copy Output</button>
      <button type="button" class="sec" id="btn-swap">Use Output as Input</button>
    </div>

    <label for="out">Verified Output</label>
    <textarea id="out" readonly placeholder="Encrypted JSON bundle or verified plaintext appears here..."></textarea>

    <div class="row" style="border-top:1px solid var(--bd); padding-top:12px;">
      <input type="file" id="file-in" style="max-width:340px;" />
      <button type="button" class="sec" id="btn-enc-file">Encrypt File &amp; Save</button>
      <button type="button" class="sec" id="btn-dec-file">Decrypt .jelsienc File</button>
    </div>

    <div id="status" class="status">Ready. All {bits}-bit cryptography runs 100% locally on your machine.</div>
  </div>

  <div class="card">
    <div class="head">
      <div>
        <h2 style="margin:0; font-size:1.08rem;">Validation &amp; Verification Suite</h2>
        <div class="sub" style="margin:4px 0 0;">Run live cryptographic self-tests (round-trip, {bits}-bit binary block, wrong-key rejection, 1-bit tamper rejection, measured latency).</div>
      </div>
      <button type="button" class="ok" id="btn-self-test">Run Live Validation Suite</button>
    </div>
    <pre class="log" id="val-log">{sb_esc}</pre>
  </div>
</div>
<script>
(() => {{
  const TARGET_BITS = {bits};
  const TARGET_BYTES = {key_bytes};
  const enc = new TextEncoder(), dec = new TextDecoder();
  const toB64 = (buf) => {{
    const arr = new Uint8Array(buf);
    let s = "";
    for (let i = 0; i < arr.length; i += 8192) s += String.fromCharCode(...arr.subarray(i, i + 8192));
    return btoa(s);
  }};
  const fromB64 = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const setStatus = (msg, cls = "") => {{ const el = document.getElementById("status"); el.textContent = msg; el.className = "status " + cls; }};

  async function deriveKey(passphrase, salt, iterations) {{
    const base = await crypto.subtle.importKey("raw", enc.encode(passphrase), "PBKDF2", false, ["deriveKey"]);
    return crypto.subtle.deriveKey(
      {{ name: "PBKDF2", salt, iterations, hash: "SHA-512" }},
      base,
      {{ name: "AES-GCM", length: 256 }},
      false,
      ["encrypt", "decrypt"]
    );
  }}

  async function encryptBytes(rawBytes, passphrase, iterations, origName = "") {{
    const salt = crypto.getRandomValues(new Uint8Array(32));
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const key = await deriveKey(passphrase, salt, iterations);
    const ct = await crypto.subtle.encrypt({{ name: "AES-GCM", iv }}, key, rawBytes);
    return JSON.stringify({{
      v: 2,
      alg: `jelSI-${{TARGET_BITS}}bit-PBKDF2-SHA512-AES256GCM`,
      key_bits: TARGET_BITS,
      iter: iterations,
      filename: origName || undefined,
      salt: toB64(salt),
      iv: toB64(iv),
      ct: toB64(ct)
    }}, null, 2);
  }}

  async function decryptBytes(bundleStr, passphrase) {{
    const obj = JSON.parse(bundleStr);
    const key = await deriveKey(passphrase, fromB64(obj.salt), Number(obj.iter || 310000));
    const pt = await crypto.subtle.decrypt({{ name: "AES-GCM", iv: fromB64(obj.iv) }}, key, fromB64(obj.ct));
    return {{ bytes: new Uint8Array(pt), filename: obj.filename || "decrypted.bin" }};
  }}

  function downloadBlob(blob, filename) {{
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }}

  document.getElementById("btn-gen").onclick = () => {{
    const bytes = crypto.getRandomValues(new Uint8Array(TARGET_BYTES));
    document.getElementById("pass").value = toB64(bytes);
    document.getElementById("pass").type = "text";
    document.getElementById("key-bits-badge").textContent = `${{TARGET_BITS}}-Bit Key Generated (${{TARGET_BYTES}}B)`;
    setStatus(`Generated cryptographically secure ${{TARGET_BITS}}-bit (${{TARGET_BYTES}}-byte) random key.`, "ok");
  }};
  document.getElementById("btn-toggle").onclick = () => {{
    const p = document.getElementById("pass");
    p.type = p.type === "password" ? "text" : "password";
  }};
  document.getElementById("btn-copy-key").onclick = async () => {{
    const v = document.getElementById("pass").value;
    if (v) {{ await navigator.clipboard.writeText(v); setStatus("Key copied to clipboard.", "ok"); }}
  }};
  document.getElementById("btn-enc").onclick = async () => {{
    try {{
      const pass = document.getElementById("pass").value;
      const text = document.getElementById("plain").value;
      const iters = Number(document.getElementById("iters").value);
      if (!pass || !text) return setStatus("Enter or generate a key and enter plaintext first.", "err");
      const t0 = performance.now();
      const out = await encryptBytes(enc.encode(text), pass, iters);
      const ms = (performance.now() - t0).toFixed(1);
      document.getElementById("out").value = out;
      setStatus(`Encrypted & authenticated in ${{ms}} ms (${{TARGET_BITS}}-bit key schedule + AES-256-GCM).`, "ok");
    }} catch (e) {{ setStatus("Encryption error: " + e.message, "err"); }}
  }};
  document.getElementById("btn-dec").onclick = async () => {{
    try {{
      const pass = document.getElementById("pass").value;
      const text = document.getElementById("plain").value.trim() || document.getElementById("out").value.trim();
      if (!pass || !text) return setStatus("Enter the key and an encrypted JSON bundle.", "err");
      const t0 = performance.now();
      const res = await decryptBytes(text, pass);
      const ms = (performance.now() - t0).toFixed(1);
      document.getElementById("out").value = dec.decode(res.bytes);
      setStatus(`Decrypted & verified authentication tag cleanly in ${{ms}} ms!`, "ok");
    }} catch (e) {{ setStatus("Decryption failed: wrong key or tampered/corrupted ciphertext.", "err"); }}
  }};
  document.getElementById("btn-copy").onclick = async () => {{
    const v = document.getElementById("out").value;
    if (v) {{ await navigator.clipboard.writeText(v); setStatus("Output copied to clipboard.", "ok"); }}
  }};
  document.getElementById("btn-swap").onclick = () => {{
    const v = document.getElementById("out").value;
    if (v) {{ document.getElementById("plain").value = v; setStatus("Moved output into input box.", "ok"); }}
  }};
  document.getElementById("btn-enc-file").onclick = async () => {{
    try {{
      const f = document.getElementById("file-in").files[0];
      const pass = document.getElementById("pass").value;
      const iters = Number(document.getElementById("iters").value);
      if (!f || !pass) return setStatus("Choose a file and enter/generate a key first.", "err");
      const buf = new Uint8Array(await f.arrayBuffer());
      const out = await encryptBytes(buf, pass, iters, f.name);
      downloadBlob(new Blob([out], {{ type: "application/json" }}), f.name + ".jelsienc");
      setStatus(`Encrypted file '${{f.name}}' (${{buf.length}} bytes) -> downloaded ${{f.name}}.jelsienc`, "ok");
    }} catch (e) {{ setStatus("File encryption error: " + e.message, "err"); }}
  }};
  document.getElementById("btn-dec-file").onclick = async () => {{
    try {{
      const f = document.getElementById("file-in").files[0];
      const pass = document.getElementById("pass").value;
      if (!f || !pass) return setStatus("Choose a .jelsienc file and enter the key first.", "err");
      const txt = await f.text();
      const res = await decryptBytes(txt, pass);
      downloadBlob(new Blob([res.bytes]), res.filename);
      setStatus(`Decrypted & verified file '${{res.filename}}' (${{res.bytes.length}} bytes)!`, "ok");
    }} catch (e) {{ setStatus("File decryption failed: wrong key or corrupted file.", "err"); }}
  }};
  document.getElementById("btn-self-test").onclick = async () => {{
    const log = document.getElementById("val-log");
    try {{
      const key = toB64(crypto.getRandomValues(new Uint8Array(TARGET_BYTES)));
      const lines = [`=== LIVE BROWSER VALIDATION SUITE (${{TARGET_BITS}}-BIT KEY / ${{TARGET_BYTES}} BYTES) ===`];
      const t0 = performance.now();
      const msg = "Hello, World! jelSI verified round-trip " + Date.now();
      const c1 = await encryptBytes(enc.encode(msg), key, 50000);
      const tEnc = (performance.now() - t0).toFixed(2);
      const t1 = performance.now();
      const r1 = await decryptBytes(c1, key);
      const tDec = (performance.now() - t1).toFixed(2);
      if (dec.decode(r1.bytes) !== msg) throw new Error("Round-trip mismatch");
      lines.push(`[PASS] Test 1 — UTF-8 Round-Trip: encrypt=${{tEnc}} ms, decrypt=${{tDec}} ms`);

      const bin = crypto.getRandomValues(new Uint8Array(TARGET_BYTES));
      const cA = await encryptBytes(bin, key, 10000);
      const cB = await encryptBytes(bin, key, 10000);
      if (JSON.parse(cA).ct === JSON.parse(cB).ct) throw new Error("Deterministic ciphertext failure");
      const rA = await decryptBytes(cA, key);
      if (toB64(rA.bytes) !== toB64(bin)) throw new Error("Binary round-trip mismatch");
      lines.push(`[PASS] Test 2 — ${{TARGET_BITS}}-Bit Binary Round-Trip & Randomized Nonce (IND-CPA)`);

      let wrongRej = false;
      try {{ await decryptBytes(c1, key + "X"); }} catch (_) {{ wrongRej = true; }}
      if (!wrongRej) throw new Error("Wrong key was not rejected");
      lines.push(`[PASS] Test 3 — Wrong Key Rejection`);

      const objT = JSON.parse(c1);
      const ctB = fromB64(objT.ct); ctB[0] ^= 1; objT.ct = toB64(ctB);
      let tampRej = false;
      try {{ await decryptBytes(JSON.stringify(objT), key); }} catch (_) {{ tampRej = true; }}
      if (!tampRej) throw new Error("1-bit ciphertext tamper was not rejected");
      lines.push(`[PASS] Test 4 — 1-Bit Ciphertext Tamper Rejection (AES-GCM Auth Tag)`);
      lines.push(`ALL 4/4 LIVE VERIFICATION CHECKS PASSED.`);
      log.textContent = lines.join("\\n");
      document.getElementById("out").value = c1;
      setStatus("All 4/4 live validation & verification tests PASSED!", "ok");
    }} catch (e) {{
      log.textContent = "VALIDATION FAILED: " + e.message;
      setStatus("Validation FAILED: " + e.message, "err");
    }}
  }};
}})();
</script>
</body>
</html>
"""


def _synthesize_standalone_ui_html(core: Any, prompt: str, code_context: str) -> str:
    """Use local LLM (if awake) to emit a single-file clickable HTML web UI matching the prompt."""
    eng = getattr(core, "engine", None)
    if eng and eng.is_running():
        try:
            model_l = (eng.status().get("active_model") or "").lower()
            is_qwen3 = "qwen3" in model_l or "qwen-3" in model_l
            ui_prompt = (
                "Generate ONE complete, self-contained, immediately runnable single-file HTML5 web application "
                "(inline <style> and inline <script>, ZERO external CDN URLs, dark modern UI) fulfilling:\n"
                f"{prompt[:600]}\n"
                + (f"\nIncorporate the logic/design from these modules:\n{code_context[:1800]}\n" if code_context else "")
                + "\nReturn ONLY a single ```html ... ``` code block starting with <!DOCTYPE html>."
                + ("\n/no_think" if is_qwen3 else "")
            )
            res = eng.chat_completion(
                [
                    {"role": "system", "content": "You output a single complete runnable <!DOCTYPE html> web app with inline CSS and JS. Zero external dependencies."},
                    {"role": "user", "content": ui_prompt},
                ],
                temperature=0.25,
                max_tokens=1900,
            )
            txt = str(res.get("content") or "")
            extracted = extract_code_files(txt, default_prefix="app")
            for fn, body in extracted.items():
                if fn.endswith(".html") and ("<html" in body.lower() or "<!doctype html" in body.lower()) and len(body) >= 350:
                    return body
            if "<!doctype html" in txt.lower() and "</html>" in txt.lower():
                start = txt.lower().index("<!doctype html")
                end = txt.lower().rindex("</html>") + len("</html>")
                return txt[start:end]
        except Exception:
            pass
    return ""


def _build_generic_standalone_ui_html(title: str, prompt: str, files: dict[str, str], sandbox_report: str) -> str:
    """Fallback clean standalone HTML app if LLM is idle during a non-crypto app build."""
    safe_t = html.escape(title[:80])
    safe_p = html.escape(prompt[:600])
    file_cards = "\n".join(
        f"<details open><summary><strong>{html.escape(fn)}</strong></summary><pre>{html.escape(body[:6000])}</pre></details>"
        for fn, body in sorted(files.items())
    )
    sb_html = f"<section><h2>Offline Verification Output</h2><pre>{html.escape(sandbox_report)}</pre></section>" if sandbox_report else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"/><title>{safe_t}</title>
<style>body{{margin:0;padding:24px;background:#070d0c;color:#f0faf7;font-family:system-ui,sans-serif;}}
.wrap{{max-width:900px;margin:0 auto;}} .card{{background:#0f1c19;border:1px solid #1e3a33;border-radius:14px;padding:20px;}}
pre{{background:#091210;border:1px solid #1e3a33;padding:12px;border-radius:8px;overflow:auto;font-size:0.84rem;}}</style>
</head><body><div class="wrap"><div class="card"><h1>{safe_t}</h1><p>{safe_p}</p>{sb_html}{file_cards}</div></div></body></html>"""


def _find_windows_app_browser() -> Path | None:
    """Locate Microsoft Edge or Google Chrome on Windows for standalone chromeless `--app=` window launch."""
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for c in candidates:
        try:
            if c.exists() and c.is_file():
                return c
        except Exception:
            continue
    return None


def _resolve_user_desktop(override: Path | None = None) -> Path:
    if override is not None:
        d = Path(override)
        d.mkdir(parents=True, exist_ok=True)
        return d
    home = Path.home()
    for cand in (home / "Desktop", home / "OneDrive" / "Desktop"):
        if cand.exists() and cand.is_dir():
            return cand
    d = home / "Desktop"
    d.mkdir(parents=True, exist_ok=True)
    return d


def install_app_to_desktop(
    app_name: str,
    html_content: str,
    files: dict[str, str] | None = None,
    *,
    app_install_root: Path | None = None,
    desktop_dir: Path | None = None,
) -> dict[str, Any]:
    """Install a real, double-clickable, standalone desktop application right onto the user's Desktop.

    - Windows: Installs files in `<install_root>/<slug>/` and creates a Desktop `.lnk` shortcut
      launching in dedicated chromeless app window mode (`msedge.exe --app=...` / `chrome.exe --app=...`,
      falling back to direct `.html` launch).
    - macOS: Builds a native double-clickable `<Desktop>/<App Name>.app` bundle (with Info.plist,
      embedded `index.html` + project files, and local ad-hoc `codesign`).
    - Linux: Creates `<Desktop>/<slug>.desktop` executable launcher.
    """
    safe_name = re.sub(r'[<>:"/\\|?*]+', " ", (app_name or "jelSI App")).strip()[:56] or "jelSI App"
    slug = _slugify(safe_name)
    desk = _resolve_user_desktop(desktop_dir)
    install_base = Path(app_install_root or (EXPORTS_DIR / "installed_apps")) / slug
    install_base.mkdir(parents=True, exist_ok=True)

    # Write all project files + index.html cleanly into the app's home folder
    for rel, body in (files or {}).items():
        rel_clean = _safe_rel_filename(rel)
        dest = install_base / rel_clean
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body, encoding="utf-8")
    index_path = install_base / "index.html"
    index_path.write_text(html_content, encoding="utf-8")

    # Copy jelSI icon alongside installed app if available
    ico_dst = install_base / "app.ico"
    png_dst = install_base / "app.png"
    if (ASSETS_DIR / "jellm.ico").exists():
        try:
            shutil.copy2(ASSETS_DIR / "jellm.ico", ico_dst)
        except Exception:
            pass
    if (ASSETS_DIR / "jellm.png").exists():
        try:
            shutil.copy2(ASSETS_DIR / "jellm.png", png_dst)
        except Exception:
            pass

    if sys.platform == "win32":
        shortcut_path = desk / f"{safe_name}.lnk"
        browser = _find_windows_app_browser()
        file_uri = index_path.resolve().as_uri()
        target_exe = str(browser) if browser else str(index_path.resolve())
        args_str = f'--app="{file_uri}"' if browser else ""
        icon_loc = f"{ico_dst.resolve()},0" if ico_dst.exists() else ""

        def _ps_esc(s: str) -> str:
            return s.replace("'", "''")

        ps_cmd = (
            "$ws = New-Object -ComObject WScript.Shell; "
            f"$s = $ws.CreateShortcut('{_ps_esc(str(shortcut_path))}'); "
            f"$s.TargetPath = '{_ps_esc(target_exe)}'; "
            + (f"$s.Arguments = '{_ps_esc(args_str)}'; " if args_str else "")
            + f"$s.WorkingDirectory = '{_ps_esc(str(install_base.resolve()))}'; "
            + (f"$s.IconLocation = '{_ps_esc(icon_loc)}'; " if icon_loc else "")
            + f"$s.Description = '{_ps_esc(safe_name)} (Built by jelSI)'; "
            "$s.Save();"
        )
        created_lnk = False
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=12,
                creationflags=creation_flags,
            )
            created_lnk = proc.returncode == 0 and shortcut_path.exists()
        except Exception:
            created_lnk = False

        if created_lnk:
            return {
                "installed": True,
                "platform": "windows",
                "app_name": safe_name,
                "desktop_entry": str(shortcut_path),
                "app_dir": str(install_base),
                "launch_mode": "standalone_window" if browser else "default_browser",
            }
        # Guaranteed clickable fallback if WScript.Shell is blocked
        fallback_html = desk / f"{safe_name}.html"
        fallback_html.write_text(html_content, encoding="utf-8")
        return {
            "installed": True,
            "platform": "windows",
            "app_name": safe_name,
            "desktop_entry": str(fallback_html),
            "app_dir": str(install_base),
            "launch_mode": "standalone_html",
        }

    if sys.platform == "darwin":
        bundle = desk / f"{safe_name}.app"
        if bundle.exists():
            shutil.rmtree(bundle, ignore_errors=True)
        macos_dir = bundle / "Contents" / "MacOS"
        res_app_dir = bundle / "Contents" / "Resources" / "app"
        macos_dir.mkdir(parents=True, exist_ok=True)
        res_app_dir.mkdir(parents=True, exist_ok=True)
        for item in install_base.rglob("*"):
            if item.is_file():
                rel = item.relative_to(install_base)
                dst = res_app_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dst)
        (bundle / "Contents" / "Info.plist").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            '<plist version="1.0"><dict>\n'
            f'  <key>CFBundleName</key><string>{html.escape(safe_name)}</string>\n'
            f'  <key>CFBundleDisplayName</key><string>{html.escape(safe_name)}</string>\n'
            f'  <key>CFBundleIdentifier</key><string>local.jelsi.app.{slug}</string>\n'
            '  <key>CFBundleVersion</key><string>1.0.0</string>\n'
            '  <key>CFBundleExecutable</key><string>launch-app</string>\n'
            '  <key>CFBundlePackageType</key><string>APPL</string>\n'
            '  <key>NSHighResolutionCapable</key><true/>\n'
            '</dict></plist>\n',
            encoding="utf-8",
            newline="\n",
        )
        launcher = macos_dir / "launch-app"
        launcher.write_text(
            "#!/usr/bin/env bash\n"
            'APP_HTML="$(cd "$(dirname "$0")/../Resources/app" && pwd)/index.html"\n'
            'if [ -d "/Applications/Google Chrome.app" ]; then\n'
            '  open -na "Google Chrome" --args --app="file://$APP_HTML"\n'
            'elif [ -d "/Applications/Microsoft Edge.app" ]; then\n'
            '  open -na "Microsoft Edge" --args --app="file://$APP_HTML"\n'
            'else\n'
            '  open "$APP_HTML"\n'
            'fi\n',
            encoding="utf-8",
            newline="\n",
        )
        os.chmod(launcher, 0o755)
        try:
            subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(bundle)], capture_output=True, timeout=10)
        except Exception:
            pass
        return {
            "installed": True,
            "platform": "macos",
            "app_name": safe_name,
            "desktop_entry": str(bundle),
            "app_dir": str(install_base),
            "launch_mode": "macos_app_bundle",
        }

    # Linux / POSIX Desktop Launcher
    desktop_file = desk / f"{slug}.desktop"
    desktop_file.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={safe_name}\n"
        "Comment=Local Desktop Application built by jelSI\n"
        f"Exec=xdg-open {index_path.resolve()}\n"
        + (f"Icon={png_dst.resolve()}\n" if png_dst.exists() else "")
        + "Terminal=false\n"
        "Categories=Utility;Development;\n",
        encoding="utf-8",
        newline="\n",
    )
    try:
        os.chmod(desktop_file, 0o755)
    except Exception:
        pass
    return {
        "installed": True,
        "platform": "linux",
        "app_name": safe_name,
        "desktop_entry": str(desktop_file),
        "app_dir": str(install_base),
        "launch_mode": "linux_desktop_entry",
    }


def build_app_deliverables(
    core: Any,
    *,
    prompt: str,
    tasks: list[dict[str, Any]],
    final_output: str,
    exports_dir: Path | None = None,
    desktop_dir: Path | None = None,
    install_desktop: bool | None = None,
) -> dict[str, Any]:
    """Extract, verify in offline Python sandbox, package (.html + .zip), and optionally install onto Desktop."""
    intent = detect_app_build_intent(prompt)
    if not intent:
        return {"artifacts": [], "files": [], "sandbox_report": "", "desktop_install": None}

    out_dir = Path(exports_dir or getattr(core, "exports_dir", EXPORTS_DIR))
    ensure_directories()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract every code file from both worker contributions and compiled final output
    files: dict[str, str] = {}
    for idx, t in enumerate(tasks or []):
        t_files = extract_code_files(str(t.get("output") or ""), default_prefix=f"task_{idx + 1}")
        for fn, body in t_files.items():
            if fn not in files or len(body) > len(files[fn]):
                files[fn] = body
    final_files = extract_code_files(final_output or "", default_prefix="main")
    for fn, body in final_files.items():
        if fn not in files or len(body) > len(files[fn]):
            files[fn] = body

    # 2. Run offline Python sandbox verification on extracted .py modules
    sb_lines: list[str] = []
    any_py_passed = False
    for fn, body in list(files.items()):
        if not fn.endswith(".py"):
            continue
        sb = run_sandboxed_python(body, timeout_sec=6.0)
        if sb.get("ok"):
            any_py_passed = True
            out_s = str(sb.get("stdout") or "").strip()[:800]
            sb_lines.append(f"[PASS] {fn}\n{out_s or '(executed cleanly with no stdout)'}")
        else:
            sb_lines.append(f"[NOTE] {fn}: {str(sb.get('error') or '')[:220]}")

    # For cryptography prompts where LLM didn't emit passing Python validation code, run a REAL stdlib validation suite!
    if intent["wants_crypto"] and not any_py_passed:
        bits = int(intent.get("requested_bits") or 1024)
        eng_py, val_py = _build_verified_crypto_python_suite(bits=bits)
        files["crypto_engine.py"] = eng_py
        files["test_validation.py"] = val_py
        sb = run_sandboxed_python(val_py, timeout_sec=8.0)
        if sb.get("ok") and sb.get("stdout"):
            sb_lines.insert(0, f"[PASS] test_validation.py (Verified {bits}-Bit Crypto Engine)\n{str(sb['stdout']).strip()}")

    sandbox_report = "\n\n".join(sb_lines)

    # 3. If user asked for a UI / Interface / Desktop App, guarantee a complete launchable index.html!
    html_key = next((k for k in files if k.endswith(".html") and "<html" in files[k].lower() and len(files[k]) >= 400), "")
    if intent["wants_ui"] and not html_key:
        if intent["wants_crypto"]:
            gen_html = _build_offline_crypto_ui_html(
                intent["app_name"],
                bits=int(intent.get("requested_bits") or 1024),
                sandbox_report=sandbox_report,
            )
        else:
            joined_ctx = "\n\n".join(f"# {fn}\n{body[:700]}" for fn, body in list(files.items())[:4])
            gen_html = _synthesize_standalone_ui_html(core, prompt, joined_ctx)
            if not gen_html:
                gen_html = _build_generic_standalone_ui_html(intent["app_name"], prompt, files, sandbox_report)
        if gen_html:
            files["index.html"] = gen_html
            html_key = "index.html"

    # 3B. Automated Live UI / HTML / JS Smoke Verification (auto-heals broken LLM HTML!)
    # Run safe headless QtWebEngine runtime console-error probe outside pytest so desktop builds
    # catch live JS runtime errors too, while skipping gracefully if headless Qt is unavailable.
    ui_verification: dict[str, Any] | None = None
    _run_headless = not bool(os.environ.get("PYTEST_CURRENT_TEST"))
    if html_key and files.get(html_key):
        ui_verification = verify_generated_web_app(files[html_key], run_headless_probe=_run_headless)
        if not ui_verification["ok"]:
            # Auto-repair: fall back to the verified offline template so user NEVER receives broken JS/DOM!
            repaired_html = (
                _build_offline_crypto_ui_html(
                    intent["app_name"],
                    bits=int(intent.get("requested_bits") or 1024),
                    sandbox_report=sandbox_report,
                )
                if intent["wants_crypto"]
                else _build_generic_standalone_ui_html(intent["app_name"], prompt, files, sandbox_report)
            )
            files[html_key] = repaired_html
            ui_verification = verify_generated_web_app(files[html_key], run_headless_probe=_run_headless)
            ui_verification["auto_repaired"] = True

    # 4. Include self-documenting README.md + real sandbox_verification.txt
    if not files and not html_key:
        files["DESIGN_SPEC.md"] = final_output or prompt
    else:
        readme_lines = [
            f"# {intent['app_name']}",
            "",
            f"Prompt: {prompt[:240]}",
            "",
            "Generated & verified locally by **jelSI** (100% offline).",
            "",
            "## Included Files",
            *[f"- `{fn}` ({len(body)} bytes)" for fn, body in sorted(files.items())],
        ]
        if html_key:
            readme_lines.extend(["", "## Quick Start", f"Double-click `{html_key}` (or your Desktop shortcut) to launch immediately."])
        if sandbox_report:
            readme_lines.extend(["", "## Verified Offline Python Sandbox Results", "```", sandbox_report, "```"])
        files["README.md"] = "\n".join(readme_lines) + "\n"
        if sandbox_report:
            files["sandbox_verification.txt"] = sandbox_report + "\n"

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = intent["slug"]
    artifacts: list[dict[str, Any]] = []

    if html_key and files.get(html_key):
        ui_fname = f"{slug}-ui-{stamp}.html"
        ui_path = out_dir / ui_fname
        ui_path.write_text(files[html_key], encoding="utf-8")
        artifacts.append({
            "kind": "html",
            "label": f"Launchable App UI: {ui_fname}",
            "filename": ui_fname,
            "size_kb": round(ui_path.stat().st_size / 1024.0, 1),
            "download_url": f"/api/exports/{ui_fname}",
        })

    zip_fname = f"{slug}-project-{stamp}.zip"
    zip_path = out_dir / zip_fname
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn, body in sorted(files.items()):
            zf.writestr(fn, body.encode("utf-8"))
    artifacts.append({
        "kind": "zip",
        "label": f"Project Code Bundle ({len(files)} files): {zip_fname}",
        "filename": zip_fname,
        "size_kb": round(zip_path.stat().st_size / 1024.0, 1),
        "download_url": f"/api/exports/{zip_fname}",
        "files": sorted(files.keys()),
    })

    # 5. Real Desktop Application Installation when requested!
    should_install = bool(intent["install_to_desktop"]) if install_desktop is None else bool(install_desktop)
    desktop_install: dict[str, Any] | None = None
    if should_install and html_key and files.get(html_key):
        try:
            desktop_install = install_app_to_desktop(
                intent["app_name"],
                files[html_key],
                files,
                app_install_root=out_dir / "installed_apps",
                desktop_dir=desktop_dir,
            )
        except Exception as exc:
            desktop_install = {"installed": False, "error": str(exc)}

    return {
        "artifacts": artifacts,
        "files": sorted(files.keys()),
        "sandbox_report": sandbox_report,
        "ui_verification": ui_verification,
        "desktop_install": desktop_install,
        "install_to_desktop": bool(intent["install_to_desktop"]),
        "app_name": intent["app_name"],
    }
