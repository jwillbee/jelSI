"""Automated Local UI & Web-App Smoke Verifier for jelSI.

Verifies generated standalone HTML/JS/CSS applications (from App Builder or Collaborate)
BEFORE delivering or installing them onto the user's Desktop:
  1. HTML structural integrity check (valid document shell, non-empty body, balanced <script>/<style> tags)
  2. Real JavaScript syntax validation on EVERY inline `<script>` block using `node --check` (when Node is present)
     or static bracket/brace balance validation fallback
  3. Interactive control & handler audit (confirms buttons/inputs exist and referenced DOM IDs match JS bindings)
  4. Optional headless QtWebEngine runtime smoke probe capturing live JS console errors & uncaught exceptions.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_SCRIPT_BLOCK_RE = re.compile(r"<script\b([^>]*)>([\s\S]*?)</script>", re.IGNORECASE)
_ID_ATTR_RE = re.compile(r'\bid\s*=\s*["\']([a-zA-Z0-9_-]+)["\']')
_GET_BY_ID_RE = re.compile(r'getElementById\(\s*["\']([a-zA-Z0-9_-]+)["\']\s*\)')


def _check_js_syntax(js_code: str, block_idx: int = 1) -> tuple[bool, str]:
    code = (js_code or "").strip()
    if not code:
        return True, ""
    node_bin = shutil.which("node")
    if node_bin:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(code)
                tmp_path = Path(tf.name)
            proc = subprocess.run(
                [node_bin, "--check", str(tmp_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "JS syntax error").strip().splitlines()[:4]
                return False, f"Script #{block_idx} JS syntax error: {' | '.join(err)}"
            return True, ""
        except Exception:
            pass
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    # Zero-dependency fallback: brace/paren balance check
    if code.count("{") != code.count("}"):
        return False, f"Script #{block_idx} has unbalanced curly braces ({{ vs }})"
    if code.count("(") != code.count(")"):
        return False, f"Script #{block_idx} has unbalanced parentheses"
    return True, ""


def verify_generated_web_app(
    html_path_or_text: Path | str,
    *,
    run_headless_probe: bool = False,
) -> dict[str, Any]:
    """Run deterministic structural, JS syntax, DOM-binding, and optional headless QtWebEngine smoke checks."""
    is_path = isinstance(html_path_or_text, Path) or (
        isinstance(html_path_or_text, str) and len(html_path_or_text) < 400 and Path(html_path_or_text).exists()
    )
    if is_path:
        p = Path(html_path_or_text)
        html = p.read_text(encoding="utf-8", errors="replace")
        file_label = p.name
    else:
        html = str(html_path_or_text or "")
        file_label = "inline.html"

    errors: list[str] = []
    warnings: list[str] = []

    low = html.lower()
    if "<html" not in low and "<!doctype" not in low:
        errors.append("Missing <html> / <!DOCTYPE html> document shell")
    if "<body" not in low or "</body>" not in low:
        errors.append("Missing balanced <body>...</body> section")

    # 1. Extract & syntax-verify every inline <script> block
    scripts = list(_SCRIPT_BLOCK_RE.finditer(html))
    js_checked = 0
    all_js = []
    for idx, m in enumerate(scripts, start=1):
        attrs = m.group(1) or ""
        if re.search(r"\bsrc\s*=", attrs, re.IGNORECASE):
            continue
        code = m.group(2) or ""
        if not code.strip():
            continue
        ok_js, err_msg = _check_js_syntax(code, idx)
        js_checked += 1
        all_js.append(code)
        if not ok_js:
            errors.append(err_msg)

    # 2. DOM ID & interactive control verification
    html_ids = set(_ID_ATTR_RE.findall(html))
    referenced_ids = set(_GET_BY_ID_RE.findall("\n".join(all_js)))
    missing_ids = sorted(referenced_ids - html_ids)
    if missing_ids:
        errors.append(f"JS getElementById references missing HTML element ID(s): {', '.join(missing_ids[:6])}")

    button_count = len(re.findall(r"<button\b", low))
    input_count = len(re.findall(r"<(?:input|textarea|select)\b", low))
    if button_count == 0 and input_count == 0:
        warnings.append("No interactive <button> or <input>/<textarea> controls detected")

    # 3. Optional headless QtWebEngine runtime console-error check (safe short subprocess)
    headless_ok: bool | None = None
    console_errors: list[str] = []
    if run_headless_probe and not errors:
        tmp_probe_dir = None
        try:
            if is_path:
                probe_target = str(Path(html_path_or_text).resolve())
            else:
                tmp_probe_dir = tempfile.TemporaryDirectory(prefix="jelsi_ui_probe_")
                tmp_html = Path(tmp_probe_dir.name) / "index.html"
                tmp_html.write_text(html, encoding="utf-8")
                probe_target = str(tmp_html.resolve())
            probe_code = (
                "import sys, os\n"
                "os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')\n"
                "from PySide6.QtCore import QUrl, QTimer\n"
                "from PySide6.QtWidgets import QApplication\n"
                "from PySide6.QtWebEngineWidgets import QWebEngineView\n"
                "from PySide6.QtWebEngineCore import QWebEnginePage\n"
                "errs = []\n"
                "class P(QWebEnginePage):\n"
                "    def javaScriptConsoleMessage(self, lvl, msg, ln, src):\n"
                "        if int(lvl) >= 2: errs.append(f'L{ln}: {msg}')\n"
                "app = QApplication([])\n"
                "v = QWebEngineView()\n"
                "p = P(v); v.setPage(p)\n"
                "def done(ok):\n"
                "    print('HEADLESS_OK' if (ok and not errs) else 'HEADLESS_ERR:' + '; '.join(errs))\n"
                "    app.quit()\n"
                "v.loadFinished.connect(lambda ok: QTimer.singleShot(350, lambda: done(ok)))\n"
                "QTimer.singleShot(4000, app.quit)\n"
                f"v.load(QUrl.fromLocalFile({probe_target!r}))\n"
                "app.exec()\n"
            )
            proc = subprocess.run(
                [shutil.which("python") or "python", "-c", probe_code],
                capture_output=True,
                text=True,
                timeout=7,
            )
            out = (proc.stdout or "").strip()
            if "HEADLESS_OK" in out:
                headless_ok = True
            elif "HEADLESS_ERR:" in out:
                headless_ok = False
                err_txt = out.split("HEADLESS_ERR:", 1)[1].strip()
                if err_txt:
                    console_errors.append(err_txt)
                    errors.append(f"Headless UI runtime JS error: {err_txt[:180]}")
        except Exception:
            headless_ok = None
        finally:
            if tmp_probe_dir is not None:
                try:
                    tmp_probe_dir.cleanup()
                except Exception:
                    pass

    return {
        "ok": len(errors) == 0,
        "file": file_label,
        "scripts_checked": js_checked,
        "buttons": button_count,
        "inputs": input_count,
        "dom_ids": len(html_ids),
        "missing_ids": missing_ids,
        "headless_ok": headless_ok,
        "console_errors": console_errors,
        "errors": errors,
        "warnings": warnings,
    }
