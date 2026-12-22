"""In-App Local Browser Agent for jelSI (0 MB Extra Dependencies).

Reuses the already-bundled PySide6 QtWebEngine (Chromium) inside a short, isolated
offscreen subprocess so jelSI can:
  - Open & inspect local dev servers (localhost / 127.0.0.1) or generated HTML apps even 100% OFFLINE
  - Open & interact with live JS web pages when Internet Access is explicitly enabled
  - Execute structured action sequences: click(selector), type(selector, text), wait(ms), scroll(y)
  - Capture visible DOM text, interactive controls inventory, JS console errors, and PNG screenshots
    (saved into data/exports/ so Vision models & users can inspect them directly).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any

from ..paths import EXPORTS_DIR, ensure_directories

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _validate_browser_url(
    url: str,
    *,
    internet_cfg: dict[str, Any] | None = None,
    offline_mode: bool = False,
    allowed_local_roots: list[Path] | None = None,
) -> tuple[str, bool]:
    """Validate URL against jelSI offline & domain guardrails. Returns (normalized_url, is_local)."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("URL is required.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        if raw.startswith(("localhost", "127.0.0.1", "[::1]")):
            raw = "http://" + raw
        else:
            raw = "https://" + raw
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme == "file":
        target = Path(urllib.parse.unquote(parsed.path.lstrip("/") if sys.platform == "win32" and re.match(r"^/[A-Za-z]:", parsed.path) else parsed.path)).resolve()
        roots = [r.resolve() for r in (allowed_local_roots or []) if r]
        if roots and not any(target.is_relative_to(r) for r in roots):
            raise PermissionError(f"Local file '{target}' is outside approved workspace/exports directories.")
        if not target.exists():
            raise FileNotFoundError(f"Local file not found: {target}")
        return target.as_uri(), True

    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {scheme}")

    host = (parsed.hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return raw, True

    # External URL: strictly enforce offline_mode + internet.enabled + domain ACLs
    inet = internet_cfg or {}
    if offline_mode or not bool(inet.get("enabled", False)):
        raise PermissionError(
            "External browser navigation blocked: Internet Access is disabled or Offline Mode is active. "
            "(Localhost / 127.0.0.1 URLs remain available offline.)"
        )
    blocked = [str(d).lower().strip() for d in (inet.get("blocked_domains") or []) if str(d).strip()]
    for bd in blocked:
        if host == bd or host.endswith("." + bd):
            raise PermissionError(f"Domain '{host}' is blocked by your Internet Guardrails.")
    allowed = [str(d).lower().strip() for d in (inet.get("allowed_domains") or []) if str(d).strip()]
    if allowed and not any(host == ad or host.endswith("." + ad) for ad in allowed):
        raise PermissionError(f"Domain '{host}' is not in your Allowed Domains list.")
    return raw, False


def run_local_browser_session(
    url: str,
    *,
    actions: list[dict[str, Any]] | None = None,
    take_screenshot: bool = False,
    exports_dir: Path | None = None,
    internet_cfg: dict[str, Any] | None = None,
    offline_mode: bool = False,
    allowed_local_roots: list[Path] | None = None,
    viewport_width: int = 1280,
    viewport_height: int = 800,
    timeout_sec: float = 16.0,
) -> dict[str, Any]:
    """Run a bounded headless Chromium (PySide6 QtWebEngine) browser inspection & interaction session."""
    norm_url, is_local = _validate_browser_url(
        url,
        internet_cfg=internet_cfg,
        offline_mode=offline_mode,
        allowed_local_roots=allowed_local_roots,
    )
    clean_actions: list[dict[str, Any]] = []
    for a in (actions or [])[:12]:
        if isinstance(a, dict) and a.get("type"):
            clean_actions.append({
                "type": str(a["type"]).strip().lower(),
                "selector": str(a.get("selector") or "")[:240],
                "text": str(a.get("text") or "")[:1000],
                "ms": max(50, min(3000, int(a.get("ms") or 350))),
                "y": int(a.get("y") or 400),
            })

    shot_path: Path | None = None
    if take_screenshot:
        ensure_directories()
        out_dir = Path(exports_dir or EXPORTS_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        shot_path = out_dir / f"browser-capture-{stamp}.png"

    spec = {
        "url": norm_url,
        "actions": clean_actions,
        "screenshot_path": str(shot_path) if shot_path else "",
        "width": max(480, min(1920, int(viewport_width))),
        "height": max(360, min(1440, int(viewport_height))),
    }

    runner_script = r'''
import json, os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
if sys.platform != "darwin":
    os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu-sandbox")
spec = json.loads(sys.argv[1])
from PySide6.QtCore import QUrl, QTimer
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView

console_errs = []
action_log = []

class _AgentPage(QWebEnginePage):
    def javaScriptConsoleMessage(self, lvl, msg, ln, src):
        if int(lvl) >= 2:
            console_errs.append(f"L{ln}: {msg}")

app = QApplication([])
view = QWebEngineView()
page = _AgentPage(view)
view.setPage(page)
view.resize(int(spec["width"]), int(spec["height"]))
view.show()

def _finish():
    js_extract = """
    (() => {
      const txt = (document.body ? document.body.innerText : '') || '';
      const controls = Array.from(document.querySelectorAll('a,button,input,textarea,select')).slice(0, 35).map(el => ({
        tag: el.tagName.toLowerCase(),
        id: el.id || '',
        text: (el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || '').trim().slice(0, 80),
        type: el.type || ''
      }));
      return JSON.stringify({
        title: document.title || '',
        url: location.href || '',
        text: txt.slice(0, 6000),
        controls: controls
      });
    })()
    """
    def _on_dom(raw):
        shot_saved = False
        if spec.get("screenshot_path"):
            try:
                pix = view.grab()
                shot_saved = bool(pix.save(spec["screenshot_path"], "PNG"))
            except Exception:
                shot_saved = False
        try:
            dom = json.loads(raw) if isinstance(raw, str) else {}
        except Exception:
            dom = {"title": "", "url": spec["url"], "text": str(raw or "")[:4000], "controls": []}
        out = {
            "ok": True,
            "title": dom.get("title", ""),
            "url": dom.get("url", spec["url"]),
            "text": dom.get("text", ""),
            "controls": dom.get("controls", []),
            "actions_run": action_log,
            "console_errors": console_errs[:20],
            "screenshot_saved": shot_saved,
        }
        print("BROWSER_AGENT_JSON:" + json.dumps(out, ensure_ascii=False), flush=True)
        app.quit()
    page.runJavaScript(js_extract, _on_dom)

def _run_actions(idx=0):
    acts = spec.get("actions") or []
    if idx >= len(acts):
        QTimer.singleShot(300, _finish)
        return
    a = acts[idx]
    t = a.get("type", "")
    sel = json.dumps(a.get("selector", ""))
    txt = json.dumps(a.get("text", ""))
    if t == "wait":
        action_log.append(f"wait({a.get('ms', 350)}ms)")
        QTimer.singleShot(int(a.get("ms", 350)), lambda: _run_actions(idx + 1))
        return
    if t == "click":
        js = f"(() => {{ const el = document.querySelector({sel}); if (!el) return 'not_found'; el.click(); return 'clicked'; }})()"
    elif t == "type":
        js = f"(() => {{ const el = document.querySelector({sel}); if (!el) return 'not_found'; el.focus(); el.value = {txt}; el.dispatchEvent(new Event('input', {{bubbles:true}})); el.dispatchEvent(new Event('change', {{bubbles:true}})); return 'typed'; }})()"
    elif t == "scroll":
        js = f"(() => {{ window.scrollBy(0, {int(a.get('y', 400))}); return 'scrolled'; }})()"
    else:
        action_log.append(f"skip:{t}")
        _run_actions(idx + 1)
        return
    def _after(res):
        action_log.append(f"{t}({a.get('selector') or a.get('y', '')})={res}")
        QTimer.singleShot(250, lambda: _run_actions(idx + 1))
    page.runJavaScript(js, _after)

def _on_loaded(ok):
    if not ok:
        print("BROWSER_AGENT_JSON:" + json.dumps({"ok": False, "error": "Page failed to load", "url": spec["url"], "console_errors": console_errs}), flush=True)
        app.quit()
        return
    QTimer.singleShot(350, lambda: _run_actions(0))

view.loadFinished.connect(_on_loaded)
QTimer.singleShot(11000, _finish)
view.load(QUrl(spec["url"]))
app.exec()
'''

    py_exe = sys.executable if not getattr(sys, "frozen", False) else (shutil.which("python") or shutil.which("python3") or "")
    if py_exe:
        try:
            proc = subprocess.run(
                [py_exe, "-c", runner_script, json.dumps(spec)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            for ln in (proc.stdout or "").splitlines():
                if ln.startswith("BROWSER_AGENT_JSON:"):
                    data = json.loads(ln[len("BROWSER_AGENT_JSON:"):])
                    data["is_local"] = is_local
                    if shot_path and data.get("screenshot_saved") and shot_path.exists():
                        data["screenshot_filename"] = shot_path.name
                        data["screenshot_url"] = f"/api/exports/{shot_path.name}"
                    return data
        except Exception as exc:
            _fallback_err = str(exc)
    else:
        _fallback_err = "Subprocess Python unavailable in frozen mode"

    # Graceful lightweight HTTP fallback (works inside frozen exe too for simple DOM text reads)
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(norm_url, timeout=8) as resp:
            raw_html = resp.read(250_000).decode("utf-8", errors="ignore")
        title_m = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE | re.DOTALL)
        clean_txt = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", raw_html, flags=re.IGNORECASE)
        clean_txt = re.sub(r"<[^>]+>", " ", clean_txt)
        clean_txt = re.sub(r"\s+", " ", clean_txt).strip()[:5000]
        return {
            "ok": True,
            "mode": "http_fallback",
            "note": f"Used lightweight HTTP text inspector ({_fallback_err})",
            "is_local": is_local,
            "title": (title_m.group(1).strip() if title_m else ""),
            "url": norm_url,
            "text": clean_txt,
            "controls": [],
            "actions_run": [],
            "console_errors": [],
            "screenshot_saved": False,
        }
    except Exception as exc:
        return {
            "ok": False,
            "is_local": is_local,
            "url": norm_url,
            "error": f"Browser inspection failed: {exc}",
            "console_errors": [],
        }
