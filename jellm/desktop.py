"""Cross-platform Native Desktop Shell for jelSI (jel Synaptic Intelligence — Windows, macOS, Linux).

Launches the local Starlette/Uvicorn server on an available loopback port, opens a native
PySide6 WebEngine window (falling back to the default web browser if WebEngine is unavailable),
and cleanly terminates both the web server and llama-server when closed.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from .paths import ASSETS_DIR
from .server import JeLLMApp, create_starlette_app


def _find_open_port(preferred: int) -> int:
    for p in (preferred, preferred + 10, preferred + 20, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return preferred


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _wait_ready(url: str, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with _LOCAL_OPENER.open(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def launch_desktop(browser_only: bool = False) -> int:
    core = JeLLMApp()
    cfg = core.config.get()
    preferred_port = int(cfg["app"].get("port", 8420))
    listen_lan = bool(cfg["cluster"].get("listen_lan", False))
    bind_host = "0.0.0.0" if listen_lan else "127.0.0.1"
    port = _find_open_port(preferred_port)
    core._bound_host = bind_host
    core._bound_port = port

    app = create_starlette_app(core)
    core._starlette_app = app
    # log_config=None avoids uvicorn's DefaultFormatter calling sys.stdout.isatty() (crashes under pythonw.exe)
    uv_config = uvicorn.Config(app, host=bind_host, port=port, log_level="warning", log_config=None)
    server = uvicorn.Server(uv_config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    base_url = f"http://127.0.0.1:{port}"
    ready = _wait_ready(f"{base_url}/api/health", timeout=15.0)
    if not ready:
        raise RuntimeError(f"jelSI local API server did not become ready on {base_url}.")

    # Warm up llama-server in the background so the desktop UI opens instantaneously
    if cfg["model"].get("active_backend") == "llama_cpp":
        threading.Thread(target=core.start_configured_engine, daemon=True).start()

    def _run_browser_loop() -> int:
        print(f"jelSI running at {base_url} (Ctrl+C to quit)", flush=True)
        webbrowser.open(base_url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.should_exit = True
            core.shutdown()
        return 0

    if browser_only or "--browser" in sys.argv:
        return _run_browser_loop()

    # Configure Qt/WebEngine environment before importing PySide6
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
    if sys.platform != "darwin":
        os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu-sandbox")

    try:
        from PySide6.QtCore import QObject, QUrl, Signal
        from PySide6.QtGui import QGuiApplication, QIcon
        from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow
    except Exception as exc:
        print(f"PySide6 WebEngine unavailable ({exc}); falling back to browser.", flush=True)
        return _run_browser_loop()

    # Strip macOS LaunchServices -psn_* argument before handing argv to Qt
    qt_argv = [a for a in sys.argv if not str(a).startswith("-psn_")]
    qt_app = QApplication(qt_argv or ["jelSI"])
    qt_app.setApplicationName("jelSI")
    qt_app.setOrganizationName("jelSI")

    # Thread-safe Qt main-thread clipboard bridge for /api/clipboard
    class _ClipboardBridge(QObject):
        copy_requested = Signal(str)

        def __init__(self) -> None:
            super().__init__()
            self.copy_requested.connect(self._do_copy)

        def _do_copy(self, text: str) -> None:
            cb = QGuiApplication.clipboard()
            if cb is not None:
                cb.setText(text)

    cb_bridge = _ClipboardBridge()

    def _qt_clipboard_writer(text: str) -> bool:
        cb_bridge.copy_requested.emit(text)
        return True

    core.clipboard_writer = _qt_clipboard_writer

    # Thread-safe Qt main-thread native folder picker bridge for /api/system/pick-folder
    class _FolderPickerBridge(QObject):
        pick_requested = Signal(str, object, object)

        def __init__(self) -> None:
            super().__init__()
            self.pick_requested.connect(self._do_pick)

        def _do_pick(self, start_dir: str, result_box: list, done_ev: threading.Event) -> None:
            try:
                chosen = QFileDialog.getExistingDirectory(
                    win,
                    "Select Workspace Folder",
                    start_dir or str(Path.home()),
                )
                result_box.append(str(chosen or "").strip())
            except Exception:
                result_box.append("")
            finally:
                done_ev.set()

    folder_bridge = _FolderPickerBridge()

    def _qt_folder_picker(start_dir: str = "") -> str:
        box: list[str] = []
        ev = threading.Event()
        folder_bridge.pick_requested.emit(start_dir, box, ev)
        ev.wait(timeout=120.0)
        return box[0] if box else ""

    core.folder_picker = _qt_folder_picker

    # Thread-safe Qt main-thread Chromium HTML5 -> PDF bridge (0 MB extra, ~300ms publication-grade PDFs!)
    class _PdfRendererBridge(QObject):
        render_requested = Signal(str, str, object, object)

        def __init__(self) -> None:
            super().__init__()
            self._active_pages: list[Any] = []
            self.render_requested.connect(self._do_render)

        def _do_render(self, html_str: str, out_path_str: str, result_box: list, done_ev: threading.Event) -> None:
            try:
                page = QWebEnginePage()
                self._active_pages.append(page)

                def _cleanup(ok: bool) -> None:
                    result_box.append(bool(ok))
                    done_ev.set()
                    try:
                        self._active_pages.remove(page)
                    except ValueError:
                        pass
                    page.deleteLater()

                def _on_loaded(ok: bool) -> None:
                    if not ok:
                        _cleanup(False)
                        return
                    page.printToPdf(out_path_str)

                page.pdfPrintingFinished.connect(lambda _p, ok: _cleanup(ok))
                page.loadFinished.connect(_on_loaded)
                page.setHtml(html_str, QUrl("http://127.0.0.1/"))
            except Exception:
                result_box.append(False)
                done_ev.set()

    pdf_bridge = _PdfRendererBridge()

    def _qt_pdf_renderer(html_str: str, out_path: Path) -> bool:
        box: list[bool] = []
        ev = threading.Event()
        pdf_bridge.render_requested.emit(html_str, str(out_path), box, ev)
        ev.wait(timeout=18.0)
        p = Path(out_path)
        return bool(box and box[0] and p.exists() and p.stat().st_size > 1500 and p.read_bytes().startswith(b"%PDF-"))

    core.pdf_renderer = _qt_pdf_renderer

    win = QMainWindow()
    win.setWindowTitle("jelSI — jel Synaptic Intelligence")
    win.resize(1340, 860)
    win.setMinimumSize(980, 660)

    icon_png = ASSETS_DIR / "jellm.png"
    icon_ico = ASSETS_DIR / "jellm.ico"
    if icon_ico.exists():
        win.setWindowIcon(QIcon(str(icon_ico)))
    elif icon_png.exists():
        win.setWindowIcon(QIcon(str(icon_png)))

    class _JeLLMWebPage(QWebEnginePage):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.featurePermissionRequested.connect(self._on_feature_permission)
            if hasattr(self, "permissionRequested"):
                self.permissionRequested.connect(self._on_qt68_permission)
            self.renderProcessTerminated.connect(self._on_render_terminated)

        def _on_feature_permission(self, origin: QUrl, feature: QWebEnginePage.Feature) -> None:
            if origin.host() in ("127.0.0.1", "localhost", "::1"):
                self.setFeaturePermission(origin, feature, QWebEnginePage.PermissionPolicy.PermissionGrantedByUser)
            else:
                self.setFeaturePermission(origin, feature, QWebEnginePage.PermissionPolicy.PermissionDeniedByUser)

        def _on_qt68_permission(self, permission: object) -> None:
            try:
                origin = permission.origin()  # type: ignore[attr-defined]
                if origin.host() in ("127.0.0.1", "localhost", "::1"):
                    permission.grant()  # type: ignore[attr-defined]
                else:
                    permission.deny()  # type: ignore[attr-defined]
            except Exception:
                pass

        def _on_render_terminated(self, status, exit_code: int) -> None:
            # Never leave the user on a black screen if Chromium's renderer process crashes
            if status != QWebEnginePage.RenderProcessTerminationStatus.NormalTerminationStatus:
                try:
                    from PySide6.QtCore import QTimer
                    QTimer.singleShot(350, lambda: view.setUrl(QUrl(base_url)))
                except Exception:
                    pass

    class _JeLLMWebView(QWebEngineView):
        """QWebEngineView with native Chromium spellcheck right-click replacement actions."""

        def contextMenuEvent(self, event) -> None:
            try:
                menu = self.createStandardContextMenu()
                req = self.lastContextMenuRequest() if hasattr(self, "lastContextMenuRequest") else None
                if req is not None:
                    misspelled = str(req.misspelledWord() or "").strip()
                    suggestions = list(req.spellCheckerSuggestions() or [])
                    if misspelled and suggestions:
                        first_act = menu.actions()[0] if menu.actions() else None
                        for sug in suggestions[:5]:
                            act = menu.addAction(sug)
                            act.triggered.connect(lambda _checked=False, w=sug: self.page().replaceMisspelledWord(w))
                            if first_act is not None:
                                menu.insertAction(first_act, act)
                        if first_act is not None:
                            menu.insertSeparator(first_act)
                menu.exec(event.globalPos())
            except Exception:
                super().contextMenuEvent(event)

    view = _JeLLMWebView(win)
    page = _JeLLMWebPage(view)
    view.setPage(page)

    # Enable native QtWebEngine spellcheck (active whenever Chromium en-US dictionary is present)
    try:
        prof = page.profile()
        if hasattr(prof, "setSpellCheckEnabled"):
            prof.setSpellCheckEnabled(True)
            prof.setSpellCheckLanguages(["en-US"])
    except Exception:
        pass

    # Wire native Save As dialog for ALL QtWebEngine downloads (.kpkg export, .pdf, .pptx, .docx, .xlsx, charts)
    _active_downloads: list[object] = []

    def _on_download_requested(download) -> None:
        suggested = download.downloadFileName() or "jelSI-export.kpkg"
        default_dir = Path.home() / "Downloads"
        if not default_dir.exists():
            default_dir = Path.home()
        dest_str, _ = QFileDialog.getSaveFileName(
            win,
            "Save Exported File",
            str(default_dir / suggested),
        )
        if not dest_str:
            download.cancel()
            return
        dest_path = Path(dest_str)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        download.setDownloadDirectory(str(dest_path.parent))
        download.setDownloadFileName(dest_path.name)
        _active_downloads.append(download)

        def _cleanup() -> None:
            try:
                if download in _active_downloads:
                    _active_downloads.remove(download)
            except Exception:
                pass

        try:
            download.isFinishedChanged.connect(_cleanup)
        except Exception:
            pass
        download.accept()

    page.profile().downloadRequested.connect(_on_download_requested)

    settings = view.settings()
    settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanAccessClipboard, True)
    settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanPaste, True)
    for attr_name in ("PluginsEnabled", "PdfViewerEnabled"):
        attr = getattr(QWebEngineSettings.WebAttribute, attr_name, None)
        if attr is not None:
            settings.setAttribute(attr, True)
    view.setUrl(QUrl(base_url))
    win.setCentralWidget(view)
    win.show()

    exit_code = qt_app.exec()
    server.should_exit = True
    core.shutdown()
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(launch_desktop())
