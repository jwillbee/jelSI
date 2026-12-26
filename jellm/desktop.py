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
    use_native_qt = not (browser_only or "--browser" in sys.argv)
    qt_app = None
    splash = None

    if use_native_qt:
        # Configure Qt/WebEngine environment before importing PySide6
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        if sys.platform != "darwin":
            os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu-sandbox")
        try:
            from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
            from PySide6.QtGui import QGuiApplication, QIcon, QPixmap
            from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
            from PySide6.QtWebEngineWidgets import QWebEngineView
            from PySide6.QtWidgets import (
                QApplication,
                QFileDialog,
                QFrame,
                QHBoxLayout,
                QLabel,
                QMainWindow,
                QProgressBar,
                QVBoxLayout,
                QWidget,
            )

            # Strip macOS LaunchServices -psn_* argument before handing argv to Qt
            qt_argv = [a for a in sys.argv if not str(a).startswith("-psn_")]
            qt_app = QApplication(qt_argv or ["jelSI"])
            qt_app.setApplicationName("jelSI")
            qt_app.setOrganizationName("jelSI")

            # Sleek frameless native startup loading tile shown immediately on icon click
            class _StartupSplashTile(QWidget):
                def __init__(self) -> None:
                    super().__init__(
                        None,
                        Qt.WindowType.SplashScreen
                        | Qt.WindowType.FramelessWindowHint
                        | Qt.WindowType.WindowStaysOnTopHint,
                    )
                    self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                    self.setFixedSize(440, 232)

                    outer = QVBoxLayout(self)
                    outer.setContentsMargins(10, 10, 10, 10)

                    card = QFrame(self)
                    card.setObjectName("splashCard")
                    card.setStyleSheet(
                        """
                        #splashCard {
                            background-color: #0f141c;
                            border: 1px solid #253042;
                            border-radius: 16px;
                        }
                        QLabel#titleLbl {
                            color: #f1f5f9;
                            font-size: 24px;
                            font-weight: 700;
                            letter-spacing: -0.5px;
                        }
                        QLabel#subLbl {
                            color: #8b9bb4;
                            font-size: 12px;
                            font-weight: 500;
                        }
                        QLabel#statusLbl {
                            color: #cbd5e1;
                            font-size: 12px;
                        }
                        QLabel#pctLbl {
                            color: #10b981;
                            font-size: 12px;
                            font-weight: 700;
                        }
                        QProgressBar {
                            background-color: #1a2230;
                            border: 1px solid #253042;
                            border-radius: 5px;
                            height: 10px;
                            text-align: center;
                        }
                        QProgressBar::chunk {
                            background-color: qlineargradient(
                                x1:0, y1:0, x2:1, y2:0,
                                stop:0 #10b981, stop:1 #38bdf8
                            );
                            border-radius: 4px;
                        }
                        """
                    )
                    lay = QVBoxLayout(card)
                    lay.setContentsMargins(28, 26, 28, 24)
                    lay.setSpacing(10)

                    top_row = QHBoxLayout()
                    top_row.setSpacing(14)
                    icon_lbl = QLabel(card)
                    icon_png_p = ASSETS_DIR / "jellm.png"
                    if icon_png_p.exists():
                        pix = QPixmap(str(icon_png_p)).scaled(
                            46, 46, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                        )
                        icon_lbl.setPixmap(pix)
                    top_row.addWidget(icon_lbl)

                    title_col = QVBoxLayout()
                    title_col.setSpacing(2)
                    title_lbl = QLabel("jelSI", card)
                    title_lbl.setObjectName("titleLbl")
                    sub_lbl = QLabel("Synaptic Intelligence · Local AI", card)
                    sub_lbl.setObjectName("subLbl")
                    title_col.addWidget(title_lbl)
                    title_col.addWidget(sub_lbl)
                    top_row.addLayout(title_col)
                    top_row.addStretch(1)
                    lay.addLayout(top_row)

                    lay.addStretch(1)

                    status_row = QHBoxLayout()
                    self._status_lbl = QLabel("Starting jelSI...", card)
                    self._status_lbl.setObjectName("statusLbl")
                    self._pct_lbl = QLabel("5%", card)
                    self._pct_lbl.setObjectName("pctLbl")
                    status_row.addWidget(self._status_lbl)
                    status_row.addStretch(1)
                    status_row.addWidget(self._pct_lbl)
                    lay.addLayout(status_row)

                    self._bar = QProgressBar(card)
                    self._bar.setRange(0, 100)
                    self._bar.setValue(5)
                    self._bar.setTextVisible(False)
                    lay.addWidget(self._bar)

                    outer.addWidget(card)
                    screen = QGuiApplication.primaryScreen()
                    if screen is not None:
                        geo = screen.availableGeometry()
                        self.move(
                            geo.x() + (geo.width() - self.width()) // 2,
                            geo.y() + (geo.height() - self.height()) // 2,
                        )

                def set_progress(self, pct: int, message: str) -> None:
                    v = max(0, min(100, int(pct)))
                    self._bar.setValue(v)
                    self._pct_lbl.setText(f"{v}%")
                    self._status_lbl.setText(message)
                    if qt_app is not None:
                        qt_app.processEvents()

            splash = _StartupSplashTile()
            splash.show()
            qt_app.processEvents()
        except Exception as exc:
            print(f"PySide6 WebEngine unavailable ({exc}); falling back to browser.", flush=True)
            use_native_qt = False
            qt_app = None
            splash = None

    # Boot core + local API server in a background thread so the splash tile stays smoothly responsive
    boot_state: dict[str, object] = {
        "done": False,
        "error": None,
        "pct": 12,
        "msg": "Initializing local workspace & knowledge index...",
        "core": None,
        "server": None,
        "server_thread": None,
        "base_url": "",
    }

    def _boot_worker() -> None:
        try:
            boot_state["pct"] = 18
            boot_state["msg"] = "Initializing local workspace & knowledge index..."
            _core = JeLLMApp()
            boot_state["core"] = _core
            cfg = _core.config.get()
            preferred_port = int(cfg["app"].get("port", 8420))
            listen_lan = bool(cfg["cluster"].get("listen_lan", False))
            bind_host = "0.0.0.0" if listen_lan else "127.0.0.1"
            port = _find_open_port(preferred_port)
            _core._bound_host = bind_host
            _core._bound_port = port

            boot_state["pct"] = 48
            boot_state["msg"] = "Starting local API server..."
            app = create_starlette_app(_core)
            _core._starlette_app = app
            uv_config = uvicorn.Config(app, host=bind_host, port=port, log_level="warning", log_config=None)
            _server = uvicorn.Server(uv_config)
            boot_state["server"] = _server

            _srv_thread = threading.Thread(target=_server.run, daemon=True)
            _srv_thread.start()
            boot_state["server_thread"] = _srv_thread

            _base_url = f"http://127.0.0.1:{port}"
            boot_state["base_url"] = _base_url
            boot_state["pct"] = 68
            boot_state["msg"] = "Waiting for local services..."
            ready = _wait_ready(f"{_base_url}/api/health", timeout=15.0)
            if not ready:
                raise RuntimeError(f"jelSI local API server did not become ready on {_base_url}.")

            # Warm up llama-server in the background so the desktop UI opens instantaneously
            if cfg["model"].get("active_backend") == "llama_cpp":
                threading.Thread(target=_core.start_configured_engine, daemon=True).start()

            boot_state["pct"] = 82
            boot_state["msg"] = "Loading desktop interface..."
        except Exception as exc:
            boot_state["error"] = exc
        finally:
            boot_state["done"] = True

    boot_thread = threading.Thread(target=_boot_worker, daemon=True)
    boot_thread.start()

    last_pct = 5
    while not boot_state["done"]:
        target_pct = int(boot_state["pct"])  # type: ignore[arg-type]
        if last_pct < target_pct:
            last_pct = min(target_pct, last_pct + 2)
        elif last_pct < 78:
            # Gentle creep while waiting on SQLite/Uvicorn so user sees continuous motion
            last_pct += 1
        if splash is not None:
            splash.set_progress(last_pct, str(boot_state["msg"]))
        time.sleep(0.05)

    if boot_state["error"] is not None:
        if splash is not None:
            splash.close()
        raise boot_state["error"]  # type: ignore[misc]

    core: JeLLMApp = boot_state["core"]  # type: ignore[assignment]
    server: uvicorn.Server = boot_state["server"]  # type: ignore[assignment]
    server_thread: threading.Thread = boot_state["server_thread"]  # type: ignore[assignment]
    base_url: str = str(boot_state["base_url"])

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

    if not use_native_qt or qt_app is None:
        return _run_browser_loop()

    if splash is not None:
        splash.set_progress(86, "Loading desktop interface...")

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

    _revealed = {"done": False}

    def _reveal_main_window(_ok: bool = True) -> None:
        if _revealed["done"]:
            return
        _revealed["done"] = True
        if splash is not None:
            splash.set_progress(100, "Ready")
            QTimer.singleShot(140, splash.close)
        win.show()
        win.raise_()
        win.activateWindow()

    view.loadProgress.connect(
        lambda p: splash.set_progress(86 + int(p * 0.13), "Loading desktop interface...")
        if (splash is not None and not _revealed["done"])
        else None
    )
    view.loadFinished.connect(_reveal_main_window)
    # Safety fallback in case loadFinished is delayed
    QTimer.singleShot(4500, lambda: _reveal_main_window(True))

    exit_code = qt_app.exec()
    server.should_exit = True
    core.shutdown()
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(launch_desktop())
