# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec for jelSI (jel Synaptic Intelligence — Windows .exe, macOS .app, Linux binary)."""
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

SPEC_DIR = Path(SPECPATH).resolve()
ROOT = SPEC_DIR.parent
STAGE_KPKG = ROOT / "build" / "staged_kpkg"
STAGE_RUNTIME = ROOT / "build" / "staged_runtime"

datas = [
    (str(ROOT / "jellm" / "web"), os.path.join("jellm", "web")),
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "scripts" / "setup_runtime.py"), "scripts"),
] + collect_data_files("certifi") + collect_data_files("pptx") + collect_data_files("docx")
if STAGE_KPKG.exists():
    datas.append((str(STAGE_KPKG), "bundled_kpkg"))
if STAGE_RUNTIME.exists():
    datas.append((str(STAGE_RUNTIME), "bundled_runtime"))

hiddenimports = [
    "certifi",
    "csv",
    "shlex",
    "html.parser",
    "xml.etree.ElementTree",
    "jellm.paths",
    "jellm.config",
    "jellm.core.engine",
    "jellm.core.runtime_setup",
    "jellm.core.agent_tools",
    "jellm.core.mcp_client",
    "jellm.core.local_sandbox",
    "jellm.core.web_gateway",
    "jellm.core.cognitive_gate",
    "jellm.core.self_coder",
    "jellm.core.app_builder",
    "jellm.core.reasoning_router",
    "jellm.core.doc_studio",
    "jellm.core.api_auth",
    "jellm.core.logging_utils",
    "jellm.core.memory_tier",
    "jellm.core.vibe_workspace",
    "jellm.core.spellcheck",
    "jellm.editions",
    "jellm.kpkg.auto_builder",
    "jellm.kpkg.feeds",
    "jellm.cluster.pqc",
    "jellm.cluster.collab",
    "jellm.cluster.groups",
    "jellm.cluster.mesh_chat",
    "jellm.routes",
    "jellm.routes.kpkg_routes",
    "jellm.routes.system_routes",
    "jellm.routes.vibe_routes",
    "jellm.routes.group_routes",
    "kyber_py",
    "kyber_py.ml_kem",
    "dilithium_py",
    "dilithium_py.ml_dsa",
    "pptx",
    "docx",
    "openpyxl",
    "fpdf",
    "lxml",
    "lxml.etree",
    "lxml._elementpath",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "starlette.routing",
    "starlette.staticfiles",
    "starlette.middleware.cors",
    "multipart",
    "python_multipart",
    "cryptography.hazmat.primitives.asymmetric.ed25519",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "scripts.setup_runtime",
]

# Strip heavy unrelated packages that may exist in the build machine's global Python
excludes = [
    "streamlit",
    "pandas",
    "pyarrow",
    "altair",
    "pydeck",
    "azure",
    "msal",
    "pytest",
    "tkinter",
    "matplotlib",
    "scipy",
    "IPython",
    "jupyter",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtQuick3D",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtBluetooth",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtLocation",
    "PySide6.QtPositioning",
]

icon_file = None
if sys.platform == "win32" and (ROOT / "assets" / "jellm.ico").exists():
    icon_file = str(ROOT / "assets" / "jellm.ico")
elif sys.platform == "darwin" and (ROOT / "assets" / "jellm.icns").exists():
    icon_file = str(ROOT / "assets" / "jellm.icns")
elif (ROOT / "assets" / "jellm.png").exists():
    icon_file = str(ROOT / "assets" / "jellm.png")

a = Analysis(
    [str(ROOT / "run_jellm.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="jelSI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="jelSI",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="jelSI.app",
        icon=icon_file,
        bundle_identifier="local.jelsi.desktop",
        info_plist={
            "CFBundleName": "jelSI",
            "CFBundleDisplayName": "jelSI",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
        },
    )
