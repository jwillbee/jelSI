"""Cross-Platform Website Release Packager for jelSI (Windows, macOS, Linux).

Produces clean, privacy-safe, website-ready downloadable packages inside:
    dist/releases/v<VERSION>/

Artifacts produced on Windows host:
  1. jelSI-<ver>-windows-x64.zip        -> Standalone native Windows app (jelSI.exe, zero Python needed!)
                                           + 1-click Setup & Desktop Shortcut helpers + 4 prebuilt .kpkg packs
  2. jelSI-<ver>-macos-universal.zip    -> macOS Universal (Apple Silicon Metal + Intel) installer bundle
                                           with double-clickable "Install jelSI.command" + 4 prebuilt .kpkg packs
  3. jelSI-<ver>-linux-x64-arm64.tar.gz -> Linux (x64 & ARM64) installer bundle
                                           with "./install.sh" + desktop launcher + 4 prebuilt .kpkg packs
  4. SHA256SUMS.txt                     -> Standard checksums for download integrity verification
  5. release-manifest.json              -> Machine-readable metadata for wiring up your website download page
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
STAGE_KPKG = BUILD_DIR / "staged_kpkg"
STAGE_RUNTIME = BUILD_DIR / "staged_runtime"
DIST_DIR = ROOT / "dist"

PREBUILT_KPKGS = [
    "python-312-315-modern.kpkg",
    "local-ai-ml-engineering.kpkg",
    "cybersecurity-privacy-hygiene.kpkg",
    "productivity-systems-math.kpkg",
]


def read_version() -> str:
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for ln in pyproj.splitlines():
        if ln.strip().startswith("version"):
            return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return "1.0.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_prebuilt_kpkgs() -> list[Path]:
    """Copy ONLY the 4 clean public prebuilt .kpkg packs (never user private data!)."""
    if STAGE_KPKG.exists():
        shutil.rmtree(STAGE_KPKG)
    STAGE_KPKG.mkdir(parents=True, exist_ok=True)
    src_dir = ROOT / "data" / "kpkg"
    staged: list[Path] = []
    for name in PREBUILT_KPKGS:
        src = src_dir / name
        if src.exists():
            dst = STAGE_KPKG / name
            shutil.copy2(src, dst)
            staged.append(dst)
    if not staged:
        raise RuntimeError("No prebuilt .kpkg packs found in data/kpkg/. Run scripts/build_prebuilt_kpkgs.py first.")
    print(f"[stage] Staged {len(staged)} prebuilt .kpkg packs cleanly.", flush=True)
    return staged


def stage_bundled_runtime() -> int:
    """Stage minimal hardware-agnostic llama-server + Vulkan/multi-CPU DLLs into build/staged_runtime/."""
    if STAGE_RUNTIME.exists():
        shutil.rmtree(STAGE_RUNTIME)
    if platform.system().lower() != "windows":
        return 0
    rt_src = ROOT / "runtime" / "llama-cpp"
    if not (rt_src / "llama-server.exe").exists():
        print("[stage] Warning: runtime/llama-cpp/llama-server.exe not found; skipping runtime pre-bundle.", flush=True)
        return 0
    STAGE_RUNTIME.mkdir(parents=True, exist_ok=True)
    skip_tokens = ("bench", "perplexity", "quantize", "cli", "completion", "fit-params")
    copied = 0
    for item in sorted(rt_src.iterdir()):
        if not item.is_file():
            continue
        keep = (
            item.name in ("llama-server.exe", "ggml-rpc-server.exe", "rpc-server.exe")
            or item.name.endswith(".dll")
            or item.name in ("LICENSE-LLVM-OpenMP", "runtime_meta.json")
        ) and not any(tok in item.name.lower() for tok in skip_tokens)
        if keep:
            shutil.copy2(item, STAGE_RUNTIME / item.name)
            copied += 1
    print(f"[stage] Staged {copied} pre-bundled llama-server runtime files (Vulkan + multi-arch CPU).", flush=True)
    return copied


def find_inno_setup() -> Path | None:
    hit = shutil.which("iscc") or shutil.which("ISCC")
    if hit:
        return Path(hit)
    for cand in (
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
    ):
        if cand.exists():
            return cand
    return None


def copy_clean_source_tree(dest_root: Path) -> None:
    """Copy a 100% clean, privacy-safe jelSI app tree (zero personal DBs, logs, models, or caches)."""
    dest_root.mkdir(parents=True, exist_ok=True)

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"} or n.endswith(".pyc")}

    shutil.copytree(ROOT / "jellm", dest_root / "jellm", ignore=_ignore)
    shutil.copytree(ROOT / "assets", dest_root / "assets", ignore=_ignore)
    shutil.copytree(STAGE_KPKG, dest_root / "bundled_kpkg")

    scripts_dest = dest_root / "scripts"
    scripts_dest.mkdir(parents=True, exist_ok=True)
    for fname in ("setup_runtime.py", "generate_icon.py", "kpkg_cli.py", "build_prebuilt_kpkgs.py"):
        src = ROOT / "scripts" / fname
        if src.exists():
            shutil.copy2(src, scripts_dest / fname)

    for fname in ("run_jellm.py", "requirements.txt", "pyproject.toml", "README.md"):
        src = ROOT / fname
        if src.exists():
            shutil.copy2(src, dest_root / fname)


def trim_pyside6_bloat(app_dir: Path) -> float:
    """Sports-car weight trim: strip unused Qt6/Chromium debug/devtools/3D/multimedia/non-EN bloat.

    Keeps 100% of QtCore/Gui/Widgets/QtWebEngineCore/QtWebEngineWidgets, icudtl.dat, release
    qtwebengine_resources*.pak, v8_context_snapshot.bin, en-US/en-GB locales, and all bundled
    llama.cpp Vulkan/CPU/RPC binaries. Returns megabytes trimmed.
    """
    ps_dir = app_dir / "_internal" / "PySide6"
    if not ps_dir.exists():
        return 0.0
    saved_bytes = 0

    def _rm_file(p: Path) -> None:
        nonlocal saved_bytes
        try:
            if p.is_file():
                saved_bytes += p.stat().st_size
                p.unlink()
        except OSError:
            pass

    def _rm_dir(d: Path) -> None:
        nonlocal saved_bytes
        if not d.exists() or not d.is_dir():
            return
        for f in d.rglob("*"):
            if f.is_file():
                try:
                    saved_bytes += f.stat().st_size
                except OSError:
                    pass
        shutil.rmtree(d, ignore_errors=True)

    # 1. Strip Chromium debug & devtools .pak/.bin (~88 MB!)
    res_dir = ps_dir / "resources"
    if res_dir.exists():
        for f in list(res_dir.iterdir()):
            nl = f.name.lower()
            if ".debug." in nl or "devtools" in nl:
                _rm_file(f)

    # 2. Keep ONLY en-US / en-GB WebEngine locales & English Qt translations (~50 MB!)
    tr_dir = ps_dir / "translations"
    if tr_dir.exists():
        loc_dir = tr_dir / "qtwebengine_locales"
        if loc_dir.exists():
            for f in list(loc_dir.iterdir()):
                if f.name.lower() not in ("en-us.pak", "en-gb.pak"):
                    _rm_file(f)
        for f in list(tr_dir.iterdir()):
            if f.is_file() and f.suffix.lower() == ".qm" and "_en" not in f.name.lower():
                _rm_file(f)

    # 3. Remove unused QML tree (~18.5 MB)
    _rm_dir(ps_dir / "qml")

    # 4. Remove unused Qt6 plugin families
    plug_dir = ps_dir / "plugins"
    if plug_dir.exists():
        drop_plugs = {
            "multimedia", "sqldrivers", "sensors", "sensorgestures", "geoservices",
            "position", "sceneparsers", "renderers", "geometryloaders", "designer",
            "texttospeech", "qmltooling", "canbus", "scxmldatamodel", "assetimporters",
            "virtualkeyboard", "webview", "networkinformation", "generic",
        }
        for sub in list(plug_dir.iterdir()):
            if sub.is_dir() and sub.name.lower() in drop_plugs:
                _rm_dir(sub)

    # 5. Remove strictly unused Qt6 DLLs, unused Python .pyd wrappers, and Qt dev CLI exes
    drop_dll_prefixes = (
        "qt6quick3d", "qt63d", "qt6quickcontrols2", "qt6quickdialogs2", "qt6quicktemplates2",
        "qt6labs", "qt6graphs", "qt6charts", "qt6datavisualization", "qt6multimedia",
        "qt6location", "qt6pdf", "qt6bluetooth", "qt6nfc", "qt6sensors", "qt6serialport",
        "qt6serialbus", "qt6remoteobjects", "qt6scxml", "qt6statemachine", "qt6virtualkeyboard",
        "qt6designer", "qt6help", "qt6sql", "qt6test", "qt6spatialaudio", "qt6texttospeech",
        "qt6httpserver", "qt6websockets", "qt6concurrent", "qt6xml", "qt6networkauth",
        "qt6quicktimeline", "qt6quickparticles", "qt6quickshapes", "qt6quickvectorimage",
        "qt6quicktest", "qt6quickeffects",
    )
    keep_pyds = {
        "qtcore.pyd",
        "qtgui.pyd",
        "qtwidgets.pyd",
        "qtwebenginecore.pyd",
        "qtwebenginewidgets.pyd",
        # Required by PySide6.QtWebEngineCore via libshiboken at import time (+2.87 MB total)
        "qtnetwork.pyd",
        "qtwebchannel.pyd",
        "qtprintsupport.pyd",
        "qtpositioning.pyd",
        "qtqml.pyd",
        "qtquick.pyd",
    }
    keep_exes = {"qtwebengineprocess.exe"}

    for f in list(ps_dir.iterdir()):
        if not f.is_file():
            continue
        nl = f.name.lower()
        if nl.endswith(".dll") and any(nl.startswith(p) for p in drop_dll_prefixes):
            _rm_file(f)
        elif nl.endswith(".pyd") and nl not in keep_pyds:
            _rm_file(f)
        elif nl.endswith(".exe") and nl not in keep_exes:
            _rm_file(f)

    saved_mb = round(saved_bytes / (1024 * 1024), 1)
    print(f"[trim] Sports-car weight trim removed {saved_mb} MB of unused Qt6/Chromium debug & locale bloat.", flush=True)
    return saved_mb


def build_native_pyinstaller(version: str, release_dir: Path) -> Path:
    """Build native standalone binary for the current host OS via PyInstaller."""
    print(f"[build] Running PyInstaller ({platform.system()} {platform.machine()})...", flush=True)
    t0 = time.time()
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        str(ROOT / "packaging" / "jellm.spec"),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"[build] PyInstaller finished in {time.time() - t0:.1f}s.", flush=True)

    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    arch = "arm64" if ("arm" in machine or "aarch64" in machine) else "x64"

    if sys_name == "windows":
        app_dir = DIST_DIR / "jelSI"
        if not (app_dir / "jelSI.exe").exists():
            raise RuntimeError(f"Expected {app_dir / 'jelSI.exe'} not found!")
        trim_pyside6_bloat(app_dir)

        # Add friendly helper scripts & README inside the portable Windows folder
        (app_dir / "Setup-Engine-and-Model.bat").write_text(
            "@echo off\r\n"
            "title jelSI First-Run Setup\r\n"
            "echo =====================================================\r\n"
            "echo   jelSI - Hardware-Agnostic Local AI Setup\r\n"
            "echo   Downloads llama.cpp (CUDA/Vulkan/CPU) + Qwen3-4B\r\n"
            "echo =====================================================\r\n"
            "echo.\r\n"
            "start /wait \"\" \"%~dp0jelSI.exe\" --setup\r\n"
            "echo.\r\n"
            "echo If you prefer a visual progress bar, you can also just double-click jelSI.exe\r\n"
            "echo and click 'Install Local Engine ^& Model' right inside the app!\r\n"
            "pause\r\n",
            encoding="utf-8",
        )
        (app_dir / "Create-Desktop-Shortcut.bat").write_text(
            "@echo off\r\n"
            "powershell -NoProfile -ExecutionPolicy Bypass -Command \""
            "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\jelSI.lnk');"
            "$s.TargetPath = '%~dp0jelSI.exe';"
            "$s.WorkingDirectory = '%~dp0';"
            "$s.IconLocation = '%~dp0_internal\\assets\\jellm.ico,0';"
            "$s.Description = 'Launch jelSI - jel Synaptic Intelligence';"
            "$s.Save();"
            "Write-Host 'Desktop shortcut created: jelSI.lnk'\"\r\n"
            "pause\r\n",
            encoding="utf-8",
        )
        (app_dir / "README-WINDOWS.txt").write_text(
            f"jelSI v{version} for Windows ({arch})\n"
            "====================================\n\n"
            "No Python installation required!\n\n"
            "QUICK START (No Python Required!):\n"
            "1. Extract this entire 'jelSI' folder somewhere convenient (e.g., Documents\\jelSI or C:\\jelSI).\n"
            "2. Double-click 'jelSI.exe' to open jelSI!\n"
            "3. On first launch, click the 'Install Local Engine & Model' button at the top of the app.\n"
            "   jelSI will automatically detect your GPU/CPU (NVIDIA CUDA, AMD/Intel Vulkan, or CPU),\n"
            "   download the local AI engine + starter Qwen3-4B model (~2.4 GB), and start running 100% offline.\n"
            "4. Optional: Double-click 'Create-Desktop-Shortcut.bat' to place a jelSI icon on your Desktop.\n"
            "   (You can also run 'Setup-Engine-and-Model.bat' from the command line if preferred.)\n\n"
            "WHERE YOUR PRIVATE DATA LIVES:\n"
            "All chats, documents, models, and Knowledge Packs are stored privately in:\n"
            "  %LOCALAPPDATA%\\jelSI\n"
            "All 4 prebuilt Knowledge Packs (.kpkg) are automatically activated on first launch.\n",
            encoding="utf-8",
        )

        out_zip = release_dir / f"jelSI-{version}-windows-{arch}.zip"
        print(f"[pack] Creating {out_zip.name}...", flush=True)
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for item in sorted(app_dir.rglob("*")):
                if item.is_file():
                    arcname = f"jelSI/{item.relative_to(app_dir).as_posix()}"
                    zf.write(item, arcname)
        return out_zip

    elif sys_name == "darwin":
        app_bundle = DIST_DIR / "jelSI.app"
        out_zip = release_dir / f"jelSI-{version}-macos-{arch}.zip"
        print(f"[pack] Creating {out_zip.name}...", flush=True)
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(app_bundle), str(out_zip)], check=True)
        return out_zip

    else:
        app_dir = DIST_DIR / "jelSI"
        out_tgz = release_dir / f"jelSI-{version}-linux-{arch}.tar.gz"
        print(f"[pack] Creating {out_tgz.name}...", flush=True)
        with tarfile.open(out_tgz, "w:gz") as tf:
            tf.add(app_dir, arcname="jelSI")
        return out_tgz


def build_macos_universal_bundle(version: str, release_dir: Path) -> Path:
    """Create a clean macOS Universal (Apple Silicon Metal + Intel) download zip.

    Includes:
      - Install jelSI.app (proper macOS .app bundle so Gatekeeper shows Privacy & Security -> Open Anyway)
      - install.sh (clean no-spaces Terminal installer: `bash install.sh`)
      - Install jelSI.command (backward-compatible wrapper calling install.sh)
      - Automatic quarantine cleanup + local ad-hoc `codesign -s -` for Apple Silicon M1-M4
    """
    stage = BUILD_DIR / "stage_macos" / "jelSI-macOS"
    if stage.parent.exists():
        shutil.rmtree(stage.parent)
    copy_clean_source_tree(stage)

    install_sh = stage / "install.sh"
    install_sh.write_text(
        "#!/usr/bin/env bash\n"
        "# macOS Universal Installer for jelSI (Apple Silicon Metal & Intel — No Apple Developer Account Required)\n"
        "set -euo pipefail\n\n"
        "SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
        "LEGACY_BASE=\"$HOME/Library/Application Support/jelLM\"\n"
        "JELLM_BASE=\"$HOME/Library/Application Support/jelSI\"\n"
        "if [ -d \"$LEGACY_BASE\" ] && [ ! -d \"$JELLM_BASE\" ]; then\n"
        "  echo \"Migrating existing data from jelLM -> jelSI...\"\n"
        "  mv \"$LEGACY_BASE\" \"$JELLM_BASE\" || true\n"
        "fi\n"
        "rm -rf \"$HOME/Applications/jelLM.app\" \"$HOME/Desktop/jelLM.app\" 2>/dev/null || true\n"
        "INSTALL_HOME=\"$JELLM_BASE/app\"\n"
        "VENV_DIR=\"$JELLM_BASE/venv\"\n"
        "APP_BUNDLE=\"$HOME/Applications/jelSI.app\"\n"
        "DESKTOP_LINK=\"$HOME/Desktop/jelSI.app\"\n\n"
        "echo \"=====================================================\"\n"
        "echo \"  Installing jelSI v" + version + " for macOS\"\n"
        "echo \"=====================================================\"\n\n"
        "# Clear browser download quarantine attribute on unpacked installer folder (best-effort)\n"
        "xattr -dr com.apple.quarantine \"$SCRIPT_DIR\" 2>/dev/null || true\n\n"
        "PY_BIN=\"\"\n"
        "for cand in /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 "
        "/usr/local/bin/python3.13 /usr/local/bin/python3.12 /usr/local/bin/python3.11 /usr/local/bin/python3 "
        "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 "
        "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 "
        "python3.13 python3.12 python3.11 python3.10 python3; do\n"
        "  if command -v \"$cand\" >/dev/null 2>&1; then\n"
        "    if \"$cand\" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then\n"
        "      PY_BIN=\"$(command -v \"$cand\")\"\n"
        "      break\n"
        "    fi\n"
        "  fi\n"
        "done\n"
        "if [ -z \"$PY_BIN\" ]; then\n"
        "  echo \"ERROR: Python 3.10+ is required. Install from https://www.python.org/downloads/macos/ or 'brew install python@3.12'.\"\n"
        "  read -r -p \"Press Enter to close...\" || true\n"
        "  exit 1\n"
        "fi\n"
        "echo \"Using Python: $PY_BIN ($($PY_BIN --version))\"\n\n"
        "mkdir -p \"$HOME/Applications\" \"$JELLM_BASE\"\n"
        "echo \"[1/4] Copying jelSI files to $INSTALL_HOME ...\"\n"
        "rm -rf \"$INSTALL_HOME\"\n"
        "cp -R \"$SCRIPT_DIR\" \"$INSTALL_HOME\"\n"
        "rm -rf \"$INSTALL_HOME/Install jelSI.app\" 2>/dev/null || true\n\n"
        "echo \"[2/4] Creating isolated Python virtual environment...\"\n"
        "\"$PY_BIN\" -m venv \"$VENV_DIR\"\n"
        "\"$VENV_DIR/bin/python\" -m pip install --upgrade pip\n"
        "\"$VENV_DIR/bin/python\" -m pip install -r \"$INSTALL_HOME/requirements.txt\"\n\n"
        "echo \"[3/4] Downloading Apple Metal / x64 llama.cpp runtime & starter model (Qwen3-4B)...\"\n"
        "export JELLM_HOME=\"$JELLM_BASE\"\n"
        "\"$VENV_DIR/bin/python\" \"$INSTALL_HOME/run_jellm.py\" --setup\n\n"
        "echo \"[4/4] Creating & locally signing native jelSI.app launcher...\"\n"
        "rm -rf \"$APP_BUNDLE\" \"$DESKTOP_LINK\"\n"
        "mkdir -p \"$APP_BUNDLE/Contents/MacOS\" \"$APP_BUNDLE/Contents/Resources\"\n"
        "cat > \"$APP_BUNDLE/Contents/Info.plist\" <<'PLIST'\n"
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
        "<plist version=\"1.0\">\n"
        "<dict>\n"
        "  <key>CFBundleName</key><string>jelSI</string>\n"
        "  <key>CFBundleDisplayName</key><string>jelSI</string>\n"
        "  <key>CFBundleIdentifier</key><string>local.jellm.desktop</string>\n"
        "  <key>CFBundleVersion</key><string>" + version + "</string>\n"
        "  <key>CFBundleExecutable</key><string>jellm-launch</string>\n"
        "  <key>CFBundlePackageType</key><string>APPL</string>\n"
        "  <key>NSHighResolutionCapable</key><true/>\n"
        "</dict>\n"
        "</plist>\n"
        "PLIST\n\n"
        "cat > \"$APP_BUNDLE/Contents/MacOS/jellm-launch\" <<EOF\n"
        "#!/usr/bin/env bash\n"
        "export PATH=\"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:\\$PATH\"\n"
        "export JELLM_HOME=\"$JELLM_BASE\"\n"
        "mkdir -p \"$JELLM_BASE/data\"\n"
        "cd \"$INSTALL_HOME\"\n"
        "exec \"$VENV_DIR/bin/python\" \"$INSTALL_HOME/run_jellm.py\" \"\\$@\" >> \"$JELLM_BASE/data/jellm.log\" 2>&1\n"
        "EOF\n"
        "chmod +x \"$APP_BUNDLE/Contents/MacOS/jellm-launch\"\n"
        "cp \"$INSTALL_HOME/assets/jellm.png\" \"$APP_BUNDLE/Contents/Resources/jellm.png\" 2>/dev/null || true\n"
        "cp \"$INSTALL_HOME/assets/jellm.icns\" \"$APP_BUNDLE/Contents/Resources/jellm.icns\" 2>/dev/null || true\n\n"
        "# Ensure Apple Silicon (M1-M4) & Gatekeeper trust the locally installed app & llama-server binary\n"
        "xattr -dr com.apple.quarantine \"$JELLM_BASE\" \"$APP_BUNDLE\" 2>/dev/null || true\n"
        "if command -v codesign >/dev/null 2>&1; then\n"
        "  if [ -d \"$JELLM_BASE/runtime/llama-cpp\" ]; then\n"
        "    find \"$JELLM_BASE/runtime/llama-cpp\" -maxdepth 2 -type f \\( -name 'llama-server' -o -name '*.dylib' \\) -exec codesign --force --sign - {} + 2>/dev/null || true\n"
        "  fi\n"
        "  codesign --force --deep --sign - \"$APP_BUNDLE\" 2>/dev/null || true\n"
        "fi\n\n"
        "ln -sf \"$APP_BUNDLE\" \"$DESKTOP_LINK\"\n\n"
        "echo \"\"\n"
        "echo \"jelSI is installed! Launching jelSI.app now...\"\n"
        "open \"$APP_BUNDLE\"\n",
        encoding="utf-8",
        newline="\n",
    )

    install_cmd = stage / "Install jelSI.command"
    install_cmd.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
        "exec bash \"$SCRIPT_DIR/install.sh\" \"$@\"\n",
        encoding="utf-8",
        newline="\n",
    )

    # Proper macOS .app installer wrapper (so Gatekeeper cleanly surfaces Privacy & Security -> Open Anyway)
    inst_app = stage / "Install jelSI.app" / "Contents"
    (inst_app / "MacOS").mkdir(parents=True, exist_ok=True)
    (inst_app / "Resources").mkdir(parents=True, exist_ok=True)
    (inst_app / "Info.plist").write_text(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
        "<plist version=\"1.0\">\n"
        "<dict>\n"
        "  <key>CFBundleName</key><string>Install jelSI</string>\n"
        "  <key>CFBundleDisplayName</key><string>Install jelSI</string>\n"
        "  <key>CFBundleIdentifier</key><string>local.jellm.installer</string>\n"
        f"  <key>CFBundleVersion</key><string>{version}</string>\n"
        f"  <key>CFBundleShortVersionString</key><string>{version}</string>\n"
        "  <key>CFBundleExecutable</key><string>install-jellm</string>\n"
        "  <key>CFBundlePackageType</key><string>APPL</string>\n"
        "  <key>NSHighResolutionCapable</key><true/>\n"
        "</dict>\n"
        "</plist>\n",
        encoding="utf-8",
        newline="\n",
    )
    (inst_app / "MacOS" / "install-jellm").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "BUNDLE_PARENT=\"$(cd \"$(dirname \"$0\")/../../..\" && pwd)\"\n"
        "SCRIPT=\"$BUNDLE_PARENT/install.sh\"\n"
        "if command -v osascript >/dev/null 2>&1; then\n"
        "  ESCAPED=\"${SCRIPT//\\\"/\\\\\\\"}\"\n"
        "  osascript -e \"tell application \\\"Terminal\\\"\" -e \"activate\" -e \"do script \\\"bash '$ESCAPED'\\\"\" -e \"end tell\"\n"
        "else\n"
        "  exec bash \"$SCRIPT\"\n"
        "fi\n",
        encoding="utf-8",
        newline="\n",
    )
    if (stage / "assets" / "jellm.png").exists():
        shutil.copy2(stage / "assets" / "jellm.png", inst_app / "Resources" / "jellm.png")

    (stage / "README-MACOS.txt").write_text(
        f"jelSI v{version} for macOS (Apple Silicon M1-M4 Metal & Intel)\n"
        "=============================================================\n\n"
        "OPTION A — FASTEST INSTALL (Terminal — Zero Gatekeeper Popups):\n"
        "1. Unzip this archive (e.g. into ~/Downloads/jelSI-macOS).\n"
        "2. Open Terminal and run:\n"
        "     cd ~/Downloads/jelSI-macOS\n"
        "     xattr -dr com.apple.quarantine .\n"
        "     bash install.sh\n\n"
        "OPTION B — GUI INSTALLER (macOS 15 Sequoia+):\n"
        "1. Double-click 'Install jelSI.app'.\n"
        "2. If macOS says it cannot verify the developer, click 'Done' (NOT Move to Trash),\n"
        "   then open System Settings -> Privacy & Security -> scroll down -> click 'Open Anyway'.\n\n"
        "WHAT THE INSTALLER DOES:\n"
        "- Creates an isolated Python virtual environment\n"
        "- Downloads Apple Metal (ARM64) or Intel llama.cpp + starter Qwen3-4B model\n"
        "- Seeds all 4 starter Knowledge Packs (.kpkg)\n"
        "- Builds & locally ad-hoc signs 'jelSI.app' in ~/Applications and on your Desktop\n"
        "  (double-clicking jelSI.app works normally afterward with no Gatekeeper warnings!)\n\n"
        "REQUIREMENTS: macOS 12+ and Python 3.10+ (python.org or 'brew install python@3.12').\n"
        "PRIVATE DATA LOCATION: ~/Library/Application Support/jelSI\n",
        encoding="utf-8",
        newline="\n",
    )

    out_zip = release_dir / f"jelSI-{version}-macos-universal.zip"
    print(f"[pack] Creating {out_zip.name}...", flush=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(stage.rglob("*")):
            if item.is_file():
                arcname = f"jelSI-macOS/{item.relative_to(stage).as_posix()}"
                zi = zipfile.ZipInfo(arcname)
                zi.compress_type = zipfile.ZIP_DEFLATED
                # Set POSIX executable bit (+x) on scripts and .app bundle executables
                is_exec = item.suffix in {".command", ".sh"} or item.parent.name == "MacOS"
                zi.external_attr = (0o100755 if is_exec else 0o100644) << 16
                zf.writestr(zi, item.read_bytes())
    return out_zip


def build_rhel_linux_bundle(version: str, release_dir: Path) -> Path:
    """Create a first-class RHEL 8/9 + Enterprise Linux (x64 & ARM64) tar.gz bundle with ./install.sh & RPM spec."""
    stage = BUILD_DIR / "stage_rhel" / "jelSI-RHEL-Linux"
    if stage.parent.exists():
        shutil.rmtree(stage.parent)
    copy_clean_source_tree(stage)

    rpm_dir = stage / "packaging" / "rhel"
    rpm_dir.mkdir(parents=True, exist_ok=True)
    (rpm_dir / "jellm.spec").write_text(
        f"Name:           jellm\n"
        f"Version:        {version}\n"
        f"Release:        1%{{?dist}}\n"
        f"Summary:        jelSI - Private Local-First AI Assistant with Knowledge Packs, Tools & MCP\n"
        f"License:        MIT\n"
        f"BuildArch:      noarch\n"
        f"Requires:       python3.11, python3.11-pip, mesa-libGL, libxkbcommon-x11, nss, alsa-lib, libxcb\n\n"
        f"%description\n"
        f"Hardware-agnostic local AI desktop assistant featuring KIVI KV caching, Prefix-Stable KV,\n"
        f"signed .kpkg Knowledge Packs, Web Search & Scrape 2.0, local tool-calling agent, and MCP client.\n\n"
        f"%install\n"
        f"mkdir -p %{{buildroot}}/opt/jellm %{{buildroot}}/usr/local/bin\n"
        f"cp -a . %{{buildroot}}/opt/jellm/\n"
        f"cat > %{{buildroot}}/usr/local/bin/jellm <<'EOF'\n"
        f"#!/usr/bin/env bash\n"
        f"exec /opt/jellm/install.sh --launch \"$@\"\n"
        f"EOF\n"
        f"chmod +x %{{buildroot}}/usr/local/bin/jellm\n\n"
        f"%files\n"
        f"/opt/jellm\n"
        f"/usr/local/bin/jellm\n",
        encoding="utf-8",
        newline="\n",
    )

    install_sh = stage / "install.sh"
    install_sh.write_text(
        "#!/usr/bin/env bash\n"
        "# RHEL 8/9, Rocky, AlmaLinux, Fedora & Linux (x64 & ARM64) Installer for jelSI\n"
        "# Hardware-Agnostic NVIDIA CUDA / AMD-Intel Vulkan / CPU\n"
        "set -euo pipefail\n\n"
        "SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
        "LEGACY_BASE=\"${XDG_DATA_HOME:-$HOME/.local/share}/jelLM\"\n"
        "JELLM_BASE=\"${JELSI_HOME:-${JELLM_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/jelSI}}\"\n"
        "if [ -d \"$LEGACY_BASE\" ] && [ ! -d \"$JELLM_BASE\" ]; then\n"
        "  mv \"$LEGACY_BASE\" \"$JELLM_BASE\" || true\n"
        "fi\n"
        "INSTALL_HOME=\"$JELLM_BASE/app\"\n"
        "VENV_DIR=\"$JELLM_BASE/venv\"\n"
        "BIN_DIR=\"$HOME/.local/bin\"\n\n"
        "if [ \"${1:-}\" = \"--launch\" ] && [ -x \"$VENV_DIR/bin/python\" ] && [ -f \"$INSTALL_HOME/run_jellm.py\" ]; then\n"
        "  shift\n"
        "  export JELLM_HOME=\"$JELLM_BASE\"\n"
        "  cd \"$INSTALL_HOME\"\n"
        "  exec \"$VENV_DIR/bin/python\" \"$INSTALL_HOME/run_jellm.py\" \"$@\"\n"
        "fi\n\n"
        "echo \"=============================================================\"\n"
        "echo \"  Installing jelSI v" + version + " for RHEL / Enterprise Linux\"\n"
        "echo \"=============================================================\"\n\n"
        "# RHEL 8/9 often ships python3 as 3.9; automatically select Python 3.10+ (python3.11 / 3.12 / 3.13)\n"
        "PY_BIN=\"\"\n"
        "for cand in python3.13 python3.12 python3.11 python3.10 python3; do\n"
        "  if command -v \"$cand\" >/dev/null 2>&1; then\n"
        "    if \"$cand\" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then\n"
        "      PY_BIN=\"$(command -v \"$cand\")\"\n"
        "      break\n"
        "    fi\n"
        "  fi\n"
        "done\n\n"
        "if [ -z \"$PY_BIN\" ]; then\n"
        "  echo \"ERROR: Python 3.10+ is required (RHEL 8/9 default python3 may be 3.9).\"\n"
        "  if command -v dnf >/dev/null 2>&1; then\n"
        "    echo \"Install on RHEL/Rocky/Alma/Fedora with:\"\n"
        "    echo \"  sudo dnf install -y python3.11 python3.11-pip mesa-libGL libxkbcommon-x11 nss alsa-lib libxcb vulkan-loader\"\n"
        "  elif command -v apt-get >/dev/null 2>&1; then\n"
        "    echo \"Install on Ubuntu/Debian with:\"\n"
        "    echo \"  sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip libgl1 libxkbcommon-x11-0 libnss3 libasound2\"\n"
        "  fi\n"
        "  exit 1\n"
        "fi\n"
        "echo \"Using Python: $PY_BIN ($($PY_BIN --version))\"\n\n"
        "# Check RHEL desktop/QtWebEngine system libraries (warn clearly if missing)\n"
        "if command -v dnf >/dev/null 2>&1 && command -v ldconfig >/dev/null 2>&1; then\n"
        "  if ! ldconfig -p 2>/dev/null | grep -q 'libGL.so.1'; then\n"
        "    echo \"NOTE: QtWebEngine desktop UI requires graphics libs. If desktop launch fails, run:\"\n"
        "    echo \"  sudo dnf install -y mesa-libGL libxkbcommon-x11 nss alsa-lib libxcb xcb-util-cursor vulkan-loader\"\n"
        "    echo \"  (Or launch browser UI immediately with: jellm --browser)\"\n"
        "  fi\n"
        "fi\n\n"
        "mkdir -p \"$JELLM_BASE\" \"$BIN_DIR\" \"$HOME/.local/share/applications\"\n"
        "echo \"[1/4] Copying jelSI files to $INSTALL_HOME ...\"\n"
        "rm -rf \"$INSTALL_HOME\"\n"
        "cp -R \"$SCRIPT_DIR\" \"$INSTALL_HOME\"\n\n"
        "echo \"[2/4] Creating isolated Python virtual environment & installing dependencies...\"\n"
        "\"$PY_BIN\" -m venv \"$VENV_DIR\"\n"
        "\"$VENV_DIR/bin/python\" -m pip install --upgrade pip\n"
        "\"$VENV_DIR/bin/python\" -m pip install -r \"$INSTALL_HOME/requirements.txt\"\n\n"
        "echo \"[3/4] Downloading hardware-matched llama.cpp runtime & starter model (Qwen3-4B)...\"\n"
        "export JELLM_HOME=\"$JELLM_BASE\"\n"
        "\"$VENV_DIR/bin/python\" \"$INSTALL_HOME/run_jellm.py\" --setup\n\n"
        "echo \"[4/4] Creating CLI command 'jellm' & Desktop launcher...\"\n"
        "cat > \"$BIN_DIR/jellm\" <<EOF\n"
        "#!/usr/bin/env bash\n"
        "export JELLM_HOME=\"$JELLM_BASE\"\n"
        "cd \"$INSTALL_HOME\"\n"
        "exec \"$VENV_DIR/bin/python\" \"$INSTALL_HOME/run_jellm.py\" \"\\$@\"\n"
        "EOF\n"
        "chmod +x \"$BIN_DIR/jellm\"\n\n"
        "DESKTOP_FILE=\"$HOME/.local/share/applications/jellm.desktop\"\n"
        "cat > \"$DESKTOP_FILE\" <<EOF\n"
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=jelSI\n"
        "Comment=jelSI — jel Synaptic Intelligence with Knowledge Packs, Tools & MCP\n"
        "Exec=$BIN_DIR/jellm\n"
        "Path=$INSTALL_HOME\n"
        "Icon=$INSTALL_HOME/assets/jellm.png\n"
        "Terminal=false\n"
        "Categories=Development;Utility;Science;\n"
        "EOF\n"
        "chmod +x \"$DESKTOP_FILE\"\n"
        "if [ -d \"$HOME/Desktop\" ]; then\n"
        "  cp \"$DESKTOP_FILE\" \"$HOME/Desktop/jellm.desktop\"\n"
        "  chmod +x \"$HOME/Desktop/jellm.desktop\"\n"
        "fi\n\n"
        "echo \"\"\n"
        "echo \"jelSI installed successfully!\"\n"
        "echo \"Launch from your Applications menu, run: $BIN_DIR/jellm\"\n"
        "echo \"Or headless/browser mode on RHEL servers: $BIN_DIR/jellm --browser\"\n",
        encoding="utf-8",
        newline="\n",
    )

    (stage / "README-RHEL-LINUX.txt").write_text(
        f"jelSI v{version} for RHEL 8/9, Rocky, AlmaLinux, Fedora & Linux (x64 & ARM64)\n"
        "============================================================================\n\n"
        "PREREQUISITES ON RHEL 8 / RHEL 9 (one-time):\n"
        "  sudo dnf install -y python3.11 python3.11-pip mesa-libGL libxkbcommon-x11 nss alsa-lib libxcb vulkan-loader\n\n"
        "QUICK START:\n"
        f"1. Extract:  tar -xzf jelSI-{version}-rhel-linux-x64-arm64.tar.gz\n"
        "2. Install:  cd jelSI-RHEL-Linux && ./install.sh\n"
        "3. Launch:   Click 'jelSI' in your Application Launcher, run ~/.local/bin/jellm,\n"
        "             or run ~/.local/bin/jellm --browser on headless RHEL servers.\n\n"
        "RPM PACKAGING: An enterprise RPM specfile is included at packaging/rhel/jellm.spec.\n"
        "PRIVATE DATA LOCATION: ~/.local/share/jelSI (override with JELSI_HOME)\n",
        encoding="utf-8",
        newline="\n",
    )

    out_tgz = release_dir / f"jelSI-{version}-rhel-linux-x64-arm64.tar.gz"
    print(f"[pack] Creating {out_tgz.name}...", flush=True)
    with tarfile.open(out_tgz, "w:gz") as tf:
        for item in sorted(stage.rglob("*")):
            if item.is_file():
                arcname = f"jelSI-RHEL-Linux/{item.relative_to(stage).as_posix()}"
                ti = tf.gettarinfo(str(item), arcname=arcname)
                ti.mode = 0o755 if item.suffix == ".sh" else 0o644
                with open(item, "rb") as f:
                    tf.addfile(ti, f)
    return out_tgz


def write_manifest_and_checksums(version: str, release_dir: Path, artifacts: list[dict]) -> None:
    sums_lines = [f"{a['sha256']}  {a['filename']}" for a in artifacts]
    (release_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")

    manifest = {
        "name": "jelSI",
        "tagline": "jel Synaptic Intelligence — Private Local-First AI with Knowledge Packs & Collaborative Mesh",
        "version": version,
        "released_at": datetime.now(timezone.utc).isoformat(),
        "prebuilt_kpkgs_included": PREBUILT_KPKGS,
        "min_requirements": {
            "ram_gb": 8,
            "recommended_ram_gb": 16,
            "storage_gb": 50,
            "recommended_storage_gb": 100,
        },
        "downloads": artifacts,
    }
    (release_dir / "release-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build cross-platform website download packages for jelSI.")
    parser.add_argument("--native-only", action="store_true", help="Only build native PyInstaller binary for host OS.")
    parser.add_argument("--bundles-only", action="store_true", help="Rebuild macOS & RHEL bundles only (reuse existing Windows artifacts).")
    parser.add_argument("--tag", default="", help="Optional git tag override (e.g. v1.0.0).")
    args = parser.parse_args()

    version = args.tag.lstrip("v").strip() if args.tag else read_version()
    release_dir = DIST_DIR / "releases" / f"v{version}"
    release_dir.mkdir(parents=True, exist_ok=True)

    stage_prebuilt_kpkgs()
    stage_bundled_runtime()
    artifacts: list[dict] = []

    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    arch = "arm64" if ("arm" in machine or "aarch64" in machine) else "x64"

    if args.bundles_only:
        setup_exe = release_dir / f"jelSI-{version}-windows-{arch}-Setup.exe"
        native_path = release_dir / f"jelSI-{version}-windows-{arch}.zip"
        if setup_exe.exists():
            artifacts.append(
                {
                    "os": "windows",
                    "arch": arch,
                    "label": f"Windows ({arch}) — Setup Wizard Installer (Recommended, No Python Needed)",
                    "kind": "installer_wizard",
                    "filename": setup_exe.name,
                    "size_bytes": setup_exe.stat().st_size,
                    "size_mb": round(setup_exe.stat().st_size / (1024 * 1024), 2),
                    "sha256": sha256_file(setup_exe),
                    "install_steps": "Run jelSI Setup.exe -> click Next/Install -> launch jelSI and click Install Starter Model.",
                }
            )
    else:
        native_path = build_native_pyinstaller(version, release_dir)

    # Build true single-file Windows Setup Wizard (.exe) via Inno Setup when installed
    if not args.bundles_only and sys_name == "windows":
        iscc = find_inno_setup()
        if iscc:
            print(f"[wizard] Building Windows Setup Wizard via {iscc}...", flush=True)
            subprocess.run(
                [str(iscc), f"/DMyAppVersion={version}", str(ROOT / "packaging" / "jellm_installer.iss")],
                cwd=str(ROOT),
                check=True,
            )
            setup_exe = release_dir / f"jelSI-{version}-windows-{arch}-Setup.exe"
            if setup_exe.exists():
                artifacts.append(
                    {
                        "os": "windows",
                        "arch": arch,
                        "label": f"Windows ({arch}) — Setup Wizard Installer (Recommended, No Python Needed)",
                        "kind": "installer_wizard",
                        "filename": setup_exe.name,
                        "size_bytes": setup_exe.stat().st_size,
                        "size_mb": round(setup_exe.stat().st_size / (1024 * 1024), 2),
                        "sha256": sha256_file(setup_exe),
                        "install_steps": "Run jelSI Setup.exe -> click Next/Install -> launch jelSI and click Install Starter Model.",
                    }
                )

    artifacts.append(
        {
            "os": "windows" if sys_name == "windows" else ("macos" if sys_name == "darwin" else "linux"),
            "arch": arch,
            "label": (
                f"Windows ({arch}) — Portable ZIP (No Python Needed)"
                if sys_name == "windows"
                else f"{platform.system()} ({arch}) — Standalone App (No Python Needed)"
            ),
            "kind": "standalone_binary",
            "filename": native_path.name,
            "size_bytes": native_path.stat().st_size,
            "size_mb": round(native_path.stat().st_size / (1024 * 1024), 2),
            "sha256": sha256_file(native_path),
            "install_steps": (
                "Unzip anywhere and double-click jelSI.exe (local AI engine is pre-bundled!)."
                if sys_name == "windows"
                else "Extract and launch jelSI."
            ),
        }
    )

    if not args.native_only:
        mac_path = build_macos_universal_bundle(version, release_dir)
        artifacts.append(
            {
                "os": "macos",
                "arch": "universal",
                "label": "macOS (Apple Silicon Metal & Intel)",
                "kind": "installer_bundle",
                "filename": mac_path.name,
                "size_bytes": mac_path.stat().st_size,
                "size_mb": round(mac_path.stat().st_size / (1024 * 1024), 2),
                "sha256": sha256_file(mac_path),
                "install_steps": "Unzip and run 'bash install.sh' in Terminal OR open 'Install jelSI.app' (System Settings -> Privacy & Security -> Open Anyway).",
            }
        )

        rhel_path = build_rhel_linux_bundle(version, release_dir)
        artifacts.append(
            {
                "os": "rhel-linux",
                "arch": "x64-arm64",
                "label": "RHEL 8/9 & Enterprise Linux (x64 & ARM64 — CUDA / Vulkan / CPU)",
                "kind": "installer_bundle",
                "filename": rhel_path.name,
                "size_bytes": rhel_path.stat().st_size,
                "size_mb": round(rhel_path.stat().st_size / (1024 * 1024), 2),
                "sha256": sha256_file(rhel_path),
                "install_steps": "Extract with 'tar -xzf' and run './install.sh' (includes RHEL RPM spec).",
            }
        )

    write_manifest_and_checksums(version, release_dir, artifacts)
    print("\n=== RELEASE BUILD COMPLETE ===", flush=True)
    print(f"Output directory: {release_dir}", flush=True)
    for a in artifacts:
        print(f"  - {a['filename']}  ({a['size_mb']} MB)  sha256={a['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
