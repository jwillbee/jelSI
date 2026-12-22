"""Top-level launcher for jelLM (safe under pythonw.exe, source, & PyInstaller frozen bundles)."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

IS_FROZEN = bool(getattr(sys, "frozen", False))
if not IS_FROZEN:
    PROJECT_ROOT = Path(__file__).resolve().parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(str(PROJECT_ROOT))


def _attach_parent_console_if_windows() -> None:
    """When run from cmd.exe / .bat with --setup, attach stdout/stderr to the caller's console."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        if ctypes.windll.kernel32.AttachConsole(-1):
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)
    except Exception:
        pass


def _run_sandbox_exec() -> int:
    """Isolated offline math/data/logic execution mode for frozen PyInstaller builds (zero GUI imports)."""
    import json as _json

    raw = sys.stdin.read()
    attached_files: dict[str, str] = {}
    src = raw
    if raw.lstrip().startswith("{"):
        try:
            env_obj = _json.loads(raw)
            if isinstance(env_obj, dict) and "code" in env_obj:
                src = str(env_obj.get("code", ""))
                af = env_obj.get("attached_files")
                if isinstance(af, dict):
                    attached_files = {str(k): str(v) for k, v in af.items()}
        except Exception:
            src = raw

    from jellm.core.local_sandbox import validate_sandbox_ast
    import base64, binascii, csv, hashlib, hmac, io, json, math, secrets, statistics, struct, fractions, decimal, collections, itertools, re, datetime
    from io import StringIO
    from fractions import Fraction

    class _FileText(str):
        def decode(self, *a, **kw):
            return str(self)

    wrapped_files = {k: _FileText(v) for k, v in attached_files.items()}
    validate_sandbox_ast(src)
    sys.setrecursionlimit(250)
    exec(
        compile(src, "<jellm-sandbox>", "exec"),
        {
            "__builtins__": __builtins__,
            "ATTACHED_FILES": wrapped_files,
            "base64": base64, "binascii": binascii, "csv": csv, "hashlib": hashlib,
            "hmac": hmac, "io": io, "StringIO": StringIO, "json": json,
            "math": math, "secrets": secrets, "statistics": statistics, "struct": struct,
            "fractions": fractions, "Fraction": Fraction, "decimal": decimal,
            "collections": collections, "itertools": itertools, "re": re, "datetime": datetime,
        },
    )
    return 0


def _ensure_stdio() -> Path:
    from jellm.paths import DATA_DIR, ensure_directories

    ensure_directories()
    log_path = DATA_DIR / "jellm.log"
    if sys.stdout is None or sys.stderr is None:
        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file
    return log_path


def _show_error_box(title: str, message: str) -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
            return
        except Exception:
            pass
    print(f"{title}: {message}", file=sys.stderr, flush=True)


def main() -> int:
    # Fast-path isolated sandbox helper when running inside a frozen PyInstaller bundle
    if "--sandbox-exec" in sys.argv:
        try:
            return _run_sandbox_exec()
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1

    if "--setup" in sys.argv:
        _attach_parent_console_if_windows()
        log_path = _ensure_stdio()
        try:
            from jellm.core.runtime_setup import install_llama_cpp, install_starter_model
            from jellm.paths import MODELS_DIR, RUNTIME_DIR, ensure_directories

            ensure_directories()

            def _progress(_pct: int, _d: float, _t: float, msg: str) -> None:
                print(msg, flush=True)

            print(f"Setting up jelLM local engine in: {RUNTIME_DIR}", flush=True)
            install_llama_cpp(target_dir=RUNTIME_DIR, on_progress=_progress)
            if "--runtime-only" not in sys.argv:
                print(f"Setting up starter model in: {MODELS_DIR}", flush=True)
                install_starter_model(models_dir=MODELS_DIR, on_progress=_progress)
            print("jelLM setup complete! You can now launch jelLM.exe.", flush=True)
            return 0
        except Exception as exc:
            tb = traceback.format_exc()
            with open(log_path, "a", encoding="utf-8") as f:
                f.write("\n=== jelLM Setup Error ===\n" + tb + "\n")
            print(f"ERROR during setup: {exc}", file=sys.stderr, flush=True)
            return 1

    log_path = _ensure_stdio()
    try:
        from jellm.server import run_server

        def _arg_val(flag: str) -> str | None:
            if flag in sys.argv:
                idx = sys.argv.index(flag)
                if idx + 1 < len(sys.argv):
                    return str(sys.argv[idx + 1]).strip()
            return None

        edition_override = _arg_val("--edition")
        if edition_override:
            os.environ["JELSI_EDITION"] = edition_override
        if "--require-api-auth" in sys.argv:
            os.environ["JELSI_REQUIRE_API_AUTH"] = "1"

        if "--headless" in sys.argv or "--server-only" in sys.argv:
            _attach_parent_console_if_windows()
            host_override = _arg_val("--host")
            port_str = _arg_val("--port")
            port_override = int(port_str) if port_str else None
            run_server(host=host_override, port=port_override)
            return 0

        from jellm.desktop import launch_desktop
        return launch_desktop(browser_only="--browser" in sys.argv)
    except Exception as exc:
        tb = traceback.format_exc()
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n=== jelLM Startup Error ===\n" + tb + "\n")
        _show_error_box(
            "jelLM Startup Error",
            f"jelLM encountered an error while starting:\n\n{exc}\n\nDetails logged to:\n{log_path}",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
