"""Hardware-agnostic local AI runtime (llama.cpp) & starter model setup for jelSI.

Works identically from source, virtualenvs, and frozen PyInstaller builds (Windows/macOS/Linux),
with certifi SSL bundles and live progress callbacks for the desktop GUI and CLI.
"""
from __future__ import annotations

import json
import platform
import shutil
import ssl
import stat
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

from ..paths import MODELS_DIR, RUNTIME_DIR

STARTER_MODEL = {
    "id": "qwen3-4b-q4_k_m",
    "filename": "Qwen3-4B-Q4_K_M.gguf",
    "url": "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
    "fallback_url": "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
}

GITHUB_API_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"


def _ssl_context() -> ssl.SSLContext:
    """Use certifi CA bundle when available so frozen Windows/macOS apps never hit SSL errors."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _http_get_json(url: str) -> Any:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "jelSI-Setup/1.0", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req, timeout=30, context=_ssl_context()) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(
    url: str,
    dest: Path,
    label: str = "",
    on_progress: Callable[[int, float, float, str], None] | None = None,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    existing = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "jelSI-Setup/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (status == 206 and existing > 0) else "wb"
        if mode == "wb":
            existing = 0
        total_header = resp.headers.get("Content-Length")
        total = (int(total_header) + existing) if total_header else 0
        downloaded = existing
        last_pct = -1
        with open(tmp, mode) as f:
            while True:
                chunk = resp.read(512 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = min(100, int(downloaded * 100 / total))
                    if pct >= last_pct + 2 or pct == 100:
                        last_pct = pct
                        mb_done = round(downloaded / (1024 * 1024), 1)
                        mb_tot = round(total / (1024 * 1024), 1)
                        msg = f"Downloading {label or dest.name}... {pct}% ({mb_done:.1f} / {mb_tot:.1f} MB)"
                        if on_progress:
                            on_progress(pct, mb_done, mb_tot, msg)
    if dest.exists():
        dest.unlink()
    tmp.replace(dest)


def select_llama_asset(assets: list[dict[str, Any]], force_cpu: bool = False) -> dict[str, Any] | None:
    """Hardware-agnostic selection across Windows/macOS/Linux and CUDA/Metal/Vulkan/CPU/ARM64.

    CRITICAL: Always require `name.startswith("llama-")` so companion DLL archives like
    `cudart-llama-bin-win-cuda-*.zip` (which contain NO `llama-server.exe`) are NEVER selected!
    """
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    is_arm = "arm" in machine or "aarch64" in machine

    def find_match(substrings: list[str], ext_allow: tuple[str, ...]) -> dict[str, Any] | None:
        for asset in assets:
            name = str(asset.get("name", "")).lower()
            if not name.startswith("llama-"):
                continue
            if not name.endswith(ext_allow):
                continue
            if all(s in name for s in substrings):
                return asset
        return None

    has_nvidia = bool(shutil.which("nvidia-smi"))
    has_vulkan = (
        (sys_name == "windows" and Path(r"C:\Windows\System32\vulkan-1.dll").exists())
        or (
            sys_name == "linux"
            and (
                Path("/usr/lib/libvulkan.so.1").exists()
                or Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists()
            )
        )
    )

    if sys_name == "windows":
        if is_arm:
            patterns: tuple[list[str], ...] = (["win", "cpu", "arm64"], ["win", "vulkan", "arm64"], ["win", "arm64"])
        elif force_cpu:
            patterns = (["win", "cpu", "x64"], ["win", "avx2", "x64"])
        else:
            # Prefer Vulkan on Windows x64: ~38 MB self-contained, native GPU accel on NVIDIA + AMD + Intel,
            # zero 770 MB cudart dependency, and automatic multi-arch CPU fallback built in!
            patterns_list: list[list[str]] = []
            if has_vulkan:
                patterns_list.append(["win", "vulkan", "x64"])
            patterns_list.extend([["win", "cpu", "x64"], ["win", "avx2", "x64"], ["win", "vulkan", "x64"]])
            patterns = tuple(patterns_list)
        for pattern in patterns:
            hit = find_match(pattern, (".zip",))
            if hit:
                return hit
    elif sys_name == "darwin":
        arch_tag = "arm64" if is_arm else "x64"
        for pattern in (["macos", arch_tag], ["darwin", arch_tag]):
            hit = find_match(pattern, (".zip", ".tar.gz", ".tgz"))
            if hit:
                return hit
    else:
        arch_tag = "arm64" if is_arm else "x64"
        patterns_list = []
        if not force_cpu and not is_arm and has_vulkan:
            patterns_list.extend([["ubuntu", "vulkan", arch_tag], ["linux", "vulkan", arch_tag]])
        if not force_cpu and not is_arm and has_nvidia:
            patterns_list.extend([["ubuntu", "cuda", arch_tag], ["linux", "cuda", arch_tag]])
        patterns_list.extend([["ubuntu", arch_tag], ["linux", arch_tag]])
        for pattern in patterns_list:
            hit = find_match(pattern, (".zip", ".tar.gz", ".tgz"))
            if hit:
                return hit
    return None


def install_llama_cpp(
    target_dir: Path | None = None,
    on_progress: Callable[[int, float, float, str], None] | None = None,
) -> Path:
    rt_dir = Path(target_dir) if target_dir is not None else RUNTIME_DIR
    exe_name = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
    if rt_dir.exists():
        for existing in rt_dir.rglob(exe_name):
            if existing.is_file():
                if on_progress:
                    on_progress(100, 0.0, 0.0, f"Local AI engine already installed ({existing.name}).")
                return existing

    if on_progress:
        on_progress(2, 0.0, 0.0, "Detecting GPU/CPU and finding latest llama.cpp release...")
    releases = _http_get_json(GITHUB_API_RELEASES)
    if isinstance(releases, dict):
        releases = [releases]
    tag = "unknown"
    asset = None
    for rel in releases:
        cand = select_llama_asset(rel.get("assets", []))
        if cand:
            tag = rel.get("tag_name", "unknown")
            asset = cand
            break
    if not asset:
        raise RuntimeError("No compatible prebuilt llama.cpp runtime found for this OS/CPU.")

    asset_name = str(asset["name"])
    asset_url = str(asset["browser_download_url"])
    rt_dir.mkdir(parents=True, exist_ok=True)
    archive_path = rt_dir / asset_name
    _download_file(asset_url, archive_path, label=f"AI Engine ({asset_name})", on_progress=on_progress)

    if on_progress:
        on_progress(95, 0.0, 0.0, f"Extracting {asset_name}...")
    # Extract cleanly into a fresh subfolder and ignore non-fatal symlink/locked-file hiccups
    if asset_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target_file = rt_dir / Path(member.filename).name
                if target_file.exists():
                    try:
                        target_file.unlink()
                    except Exception:
                        continue
                with zf.open(member, "r") as src_f, open(target_file, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(rt_dir)
    archive_path.unlink(missing_ok=True)

    found = [p for p in rt_dir.rglob(exe_name) if p.is_file()]
    if not found:
        raise RuntimeError(f"Extraction succeeded but {exe_name} not found under {rt_dir}")

    server_path = found[0]
    if platform.system() != "Windows":
        server_path.chmod(server_path.stat().st_mode | stat.S_IEXEC)

    (rt_dir / "runtime_meta.json").write_text(
        json.dumps({"release": tag, "asset": asset_name, "server_bin": str(server_path)}, indent=2),
        encoding="utf-8",
    )
    if on_progress:
        on_progress(100, 0.0, 0.0, f"Local AI engine ready ({tag}).")
    return server_path


def install_starter_model(
    models_dir: Path | None = None,
    on_progress: Callable[[int, float, float, str], None] | None = None,
) -> Path:
    m_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    m_dir.mkdir(parents=True, exist_ok=True)
    dest = m_dir / STARTER_MODEL["filename"]
    if dest.exists() and dest.stat().st_size > 100_000_000:
        if on_progress:
            on_progress(100, 0.0, 0.0, f"Starter model already installed ({dest.name}).")
        return dest

    try:
        _download_file(STARTER_MODEL["url"], dest, label=STARTER_MODEL["filename"], on_progress=on_progress)
    except Exception:
        _download_file(STARTER_MODEL["fallback_url"], dest, label=STARTER_MODEL["filename"], on_progress=on_progress)
    return dest


class RuntimeSetupManager:
    """Thread-safe background setup manager with live progress polling for the desktop UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "running": False,
            "done": False,
            "phase": "idle",
            "pct": 0,
            "mb_done": 0.0,
            "mb_total": 0.0,
            "message": "",
            "error": "",
            "started_at": 0.0,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(
        self,
        include_model: bool = True,
        on_complete: Callable[[bool, str], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                return dict(self._state)
            self._state.update(
                {
                    "running": True,
                    "done": False,
                    "phase": "engine",
                    "pct": 1,
                    "mb_done": 0.0,
                    "mb_total": 0.0,
                    "message": "Starting local AI engine setup...",
                    "error": "",
                    "started_at": time.time(),
                }
            )

        def _update(phase: str, pct: int, mb_done: float, mb_tot: float, msg: str) -> None:
            with self._lock:
                self._state.update(
                    {
                        "phase": phase,
                        "pct": pct,
                        "mb_done": mb_done,
                        "mb_total": mb_tot,
                        "message": msg,
                    }
                )

        def _worker() -> None:
            try:
                install_llama_cpp(
                    target_dir=RUNTIME_DIR,
                    on_progress=lambda p, d, t, m: _update("engine", p, d, t, m),
                )
                if include_model:
                    _update("model", 1, 0.0, 0.0, f"Downloading starter model ({STARTER_MODEL['filename']})...")
                    install_starter_model(
                        models_dir=MODELS_DIR,
                        on_progress=lambda p, d, t, m: _update("model", p, d, t, m),
                    )
                _update("starting", 98, 0.0, 0.0, "Starting local AI engine...")
                if on_complete:
                    on_complete(True, "")
                with self._lock:
                    self._state.update(
                        {
                            "running": False,
                            "done": True,
                            "phase": "ready",
                            "pct": 100,
                            "message": "Local AI engine & starter model are ready!",
                            "error": "",
                        }
                    )
            except Exception as exc:
                err_msg = str(exc)
                with self._lock:
                    self._state.update(
                        {
                            "running": False,
                            "done": False,
                            "phase": "error",
                            "message": f"Setup failed: {err_msg}",
                            "error": err_msg,
                        }
                    )
                if on_complete:
                    on_complete(False, err_msg)

        threading.Thread(target=_worker, name="jellm-runtime-setup", daemon=True).start()
        return self.status()
