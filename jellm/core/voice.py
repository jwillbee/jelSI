"""Optional 100% Local Voice Engine for jelSI (0 MB Base Installer Footprint).

- Read-Aloud TTS uses native QtWebEngine/browser `window.speechSynthesis` (0 MB, instant, offline).
- Offline Speech-to-Text (STT) uses 100% local `whisper.cpp` (`whisper-cli` + `ggml-tiny.en.bin` /
  `ggml-base.en.bin` stored in `data/voice/`, installed on-demand with 1 click — zero base bloat!),
  with automatic fallback to offline Windows SAPI when installed on the host machine.
- NEVER calls cloud Google Speech APIs or QtWebEngine's crashing `webkitSpeechRecognition`.
"""
from __future__ import annotations

import json
import platform
import shutil
import ssl
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR, RUNTIME_DIR, ensure_directories

VOICE_DIR = DATA_DIR / "voice"

OPTIONAL_WHISPER_MODELS: list[dict[str, Any]] = [
    {
        "id": "whisper-tiny-en",
        "name": "Whisper Tiny English (ggml-tiny.en — Ultra-Fast Local STT)",
        "filename": "ggml-tiny.en.bin",
        "size_mb": 74.0,
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin",
    },
    {
        "id": "whisper-base-en",
        "name": "Whisper Base English (ggml-base.en — Balanced Local STT)",
        "filename": "ggml-base.en.bin",
        "size_mb": 141.0,
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
    },
]

_WHISPER_GITHUB_LATEST = "https://api.github.com/repos/ggml-org/whisper.cpp/releases/latest"


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _probe_windows_sapi() -> bool:
    if platform.system() != "Windows":
        return False
    try:
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Add-Type -AssemblyName System.Speech; $r = New-Object System.Speech.Recognition.SpeechRecognitionEngine; $r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); Write-Output 'OK'",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=creation_flags,
        )
        return proc.returncode == 0 and "OK" in (proc.stdout or "")
    except Exception:
        return False


class LocalVoiceManager:
    """Manages optional on-demand local whisper.cpp STT binary + models and offline transcription."""

    def __init__(self, voice_dir: Path | None = None, runtime_dir: Path | None = None) -> None:
        ensure_directories()
        self.voice_dir = voice_dir or VOICE_DIR
        self.runtime_dir = runtime_dir or RUNTIME_DIR
        self.voice_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._downloads: dict[str, dict[str, Any]] = {}
        self._setup_state: dict[str, Any] = {"status": "idle", "message": "", "progress_pct": 0.0, "error": ""}
        self._sapi_checked = False
        self._sapi_available = False

    def _has_windows_sapi(self) -> bool:
        if not self._sapi_checked:
            self._sapi_checked = True
            self._sapi_available = _probe_windows_sapi()
        return self._sapi_available

    def find_whisper_binary(self) -> Path | None:
        names = ("whisper-cli.exe", "main.exe", "whisper.exe") if platform.system() == "Windows" else ("whisper-cli", "whisper-cpp", "whisper")
        for root in (self.voice_dir, self.runtime_dir):
            if root.exists():
                for n in names:
                    for p in root.rglob(n):
                        if p.is_file():
                            return p
        for n in ("whisper-cli", "whisper-cpp", "whisper"):
            hit = shutil.which(n)
            if hit:
                return Path(hit)
        if platform.system() == "Darwin":
            for mac_p in ("/opt/homebrew/bin/whisper-cli", "/usr/local/bin/whisper-cli"):
                if Path(mac_p).is_file():
                    return Path(mac_p)
        return None

    def list_models(self) -> list[dict[str, Any]]:
        installed = {p.name for p in self.voice_dir.glob("*.bin")}
        with self._lock:
            dl_snap = {k: dict(v) for k, v in self._downloads.items()}
        out = []
        for m in OPTIONAL_WHISPER_MODELS:
            out.append({**m, "installed": m["filename"] in installed, "download": dl_snap.get(m["id"])})
        return out

    def status(self) -> dict[str, Any]:
        wbin = self.find_whisper_binary()
        models = self.list_models()
        installed_models = [m["filename"] for m in models if m["installed"]]
        whisper_ready = bool(wbin and installed_models)
        sapi_ok = False if whisper_ready else self._has_windows_sapi()
        with self._lock:
            setup_snap = dict(self._setup_state)
        return {
            "tts_mode": "native_web_speech",
            "whisper_binary_installed": wbin is not None,
            "whisper_binary_path": str(wbin) if wbin else "",
            "installed_models": installed_models,
            "os_speech_available": sapi_ok,
            "local_stt_ready": bool(whisper_ready or sapi_ok),
            "stt_engine": "whisper.cpp" if whisper_ready else ("windows_sapi" if sapi_ok else "not_installed"),
            "setup": setup_snap,
            "catalog": models,
        }

    def _download_file(self, url: str, dest: Path, progress_cb: Any = None) -> None:
        tmp = dest.with_name(dest.name + ".part")
        ctx = _ssl_context()
        req = urllib.request.Request(url, headers={"User-Agent": "jelSI-Voice/1.0"})
        with urllib.request.urlopen(req, timeout=90, context=ctx) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            with open(tmp, "wb") as f:
                while True:
                    blk = resp.read(512 * 1024)
                    if not blk:
                        break
                    f.write(blk)
                    got += len(blk)
                    if total > 0 and progress_cb:
                        progress_cb(round(got * 100.0 / total, 1))
        if dest.exists():
            dest.unlink()
        tmp.replace(dest)

    def _install_whisper_binary_sync(self) -> Path:
        existing = self.find_whisper_binary()
        if existing:
            return existing
        sys_name = platform.system()
        if sys_name == "Darwin":
            brew = shutil.which("brew") or ("/opt/homebrew/bin/brew" if Path("/opt/homebrew/bin/brew").is_file() else "")
            if brew:
                proc = subprocess.run([brew, "install", "whisper-cpp"], capture_output=True, text=True, timeout=300)
                if proc.returncode == 0:
                    found = self.find_whisper_binary()
                    if found:
                        return found
            raise RuntimeError("Install whisper-cli on macOS via `brew install whisper-cpp`, then click retry.")
        if sys_name != "Windows":
            raise RuntimeError("Install `whisper-cli` (whisper.cpp) on your PATH or place it in data/voice/.")

        # Windows: fetch latest official prebuilt whisper-bin-x64.zip from ggml-org/whisper.cpp releases
        ctx = _ssl_context()
        req = urllib.request.Request(_WHISPER_GITHUB_LATEST, headers={"User-Agent": "jelSI-Voice/1.0", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=20, context=ctx) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        assets = rel.get("assets") or []
        chosen = None
        for pref in ("whisper-bin-x64.zip", "whisper-blas-bin-x64.zip"):
            chosen = next((a for a in assets if str(a.get("name", "")).lower() == pref), None)
            if chosen:
                break
        if not chosen:
            chosen = next((a for a in assets if "x64" in str(a.get("name", "")).lower() and str(a.get("name", "")).lower().endswith(".zip") and "cublas" not in str(a.get("name", "")).lower()), None)
        if not chosen or not chosen.get("browser_download_url"):
            raise RuntimeError("Could not locate Windows x64 whisper.cpp release zip on GitHub.")

        zip_path = self.voice_dir / "whisper-bin-x64.zip"
        bin_dir = self.voice_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._download_file(str(chosen["browser_download_url"]), zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    base = Path(member.filename).name
                    if base.lower().endswith((".exe", ".dll")):
                        with zf.open(member, "r") as src, open(bin_dir / base, "wb") as dst:
                            shutil.copyfileobj(src, dst)
        finally:
            zip_path.unlink(missing_ok=True)

        found = self.find_whisper_binary()
        if not found:
            raise RuntimeError("Downloaded whisper.cpp archive did not contain whisper-cli.exe.")
        return found

    def start_one_click_setup(self, internet_enabled: bool, model_id: str = "whisper-tiny-en") -> dict[str, Any]:
        """1-click install of BOTH the local whisper-cli binary and the chosen Whisper GGUF/GGML model."""
        if not internet_enabled:
            raise PermissionError("Enable Internet Access in Settings (temporarily) to download the local Whisper voice engine.")
        entry = next((m for m in OPTIONAL_WHISPER_MODELS if m["id"] == model_id), OPTIONAL_WHISPER_MODELS[0])
        with self._lock:
            if self._setup_state.get("status") == "downloading":
                return dict(self._setup_state)
            self._setup_state = {"status": "downloading", "message": "Downloading local whisper-cli binary…", "progress_pct": 8.0, "error": ""}

        def _worker() -> None:
            try:
                self._install_whisper_binary_sync()
                dest = self.voice_dir / entry["filename"]
                if not dest.exists():
                    with self._lock:
                        self._setup_state = {"status": "downloading", "message": f"Downloading {entry['filename']} ({entry['size_mb']} MB)…", "progress_pct": 30.0, "error": ""}
                    def _on_p(pct: float) -> None:
                        with self._lock:
                            self._setup_state["progress_pct"] = round(30.0 + pct * 0.68, 1)
                    self._download_file(entry["url"], dest, progress_cb=_on_p)
                with self._lock:
                    self._setup_state = {"status": "completed", "message": "100% Local Whisper Voice Engine ready!", "progress_pct": 100.0, "error": ""}
            except Exception as exc:
                with self._lock:
                    self._setup_state = {"status": "error", "message": "Voice engine setup failed.", "progress_pct": 0.0, "error": str(exc)}

        threading.Thread(target=_worker, name="jelsi-voice-setup", daemon=True).start()
        with self._lock:
            return dict(self._setup_state)

    def start_model_download(self, model_id: str, internet_enabled: bool) -> dict[str, Any]:
        if not internet_enabled:
            raise PermissionError("Enable Internet Access in Settings to download an optional Whisper STT model.")
        entry = next((m for m in OPTIONAL_WHISPER_MODELS if m["id"] == model_id), None)
        if not entry:
            raise ValueError(f"Unknown Whisper model id: {model_id}")
        with self._lock:
            cur = self._downloads.get(model_id)
            if cur and cur.get("status") == "downloading":
                return dict(cur)
            st = {"model_id": model_id, "filename": entry["filename"], "status": "downloading", "progress_pct": 0.0, "error": ""}
            self._downloads[model_id] = st

        def _worker() -> None:
            dest = self.voice_dir / entry["filename"]
            try:
                # Also ensure whisper-cli binary is installed so downloading a model immediately makes mic input work!
                if not self.find_whisper_binary():
                    try:
                        self._install_whisper_binary_sync()
                    except Exception:
                        pass
                def _on_p(pct: float) -> None:
                    with self._lock:
                        self._downloads[model_id]["progress_pct"] = pct
                self._download_file(entry["url"], dest, progress_cb=_on_p)
                with self._lock:
                    self._downloads[model_id]["status"] = "completed"
                    self._downloads[model_id]["progress_pct"] = 100.0
            except Exception as exc:
                with self._lock:
                    self._downloads[model_id]["status"] = "error"
                    self._downloads[model_id]["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return dict(st)

    def _transcribe_windows_sapi(self, wav_path: Path) -> str:
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        safe_p = str(wav_path).replace("'", "''")
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine; "
            "$rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
            f"$rec.SetInputToWaveFile('{safe_p}'); "
            "$parts = @(); "
            "while ($true) { $r = $rec.Recognize(); if ($null -eq $r) { break }; $parts += $r.Text }; "
            "Write-Output ($parts -join ' ')"
        )
        proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=30, creationflags=creation_flags)
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or "Windows SAPI failed").strip()[:220])
        return (proc.stdout or "").strip()

    def transcribe_audio_bytes(self, raw_bytes: bytes, filename: str = "recording.wav") -> dict[str, Any]:
        if not raw_bytes or len(raw_bytes) < 64:
            raise ValueError("Audio recording was empty — hold/speak for a moment before stopping.")
        wbin = self.find_whisper_binary()
        models = sorted(self.voice_dir.glob("ggml-*.bin"))
        suffix = Path(filename or "audio.wav").suffix.lower() or ".wav"
        with tempfile.TemporaryDirectory(prefix="jelsi_stt_") as td:
            in_p = Path(td) / f"input{suffix}"
            in_p.write_bytes(raw_bytes)
            if wbin and models:
                cmd = [str(wbin), "-m", str(models[0]), "-f", str(in_p), "--no-timestamps"]
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if platform.system() == "Windows" else 0
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, creationflags=creation_flags)
                if proc.returncode != 0:
                    raise RuntimeError(f"whisper-cli failed: {(proc.stderr or proc.stdout).strip()[:240]}")
                text = " ".join(ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip() and not ln.strip().startswith("["))
                return {"ok": True, "text": text.strip(), "model": models[0].name, "engine": "whisper.cpp"}
            if self._has_windows_sapi() and suffix == ".wav":
                txt = self._transcribe_windows_sapi(in_p)
                return {"ok": True, "text": txt, "model": "windows-sapi", "engine": "windows_sapi"}
        raise RuntimeError(
            "Local Whisper voice engine is not installed yet. Go to Settings → Local Voice Engine (or click Install Local Voice) "
            "for 1-click offline Whisper setup — or press Win+H (Windows) / Fn Fn (macOS) for built-in OS dictation."
        )
