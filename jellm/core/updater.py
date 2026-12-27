"""Daily GitHub Release Update Checker & Installer for jelSI.

Checks GitHub Releases API once per 24 hours (when Online) or on demand from Settings,
tracks "Remind Me Later" (24h snooze) and "Close" (version dismissal), and downloads
and launches the official Windows Setup installer when the user chooses Update Now.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_UPDATE_REPO = "jwillbee/jelSI"
DAILY_INTERVAL_SEC = 86400


def parse_version(ver: str) -> tuple[int, ...]:
    """Parse semver-like string ('v1.3.0', '1.3.1-beta') into comparable integer tuple."""
    nums = re.findall(r"\d+", str(ver or ""))
    if not nums:
        return (0, 0, 0)
    parts = [int(n) for n in nums[:4]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def is_newer_version(latest: str, current: str) -> bool:
    return parse_version(latest) > parse_version(current)


def _select_platform_asset(assets: list[dict[str, Any]]) -> tuple[str, str]:
    """Select the best downloadable installer asset for the current OS."""
    if not isinstance(assets, list):
        return "", ""
    if sys.platform == "win32":
        # Prefer Windows Setup .exe, then any .exe, then Windows .zip
        for a in assets:
            name = str(a.get("name") or "")
            url = str(a.get("browser_download_url") or "")
            if name.lower().endswith(".exe") and "setup" in name.lower() and url:
                return url, name
        for a in assets:
            name = str(a.get("name") or "")
            url = str(a.get("browser_download_url") or "")
            if name.lower().endswith(".exe") and url:
                return url, name
        for a in assets:
            name = str(a.get("name") or "")
            url = str(a.get("browser_download_url") or "")
            if "win" in name.lower() and name.lower().endswith(".zip") and url:
                return url, name
    elif sys.platform == "darwin":
        for a in assets:
            name = str(a.get("name") or "")
            url = str(a.get("browser_download_url") or "")
            if name.lower().endswith((".dmg", ".pkg")) and url:
                return url, name
    else:
        for a in assets:
            name = str(a.get("name") or "")
            url = str(a.get("browser_download_url") or "")
            if name.lower().endswith((".appimage", ".deb", ".rpm", ".tar.gz")) and url:
                return url, name
    return "", ""


def check_github_release(
    repo: str,
    current_version: str,
    *,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Query GitHub Releases API for the latest release of `owner/repo`."""
    clean_repo = re.sub(r"^https?://github\.com/", "", str(repo or DEFAULT_UPDATE_REPO).strip()).strip("/")
    if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", clean_repo):
        return {
            "ok": False,
            "error": f"Invalid GitHub repository format: '{repo}'. Expected 'owner/repo'.",
            "current_version": current_version,
            "update_available": False,
        }

    api_url = f"https://api.github.com/repos/{clean_repo}/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"jelSI-Updater/{current_version}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {
                "ok": True,
                "update_available": False,
                "current_version": current_version,
                "latest_version": current_version,
                "repo": clean_repo,
                "message": f"No published GitHub releases found yet at github.com/{clean_repo}.",
                "checked_at": int(time.time()),
            }
        return {
            "ok": False,
            "error": f"GitHub API error (HTTP {exc.code})",
            "current_version": current_version,
            "update_available": False,
            "repo": clean_repo,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Unable to reach GitHub: {exc}",
            "current_version": current_version,
            "update_available": False,
            "repo": clean_repo,
        }

    tag = str(data.get("tag_name") or "").strip()
    latest_clean = tag.lstrip("vV") or current_version
    dl_url, asset_name = _select_platform_asset(data.get("assets") or [])
    html_url = str(data.get("html_url") or f"https://github.com/{clean_repo}/releases/latest")
    update_avail = is_newer_version(latest_clean, current_version)
    return {
        "ok": True,
        "update_available": update_avail,
        "current_version": current_version,
        "latest_version": latest_clean,
        "tag_name": tag,
        "release_name": str(data.get("name") or f"jelSI v{latest_clean}"),
        "release_notes": str(data.get("body") or "")[:3000],
        "published_at": str(data.get("published_at") or ""),
        "download_url": dl_url,
        "asset_name": asset_name,
        "html_url": html_url,
        "repo": clean_repo,
        "checked_at": int(time.time()),
    }


def should_run_daily_check(state: dict[str, Any], now: float | None = None) -> bool:
    """Return True if at least 24 hours have passed since the last GitHub release check."""
    t = time.time() if now is None else float(now)
    last_ts = float(state.get("last_checked_at") or 0)
    return (t - last_ts) >= DAILY_INTERVAL_SEC


def should_prompt_user(state: dict[str, Any], current_version: str, now: float | None = None) -> bool:
    """Return True when a newer version is known and neither snoozed (Remind Later) nor dismissed (Close)."""
    t = time.time() if now is None else float(now)
    latest = str(state.get("latest_version") or "").strip()
    if not latest or not is_newer_version(latest, current_version):
        return False
    remind_after = float(state.get("remind_after_ts") or 0)
    if remind_after > 0 and t < remind_after:
        return False
    dismissed = str(state.get("dismissed_version") or "").strip()
    if dismissed and parse_version(dismissed) >= parse_version(latest):
        return False
    return True


def download_and_launch_installer(
    download_url: str,
    asset_name: str = "",
    *,
    dest_dir: Path | None = None,
    launch: bool = True,
) -> dict[str, Any]:
    """Download the official release installer from GitHub and launch it detached on Windows."""
    url = (download_url or "").strip()
    if not url.startswith("https://"):
        return {"ok": False, "error": "Download URL must use HTTPS."}

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", (asset_name or Path(url.split("?")[0]).name or "jelSI-Setup.exe"))
    target_dir = dest_dir or (Path(tempfile.gettempdir()) / "jelSI_updates")
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "jelSI-Updater/1.3"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(target_path, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out_f.write(chunk)
        size = target_path.stat().st_size
        if size < 1024:
            return {"ok": False, "error": "Downloaded installer file appears incomplete."}
    except Exception as exc:
        return {"ok": False, "error": f"Failed to download update: {exc}"}

    launched = False
    if launch:
        try:
            if sys.platform == "win32" and target_path.suffix.lower() == ".exe":
                flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                subprocess.Popen([str(target_path)], creationflags=flags, close_fds=True)
                launched = True
            elif sys.platform == "win32":
                os.startfile(str(target_path))  # type: ignore[attr-defined]
                launched = True
        except Exception as exc:
            return {
                "ok": True,
                "launched": False,
                "installer_path": str(target_path),
                "size_bytes": size,
                "message": f"Downloaded to {target_path}, but auto-launch failed ({exc}). Please double-click the file to install.",
            }

    return {
        "ok": True,
        "launched": launched,
        "installer_path": str(target_path),
        "size_bytes": size,
        "message": f"Downloaded {safe_name} ({size / (1024 * 1024):.1f} MB) and launched the installer." if launched else f"Downloaded {safe_name} to {target_path}.",
    }
