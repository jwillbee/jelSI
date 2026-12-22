"""Multi-File Vibe Coding Project Workspace, Transactional Checkpoints, Live Preview & Deploy Exporter.

Gives jelSI Core (and the jelSI-Vibe edition) a safe, sandboxed multi-file application workspace:
- Isolated project folders under `data/projects/<project_id>/` with strict path-traversal guards
- Atomic multi-file batch edits (`apply_files`) with pre-commit syntax validation & automatic rollback
- Lightweight snapshot checkpoints (1-click rollback without requiring external tools)
- Sandboxed loopback (`127.0.0.1`) live preview HTTP server for web apps
- 1-click export bundles (`static_zip` for web hosting, `docker_bundle` with generated Dockerfile)
"""
from __future__ import annotations

import ast
import functools
import http.server
import json
import re
import secrets
import shutil
import socketserver
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.logging_utils import log_event
from ..paths import DATA_DIR, EXPORTS_DIR, ensure_directories

PROJECTS_DIR = DATA_DIR / "projects"

_TEMPLATES: dict[str, dict[str, str]] = {
    "web_static": {
        "index.html": (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"UTF-8\" />\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            "  <title>jelSI App</title>\n  <link rel=\"stylesheet\" href=\"styles.css\" />\n"
            "</head>\n<body>\n  <main class=\"app\">\n    <h1>Hello from jelSI Vibe</h1>\n"
            "    <p>Edit files or ask jelSI to build features.</p>\n  </main>\n"
            "  <script src=\"app.js\"></script>\n</body>\n</html>\n"
        ),
        "styles.css": (
            "body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 32px; }\n"
            ".app { max-width: 760px; margin: 0 auto; }\n"
        ),
        "app.js": "console.log('jelSI Vibe app ready');\n",
    },
    "python_web": {
        "app.py": (
            "from http.server import HTTPServer, BaseHTTPRequestHandler\n\n"
            "class Handler(BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200)\n"
            "        self.send_header('Content-Type', 'text/plain')\n"
            "        self.end_headers()\n"
            "        self.wfile.write(b'Hello from jelSI Python Web App!')\n\n"
            "if __name__ == '__main__':\n"
            "    HTTPServer(('127.0.0.1', 8080), Handler).serve_forever()\n"
        ),
        "requirements.txt": "",
    },
    "cli_tool": {
        "main.py": (
            "def main() -> None:\n"
            "    print('Hello from jelSI CLI Tool!')\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        ),
    },
}


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    return (s[:40].strip("-") or "project")


def _validate_rel_path(project_root: Path, rel_path: str) -> Path:
    orig = str(rel_path or "").strip()
    if not orig or "\x00" in orig or orig.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", orig):
        raise ValueError(f"Unsafe absolute or malformed project file path: '{rel_path}'")
    raw = orig.replace("\\", "/")
    if ".." in raw.split("/") or raw.startswith(".jelsi_") or raw.startswith(".git"):
        raise ValueError(f"Unsafe project file path: '{rel_path}'")
    full = (project_root / raw).resolve()
    root_res = project_root.resolve()
    if root_res not in full.parents and full != root_res:
        raise ValueError(f"Path escapes project sandbox: '{rel_path}'")
    return full


def _validate_file_syntax(rel_path: str, content: str) -> str | None:
    """Return error string if file fails deterministic syntax validation, else None."""
    ext = Path(rel_path).suffix.lower()
    if ext == ".py":
        try:
            ast.parse(content)
        except SyntaxError as exc:
            return f"Python syntax error in {rel_path} line {exc.lineno}: {exc.msg}"
    elif ext == ".json":
        try:
            json.loads(content)
        except Exception as exc:
            return f"Invalid JSON in {rel_path}: {exc}"
    return None


class _QuietPreviewHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class VibeProjectManager:
    """Sandboxed multi-file project workspace with transactional checkpoints, live preview & deploy export."""

    def __init__(self, projects_dir: Path = PROJECTS_DIR, exports_dir: Path = EXPORTS_DIR) -> None:
        ensure_directories()
        self.projects_dir = Path(projects_dir)
        self.exports_dir = Path(exports_dir)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._previews: dict[str, dict[str, Any]] = {}

    def _meta_path(self, project_id: str) -> Path:
        return self.projects_dir / project_id / ".jelsi_project.json"

    def _checkpoints_dir(self, project_id: str) -> Path:
        return self.projects_dir / project_id / ".jelsi_checkpoints"

    def _project_root(self, project_id: str) -> Path:
        pid = re.sub(r"[^a-zA-Z0-9_-]", "", str(project_id or "").strip())
        if not pid:
            raise ValueError("Invalid project_id.")
        root = self.projects_dir / pid
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Project '{pid}' not found.")
        return root

    def create_project(self, name: str, template: str = "web_static", description: str = "") -> dict[str, Any]:
        clean_name = (name or "Untitled App").strip()[:80]
        tpl = template if template in _TEMPLATES else "web_static"
        pid = f"{_slugify(clean_name)}-{secrets.token_hex(3)}"
        root = self.projects_dir / pid
        root.mkdir(parents=True, exist_ok=True)

        now = datetime.now(timezone.utc).isoformat()
        meta = {
            "project_id": pid,
            "name": clean_name,
            "template": tpl,
            "description": (description or "").strip()[:240],
            "created_at": now,
            "updated_at": now,
            "checkpoints": [],
        }
        for rel, body in _TEMPLATES[tpl].items():
            fp = _validate_rel_path(root, rel)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")

        self._meta_path(pid).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log_event("vibe", "project_created", project_id=pid, template=tpl)
        return self.get_project(pid)

    def list_projects(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.projects_dir.iterdir()):
            if not p.is_dir():
                continue
            mp = p / ".jelsi_project.json"
            if not mp.exists():
                continue
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                meta["preview_url"] = self._previews.get(p.name, {}).get("url", "")
                out.append(meta)
            except Exception:
                continue
        out.sort(key=lambda x: str(x.get("updated_at", "")), reverse=True)
        return out

    def get_project(self, project_id: str) -> dict[str, Any]:
        root = self._project_root(project_id)
        mp = self._meta_path(root.name)
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"project_id": root.name, "name": root.name}
        files = []
        for fp in sorted(root.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(root).as_posix()
            if rel.startswith(".jelsi_") or rel.startswith(".git/"):
                continue
            files.append({"path": rel, "size_bytes": fp.stat().st_size})
        meta["files"] = files
        meta["preview_url"] = self._previews.get(root.name, {}).get("url", "")
        return meta

    def read_file(self, project_id: str, rel_path: str) -> str:
        root = self._project_root(project_id)
        fp = _validate_rel_path(root, rel_path)
        if not fp.exists() or not fp.is_file():
            raise FileNotFoundError(f"File '{rel_path}' not found in project '{project_id}'.")
        return fp.read_text(encoding="utf-8", errors="ignore")

    def _snapshot_checkpoint(self, root: Path, message: str) -> str:
        ck_id = f"ck_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
        ck_dir = self._checkpoints_dir(root.name)
        ck_dir.mkdir(parents=True, exist_ok=True)
        ck_zip = ck_dir / f"{ck_id}.zip"
        with zipfile.ZipFile(ck_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in sorted(root.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(root).as_posix()
                if rel.startswith(".jelsi_") or rel.startswith(".git/"):
                    continue
                zf.write(fp, arcname=rel)
        return ck_id

    def apply_files(
        self,
        project_id: str,
        files: dict[str, str],
        *,
        message: str = "Transactional multi-file edit",
        validate_syntax: bool = True,
    ) -> dict[str, Any]:
        """Atomically validate, checkpoint, and write multiple project files (auto-rolls back on any syntax error)."""
        if not isinstance(files, dict) or not files:
            raise ValueError("files dict with at least one path->content entry is required.")
        root = self._project_root(project_id)

        # 1. Pre-validate ALL paths and syntax BEFORE touching disk!
        validated: list[tuple[str, Path, str]] = []
        for rel, content in files.items():
            fp = _validate_rel_path(root, rel)
            body = str(content or "")
            if validate_syntax:
                err = _validate_file_syntax(rel, body)
                if err:
                    raise ValueError(err)
            validated.append((rel, fp, body))

        with self._lock:
            # 2. Snapshot clean checkpoint before applying
            ck_id = self._snapshot_checkpoint(root, message)
            for _rel, fp, body in validated:
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(body, encoding="utf-8")

            mp = self._meta_path(root.name)
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"project_id": root.name, "checkpoints": []}
            cks = list(meta.get("checkpoints") or [])
            cks.append({"id": ck_id, "message": message[:140], "ts": datetime.now(timezone.utc).isoformat(), "files": [r for r, _, _ in validated]})
            meta["checkpoints"] = cks[-25:]
            meta["updated_at"] = datetime.now(timezone.utc).isoformat()
            mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        log_event("vibe", "files_applied", project_id=root.name, count=len(validated), checkpoint=ck_id)
        return {"ok": True, "checkpoint_id": ck_id, "written": [r for r, _, _ in validated], "project": self.get_project(root.name)}

    def rollback_last_checkpoint(self, project_id: str) -> dict[str, Any]:
        """Restore project files to the most recent pre-edit checkpoint."""
        root = self._project_root(project_id)
        with self._lock:
            mp = self._meta_path(root.name)
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
            cks = list(meta.get("checkpoints") or [])
            if not cks:
                raise ValueError("No checkpoints available to roll back.")
            last_ck = cks.pop()
            ck_zip = self._checkpoints_dir(root.name) / f"{last_ck['id']}.zip"
            if not ck_zip.exists():
                raise FileNotFoundError(f"Checkpoint archive '{last_ck['id']}' not found.")

            # Clear current project files (preserving .jelsi_* metadata)
            for item in list(root.iterdir()):
                if item.name.startswith(".jelsi_") or item.name == ".git":
                    continue
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)

            with zipfile.ZipFile(ck_zip, "r") as zf:
                for member in zf.namelist():
                    dest = _validate_rel_path(root, member)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(member))
            ck_zip.unlink(missing_ok=True)

            meta["checkpoints"] = cks
            meta["updated_at"] = datetime.now(timezone.utc).isoformat()
            mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        log_event("vibe", "checkpoint_rollback", project_id=root.name, restored=last_ck["id"])
        return {"ok": True, "restored_checkpoint": last_ck["id"], "project": self.get_project(root.name)}

    def start_preview(self, project_id: str) -> dict[str, Any]:
        """Start a sandboxed 127.0.0.1 live preview HTTP server for this project."""
        root = self._project_root(project_id)
        with self._lock:
            existing = self._previews.get(root.name)
            if existing and existing.get("server"):
                return {"running": True, "project_id": root.name, "url": existing["url"], "port": existing["port"]}

            handler = functools.partial(_QuietPreviewHandler, directory=str(root))
            httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
            port = int(httpd.server_address[1])
            url = f"http://127.0.0.1:{port}/"
            th = threading.Thread(target=httpd.serve_forever, name=f"jelsi-preview-{root.name}", daemon=True)
            th.start()
            self._previews[root.name] = {"server": httpd, "thread": th, "port": port, "url": url}
            log_event("vibe", "preview_started", project_id=root.name, url=url)
            return {"running": True, "project_id": root.name, "url": url, "port": port}

    def stop_preview(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            info = self._previews.pop(str(project_id or "").strip(), None)
            if info and info.get("server"):
                try:
                    info["server"].shutdown()
                    info["server"].server_close()
                except Exception:
                    pass
                return {"stopped": True, "project_id": project_id}
            return {"stopped": False, "project_id": project_id}

    def stop_all_previews(self) -> None:
        with self._lock:
            for pid in list(self._previews.keys()):
                self.stop_preview(pid)

    def export_project(self, project_id: str, target: str = "static_zip") -> dict[str, Any]:
        """Package the project into a deployable zip bundle (`static_zip` or `docker_bundle`)."""
        root = self._project_root(project_id)
        tgt = target if target in ("static_zip", "docker_bundle") else "static_zip"
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_name = f"{root.name}-{tgt}-{stamp}.zip"
        out_path = self.exports_dir / out_name

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in sorted(root.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(root).as_posix()
                if rel.startswith(".jelsi_") or rel.startswith(".git/"):
                    continue
                zf.write(fp, arcname=rel)
            if tgt == "docker_bundle":
                has_py = (root / "app.py").exists()
                dockerfile = (
                    "FROM python:3.13-slim\nWORKDIR /app\nCOPY . .\nEXPOSE 8080\nCMD [\"python\", \"app.py\"]\n"
                    if has_py
                    else "FROM nginx:alpine\nCOPY . /usr/share/nginx/html\nEXPOSE 80\n"
                )
                zf.writestr("Dockerfile", dockerfile)
                zf.writestr("README_DEPLOY.md", f"# Deploy {root.name}\n\n```bash\ndocker build -t {root.name} .\ndocker run -p 8080:{'8080' if has_py else '80'} {root.name}\n```\n")

        log_event("vibe", "project_exported", project_id=root.name, target=tgt, filename=out_name)
        return {
            "project_id": root.name,
            "target": tgt,
            "filename": out_name,
            "path": str(out_path),
            "size_kb": round(out_path.stat().st_size / 1024, 1),
        }
