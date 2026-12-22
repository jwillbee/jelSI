"""Zero-Dependency Model Context Protocol (MCP) Client Bridge for jelSI.

Supports:
- `stdio` MCP servers (local JSON-RPC 2.0 subprocesses, e.g. python/node/uvx/npx servers)
- `http` Streamable HTTP MCP servers (JSON-RPC 2.0 over POST, strictly honoring Offline Mode for non-loopback hosts)

Zero overhead when unused: servers are lazy-initialized only when configured, enabled, and invoked/tested.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any

from .web_gateway import DomainBlockedError, InternetDisabledError, WebGateway

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


class _StdioMcpSession:
    """Persistent newline-delimited JSON-RPC 2.0 session over a local MCP stdio subprocess."""

    def __init__(self, command: str, args: list[str], env_extra: dict[str, str] | None = None) -> None:
        self.command = command
        self.args = args
        self.env_extra = env_extra or {}
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._req_id = 0
        self._initialized = False

    def _ensure_proc(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        import os

        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in self.env_extra.items()})
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="ignore",
            bufsize=1,
            env=env,
            creationflags=creation_flags,
        )
        self._initialized = False

    def _rpc(self, method: str, params: dict[str, Any] | None = None, timeout_sec: float = 12.0, notify: bool = False) -> Any:
        with self._lock:
            self._ensure_proc()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                msg["params"] = params
            if not notify:
                self._req_id += 1
                expected_id = self._req_id
                msg["id"] = expected_id
            else:
                expected_id = None

            self._proc.stdin.write(json.dumps(msg) + "\n")
            self._proc.stdin.flush()
            if notify:
                return None

            result_box: dict[str, Any] = {}
            err_box: list[str] = []

            def _reader() -> None:
                assert self._proc is not None and self._proc.stdout is not None
                deadline = time.time() + timeout_sec
                while time.time() < deadline:
                    line = self._proc.stdout.readline()
                    if not line:
                        err_box.append("MCP server closed stdout unexpectedly.")
                        return
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict) and obj.get("id") == expected_id:
                        result_box["data"] = obj
                        return

            t = threading.Thread(target=_reader, daemon=True)
            t.start()
            t.join(timeout=timeout_sec)
            if t.is_alive():
                raise TimeoutError(f"MCP stdio request '{method}' timed out after {timeout_sec}s.")
            if err_box:
                raise RuntimeError(err_box[0])
            resp = result_box.get("data")
            if not isinstance(resp, dict):
                raise RuntimeError(f"No JSON-RPC response received for '{method}'.")
            if "error" in resp and resp["error"]:
                err_obj = resp["error"]
                raise RuntimeError(f"MCP error: {err_obj.get('message', err_obj) if isinstance(err_obj, dict) else err_obj}")
            return resp.get("result")

    def initialize(self) -> dict[str, Any]:
        if self._initialized and self._proc is not None and self._proc.poll() is None:
            return {"status": "already_initialized"}
        res = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "jelSI", "version": "1.0.0"},
            },
            timeout_sec=10.0,
        )
        try:
            self._rpc("notifications/initialized", {}, notify=True)
        except Exception:
            pass
        self._initialized = True
        return res if isinstance(res, dict) else {}

    def list_tools(self) -> list[dict[str, Any]]:
        self.initialize()
        res = self._rpc("tools/list", {}, timeout_sec=10.0)
        return list((res or {}).get("tools", [])) if isinstance(res, dict) else []

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        self.initialize()
        return self._rpc("tools/call", {"name": tool_name, "arguments": arguments or {}}, timeout_sec=20.0)

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=3)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
            self._initialized = False


class McpManager:
    """Manages user-configured local stdio and HTTP MCP servers for jelSI's tool agent."""

    def __init__(self, config_store: Any, web_gateway: WebGateway) -> None:
        self.config = config_store
        self.web = web_gateway
        self._lock = threading.RLock()
        self._sessions: dict[str, _StdioMcpSession] = {}
        self._tool_cache: dict[str, list[dict[str, Any]]] = {}

    def _get_servers_cfg(self) -> list[dict[str, Any]]:
        mcp_cfg = self.config.section("mcp") or {}
        servers = mcp_cfg.get("servers") or []
        return [dict(s) for s in servers if isinstance(s, dict)]

    def _save_servers_cfg(self, servers: list[dict[str, Any]]) -> None:
        mcp_cfg = self.config.section("mcp") or {"enabled": True}
        mcp_cfg["servers"] = servers
        self.config.set_section("mcp", mcp_cfg)

    def list_servers(self) -> list[dict[str, Any]]:
        servers = self._get_servers_cfg()
        out: list[dict[str, Any]] = []
        for s in servers:
            sid = str(s.get("id", ""))
            tools = self._tool_cache.get(sid, [])
            out.append({**s, "discovered_tools": tools, "tool_count": len(tools)})
        return out

    def add_server(
        self,
        name: str,
        transport: str = "stdio",
        command: str = "",
        args: list[str] | str = "",
        url: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        name = name.strip()
        transport = transport.strip().lower()
        if not name:
            raise ValueError("MCP server name is required.")
        if transport not in ("stdio", "http"):
            raise ValueError("Transport must be 'stdio' or 'http'.")
        parsed_args: list[str]
        if isinstance(args, list):
            parsed_args = [str(a) for a in args if str(a).strip()]
        else:
            parsed_args = shlex.split(str(args or "")) if str(args or "").strip() else []

        if transport == "stdio" and not command.strip():
            raise ValueError("Command is required for stdio MCP servers (e.g. 'python' or 'npx').")
        if transport == "http" and not url.strip().startswith(("http://", "https://")):
            raise ValueError("Valid http:// or https:// URL is required for HTTP MCP servers.")

        entry = {
            "id": f"mcp_{uuid.uuid4().hex[:8]}",
            "name": name,
            "transport": transport,
            "command": command.strip(),
            "args": parsed_args,
            "url": url.strip(),
            "enabled": bool(enabled),
        }
        with self._lock:
            servers = self._get_servers_cfg()
            servers.append(entry)
            self._save_servers_cfg(servers)
        return entry

    def remove_server(self, server_id: str) -> bool:
        with self._lock:
            sess = self._sessions.pop(server_id, None)
            if sess:
                sess.close()
            self._tool_cache.pop(server_id, None)
            servers = self._get_servers_cfg()
            kept = [s for s in servers if s.get("id") != server_id]
            if len(kept) == len(servers):
                return False
            self._save_servers_cfg(kept)
            return True

    def _http_rpc(self, url: str, method: str, params: dict[str, Any], internet_cfg: dict[str, Any]) -> Any:
        # Loopback HTTP MCP servers work offline; remote HTTP MCP servers require Online Mode + domain check!
        if not _is_loopback_url(url):
            self.web._assert_allowed(internet_cfg, url)
        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        opener = _LOCAL_OPENER if _is_loopback_url(url) else urllib.request.build_opener()
        with opener.open(req, timeout=15) as resp:
            data = json.loads(resp.read(512_000).decode("utf-8", errors="ignore"))
        if isinstance(data, dict) and data.get("error"):
            err = data["error"]
            raise RuntimeError(f"MCP HTTP error: {err.get('message', err) if isinstance(err, dict) else err}")
        return data.get("result") if isinstance(data, dict) else data

    def _get_stdio_session(self, srv: dict[str, Any]) -> _StdioMcpSession:
        sid = str(srv["id"])
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                sess = _StdioMcpSession(srv.get("command", ""), list(srv.get("args") or []))
                self._sessions[sid] = sess
            return sess

    def test_server(self, server_id: str) -> dict[str, Any]:
        servers = self._get_servers_cfg()
        srv = next((s for s in servers if s.get("id") == server_id), None)
        if not srv:
            raise ValueError(f"MCP server '{server_id}' not found.")
        internet_cfg = self.config.section("internet") or {}
        try:
            if srv.get("transport") == "stdio":
                sess = self._get_stdio_session(srv)
                tools = sess.list_tools()
            else:
                url = str(srv.get("url", ""))
                self._http_rpc(
                    url,
                    "initialize",
                    {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "jelSI", "version": "1.0.0"}},
                    internet_cfg,
                )
                res = self._http_rpc(url, "tools/list", {}, internet_cfg)
                tools = list((res or {}).get("tools", [])) if isinstance(res, dict) else []
            compact = [
                {
                    "name": str(t.get("name", "")),
                    "description": str(t.get("description", ""))[:220],
                    "inputSchema": t.get("inputSchema") or {},
                }
                for t in tools
                if t.get("name")
            ]
            with self._lock:
                self._tool_cache[server_id] = compact
            return {"ok": True, "server_id": server_id, "name": srv.get("name"), "tools": compact}
        except (InternetDisabledError, DomainBlockedError) as exc:
            return {"ok": False, "server_id": server_id, "error": str(exc), "tools": []}
        except Exception as exc:
            return {"ok": False, "server_id": server_id, "error": str(exc), "tools": []}

    def list_enabled_tools(self) -> list[dict[str, Any]]:
        """Return cached or freshly discovered tools from all enabled MCP servers (0 overhead if none configured)."""
        mcp_cfg = self.config.section("mcp") or {}
        if not mcp_cfg.get("enabled", True):
            return []
        servers = [s for s in self._get_servers_cfg() if s.get("enabled", True)]
        if not servers:
            return []
        all_tools: list[dict[str, Any]] = []
        for s in servers:
            sid = str(s["id"])
            tools = self._tool_cache.get(sid)
            if tools is None:
                res = self.test_server(sid)
                tools = res.get("tools", []) if res.get("ok") else []
            for t in tools or []:
                all_tools.append({
                    "qualified_name": f"mcp:{sid}:{t['name']}",
                    "server_id": sid,
                    "server_name": s.get("name", sid),
                    "tool_name": t["name"],
                    "description": t.get("description", ""),
                    "inputSchema": t.get("inputSchema", {}),
                })
        return all_tools

    def call_tool(self, server_id: str, tool_name: str, arguments: dict[str, Any]) -> str:
        servers = self._get_servers_cfg()
        srv = next((s for s in servers if s.get("id") == server_id), None)
        if not srv:
            return f"Error: MCP server '{server_id}' not found."
        internet_cfg = self.config.section("internet") or {}
        if srv.get("transport") == "stdio":
            sess = self._get_stdio_session(srv)
            res = sess.call_tool(tool_name, arguments)
        else:
            res = self._http_rpc(str(srv.get("url", "")), "tools/call", {"name": tool_name, "arguments": arguments or {}}, internet_cfg)
        if isinstance(res, dict) and isinstance(res.get("content"), list):
            parts = [str(c.get("text", c)) for c in res["content"]]
            return "\n".join(parts)[:3500]
        return json.dumps(res, ensure_ascii=False)[:3500]

    def close_all(self) -> None:
        with self._lock:
            for sess in self._sessions.values():
                try:
                    sess.close()
                except Exception:
                    pass
            self._sessions.clear()
