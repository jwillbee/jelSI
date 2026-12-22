"""Multi-LLM Connector & Collaboration Bridge for jelSI.

Allows jelSI to communicate with external or sibling LLMs:
- Local runtimes: Ollama, LM Studio, vLLM, other jelSI nodes (OpenAI-compatible)
- Cloud APIs (when Internet Access is explicitly enabled): OpenAI, Anthropic, Gemini, OpenRouter
Supports Direct Delegation and Multi-LLM Council Synthesis.
"""
from __future__ import annotations

import ipaddress
import json
import threading
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from ..core.guardrails import GuardrailEngine
from ..core.web_gateway import InternetDisabledError
from ..paths import CLUSTER_DIR, ensure_directories


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return host.endswith(".local")


class MultiLLMBridge:
    def __init__(self, guardrails: GuardrailEngine, store_path: Path = CLUSTER_DIR / "external_llms.json") -> None:
        ensure_directories()
        self.guardrails = guardrails
        self.store_path = store_path
        self._lock = threading.RLock()
        self._connectors: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if self.store_path.exists():
            try:
                return json.loads(self.store_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return []

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(json.dumps(self._connectors, indent=2), encoding="utf-8")

    def list_connectors(self, include_secrets: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for c in self._connectors:
                item = dict(c)
                if not include_secrets:
                    item["has_api_key"] = bool(item.get("api_key"))
                    item["api_key"] = ""
                out.append(item)
            return out

    def add_connector(
        self,
        name: str,
        provider: str,
        base_url: str,
        model: str,
        api_key: str = "",
        role: str = "general",
    ) -> dict[str, Any]:
        with self._lock:
            entry = {
                "id": "llm-" + uuid.uuid4().hex[:10],
                "name": name.strip() or f"{provider}:{model}",
                "provider": provider.strip().lower(),  # openai_compat | ollama | anthropic | gemini | jellm_peer
                "base_url": base_url.strip().rstrip("/"),
                "model": model.strip(),
                "api_key": api_key.strip(),
                "role": role.strip() or "general",
                "is_local": _is_local_url(base_url),
            }
            self._connectors.append(entry)
            self._save()
            safe = dict(entry)
            safe["has_api_key"] = bool(entry["api_key"])
            safe["api_key"] = ""
            return safe

    def delete_connector(self, connector_id: str) -> bool:
        with self._lock:
            before = len(self._connectors)
            self._connectors = [c for c in self._connectors if c["id"] != connector_id]
            if len(self._connectors) != before:
                self._save()
                return True
            return False

    def get_connector(self, connector_id: str) -> dict[str, Any] | None:
        with self._lock:
            return next((dict(c) for c in self._connectors if c["id"] == connector_id), None)

    def query_connector(
        self,
        connector_id: str,
        messages: list[dict[str, str]],
        internet_cfg: dict[str, Any],
        guardrails_cfg: dict[str, Any],
        temperature: float = 0.65,
        max_tokens: int = 800,
    ) -> dict[str, Any]:
        conn = self.get_connector(connector_id)
        if not conn:
            raise ValueError(f"Unknown LLM connector: {connector_id}")

        if not _is_local_url(conn["base_url"]) and not internet_cfg.get("enabled", False):
            raise InternetDisabledError(
                f"Cannot reach remote LLM '{conn['name']}' while Offline Mode is active. "
                "Enable Internet Access in Settings or use a local/LAN LLM."
            )

        # Sanitize outbound messages through guardrail privacy filter
        safe_msgs = []
        for m in messages:
            clean, _ = self.guardrails.sanitize_for_external(m.get("content", ""), guardrails_cfg)
            safe_msgs.append({"role": m.get("role", "user"), "content": clean})

        provider = conn["provider"]
        base_url = conn["base_url"]
        api_key = conn.get("api_key", "")
        model = conn["model"]

        if provider in ("openai_compat", "jellm_peer", "ollama"):
            endpoint = f"{base_url}/v1/chat/completions" if not base_url.endswith("/chat/completions") else base_url
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body = json.dumps(
                {
                    "model": model,
                    "messages": safe_msgs,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False,
                }
            ).encode("utf-8")
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            open_fn = _LOCAL_OPENER.open if _is_local_url(endpoint) else urllib.request.urlopen
            with open_fn(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            return {"connector_id": connector_id, "name": conn["name"], "model": model, "content": content}

        if provider == "anthropic":
            endpoint = f"{base_url}/v1/messages" if not base_url.endswith("/messages") else base_url
            sys_prompt = "\n".join(m["content"] for m in safe_msgs if m["role"] == "system")
            chat_msgs = [m for m in safe_msgs if m["role"] != "system"]
            headers = {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            }
            payload: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": chat_msgs,
            }
            if sys_prompt:
                payload["system"] = sys_prompt
            req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            open_fn = _LOCAL_OPENER.open if _is_local_url(endpoint) else urllib.request.urlopen
            with open_fn(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            return {"connector_id": connector_id, "name": conn["name"], "model": model, "content": content}

        if provider == "gemini":
            endpoint = f"{base_url}/v1beta/models/{model}:generateContent?key={urllib.parse.quote(api_key)}"
            contents = [
                {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in safe_msgs
                if m["role"] != "system"
            ]
            req = urllib.request.Request(
                endpoint,
                data=json.dumps({"contents": contents}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            open_fn = _LOCAL_OPENER.open if _is_local_url(endpoint) else urllib.request.urlopen
            with open_fn(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = data["candidates"][0]["content"]["parts"]
            content = "".join(p.get("text", "") for p in parts)
            return {"connector_id": connector_id, "name": conn["name"], "model": model, "content": content}

        raise ValueError(f"Unsupported provider: {provider}")
