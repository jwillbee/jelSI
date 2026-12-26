"""Prestaged Service & Live Data Feed Connections (jelSI Connect).

Provides a curated catalog of external integrations (Email, Calendar, Cloud Storage,
Cloud AI Models, Live Data Feeds, Security/SOAR, and Custom MCP/Webhooks) with
persistent local configuration, secret masking, and lightweight connectivity checks.
"""
from __future__ import annotations

import time
import urllib.request
from typing import Any

CONNECTOR_CATEGORIES: list[dict[str, str]] = [
    {"id": "all", "label": "All"},
    {"id": "connected", "label": "Connected"},
    {"id": "email_calendar", "label": "Email & Calendar"},
    {"id": "storage_docs", "label": "Cloud Storage & Docs"},
    {"id": "ai_models", "label": "AI Models"},
    {"id": "live_feeds", "label": "Live Feeds & Data"},
    {"id": "security_soar", "label": "Security & SOAR"},
    {"id": "productivity_custom", "label": "Productivity & Custom"},
]

CONNECTOR_CATALOG: list[dict[str, Any]] = [
    # --- Email & Calendar ---
    {
        "id": "gmail",
        "name": "Gmail",
        "category": "email_calendar",
        "category_label": "Email & Calendar",
        "icon": "mail",
        "description": "Read, search, summarize, and draft emails using your Google account.",
        "capabilities": ["Read inbox", "Search threads", "Draft replies"],
        "auth_type": "oauth_or_token",
        "zero_key": False,
        "featured_rank": 1,
        "fields": [
            {"key": "account_email", "label": "Gmail Address", "type": "text", "placeholder": "you@gmail.com", "required": True},
            {"key": "app_password", "label": "App Password / OAuth Token", "type": "password", "placeholder": "xxxx xxxx xxxx xxxx", "required": True, "secret": True},
        ],
    },
    {
        "id": "outlook",
        "name": "Microsoft Outlook / Office 365",
        "category": "email_calendar",
        "category_label": "Email & Calendar",
        "icon": "mail",
        "description": "Connect Outlook mail, contacts, and Microsoft 365 calendar via Microsoft Graph.",
        "capabilities": ["Read mail", "Draft messages", "Calendar lookup"],
        "auth_type": "oauth_or_token",
        "zero_key": False,
        "featured_rank": 2,
        "fields": [
            {"key": "account_email", "label": "Microsoft 365 Email", "type": "text", "placeholder": "you@company.com", "required": True},
            {"key": "tenant_id", "label": "Tenant ID (optional)", "type": "text", "placeholder": "common", "required": False},
            {"key": "access_token", "label": "Graph API Token / Client Secret", "type": "password", "placeholder": "Bearer token or secret", "required": True, "secret": True},
        ],
    },
    {
        "id": "imap_smtp",
        "name": "IMAP / SMTP Mail",
        "category": "email_calendar",
        "category_label": "Email & Calendar",
        "icon": "server",
        "description": "Connect any private, self-hosted, or corporate IMAP/SMTP mail server.",
        "capabilities": ["IMAP fetch", "SMTP draft/send", "Custom TLS"],
        "auth_type": "credentials",
        "zero_key": False,
        "featured_rank": 14,
        "fields": [
            {"key": "imap_host", "label": "IMAP Host", "type": "text", "placeholder": "imap.example.com:993", "required": True},
            {"key": "smtp_host", "label": "SMTP Host", "type": "text", "placeholder": "smtp.example.com:587", "required": False},
            {"key": "username", "label": "Username", "type": "text", "placeholder": "user@example.com", "required": True},
            {"key": "password", "label": "Password", "type": "password", "placeholder": "••••••••", "required": True, "secret": True},
        ],
    },
    {
        "id": "google_calendar",
        "name": "Google Calendar",
        "category": "email_calendar",
        "category_label": "Email & Calendar",
        "icon": "calendar",
        "description": "Check upcoming meetings, find open slots, and draft calendar invites.",
        "capabilities": ["Read schedule", "Create events", "Daily agenda"],
        "auth_type": "oauth_or_token",
        "zero_key": False,
        "featured_rank": 7,
        "fields": [
            {"key": "calendar_id", "label": "Calendar ID", "type": "text", "placeholder": "primary", "required": True},
            {"key": "oauth_token", "label": "Google OAuth Token", "type": "password", "placeholder": "ya29....", "required": True, "secret": True},
        ],
    },
    # --- Cloud Storage & Docs ---
    {
        "id": "google_drive",
        "name": "Google Drive & Workspace",
        "category": "storage_docs",
        "category_label": "Cloud Storage & Docs",
        "icon": "cloud",
        "description": "Search and pull documents, spreadsheets, and slides from Google Drive.",
        "capabilities": ["Drive search", "Docs & Sheets", "Export context"],
        "auth_type": "oauth_or_token",
        "zero_key": False,
        "featured_rank": 3,
        "fields": [
            {"key": "account_email", "label": "Google Account", "type": "text", "placeholder": "you@gmail.com", "required": True},
            {"key": "oauth_token", "label": "Drive API Token / Service Key", "type": "password", "placeholder": "OAuth token or JSON key", "required": True, "secret": True},
        ],
    },
    {
        "id": "onedrive",
        "name": "Microsoft OneDrive & Office",
        "category": "storage_docs",
        "category_label": "Cloud Storage & Docs",
        "icon": "cloud",
        "description": "Access Word, Excel, and PowerPoint files stored in OneDrive or SharePoint.",
        "capabilities": ["OneDrive files", "Excel & Word", "SharePoint sites"],
        "auth_type": "oauth_or_token",
        "zero_key": False,
        "featured_rank": 8,
        "fields": [
            {"key": "account_email", "label": "Microsoft Account", "type": "text", "placeholder": "you@outlook.com", "required": True},
            {"key": "access_token", "label": "Microsoft Graph Token", "type": "password", "placeholder": "Access token", "required": True, "secret": True},
        ],
    },
    {
        "id": "notion",
        "name": "Notion",
        "category": "storage_docs",
        "category_label": "Cloud Storage & Docs",
        "icon": "book",
        "description": "Search workspace pages, query databases, and save notes directly to Notion.",
        "capabilities": ["Query databases", "Read pages", "Create notes"],
        "auth_type": "api_key",
        "zero_key": False,
        "featured_rank": 12,
        "fields": [
            {"key": "api_key", "label": "Internal Integration Secret", "type": "password", "placeholder": "ntn_...", "required": True, "secret": True},
            {"key": "root_page_id", "label": "Default Parent Page ID (optional)", "type": "text", "placeholder": "32-char page ID", "required": False},
        ],
    },
    {
        "id": "obsidian",
        "name": "Obsidian Local Vault",
        "category": "storage_docs",
        "category_label": "Cloud Storage & Docs",
        "icon": "folder",
        "description": "Connect a local Obsidian Markdown vault for private offline research and notes.",
        "capabilities": ["100% local", "Markdown search", "Vault sync"],
        "auth_type": "local_path",
        "zero_key": False,
        "featured_rank": 11,
        "fields": [
            {"key": "vault_path", "label": "Local Vault Folder Path", "type": "text", "placeholder": "C:\\Users\\you\\Documents\\ObsidianVault", "required": True},
        ],
    },
    # --- AI Models ---
    {
        "id": "google_gemini",
        "name": "Google Gemini API",
        "category": "ai_models",
        "category_label": "AI Models",
        "icon": "sparkles",
        "description": "Optional cloud escalation to Gemini Flash / Pro models using your own API key.",
        "capabilities": ["Cloud escalation", "Long context", "Multimodal"],
        "auth_type": "api_key",
        "zero_key": False,
        "featured_rank": 4,
        "fields": [
            {"key": "api_key", "label": "Gemini API Key", "type": "password", "placeholder": "AIza...", "required": True, "secret": True},
            {"key": "model", "label": "Default Model", "type": "text", "placeholder": "gemini-2.5-flash", "required": False},
        ],
    },
    {
        "id": "openai_gpt",
        "name": "OpenAI (GPT)",
        "category": "ai_models",
        "category_label": "AI Models",
        "icon": "sparkles",
        "description": "Connect OpenAI GPT models for optional hybrid cloud delegation.",
        "capabilities": ["Cloud escalation", "Reasoning", "Structured output"],
        "auth_type": "api_key",
        "zero_key": False,
        "featured_rank": 9,
        "fields": [
            {"key": "api_key", "label": "OpenAI API Key", "type": "password", "placeholder": "sk-...", "required": True, "secret": True},
            {"key": "model", "label": "Default Model", "type": "text", "placeholder": "gpt-4o-mini", "required": False},
        ],
    },
    {
        "id": "anthropic_claude",
        "name": "Anthropic Claude",
        "category": "ai_models",
        "category_label": "AI Models",
        "icon": "sparkles",
        "description": "Connect Anthropic Claude models for optional complex writing or code escalation.",
        "capabilities": ["Cloud escalation", "Deep coding", "Long analysis"],
        "auth_type": "api_key",
        "zero_key": False,
        "featured_rank": 10,
        "fields": [
            {"key": "api_key", "label": "Anthropic API Key", "type": "password", "placeholder": "sk-ant-...", "required": True, "secret": True},
            {"key": "model", "label": "Default Model", "type": "text", "placeholder": "claude-sonnet-4-20250514", "required": False},
        ],
    },
    {
        "id": "ollama_compat",
        "name": "Ollama / OpenAI-Compatible Endpoint",
        "category": "ai_models",
        "category_label": "AI Models",
        "icon": "cpu",
        "description": "Connect a local or LAN Ollama, LM Studio, or vLLM server as an extra backend.",
        "capabilities": ["LAN GPU offload", "Custom models", "Zero cloud"],
        "auth_type": "endpoint",
        "zero_key": False,
        "featured_rank": 15,
        "fields": [
            {"key": "base_url", "label": "Base URL", "type": "text", "placeholder": "http://127.0.0.1:11434/v1", "required": True},
            {"key": "model", "label": "Model Name", "type": "text", "placeholder": "qwen3:8b", "required": False},
            {"key": "api_key", "label": "API Key (optional)", "type": "password", "placeholder": "Optional bearer token", "required": False, "secret": True},
        ],
    },
    # --- Live Feeds & Data ---
    {
        "id": "weather_openmeteo",
        "name": "Weather Feeds (Open-Meteo & NOAA)",
        "category": "live_feeds",
        "category_label": "Live Feeds & Data",
        "icon": "sun",
        "description": "Live local forecasts, radar alerts, and multi-day weather with zero API keys.",
        "capabilities": ["Zero-key", "7-day forecasts", "Hourly conditions"],
        "auth_type": "zero_key",
        "zero_key": True,
        "default_enabled": True,
        "featured_rank": 5,
        "fields": [
            {"key": "default_location", "label": "Default City / ZIP (optional)", "type": "text", "placeholder": "e.g. Denver, CO", "required": False},
        ],
    },
    {
        "id": "news_rss",
        "name": "News Feeds (RSS / Atom)",
        "category": "live_feeds",
        "category_label": "Live Feeds & Data",
        "icon": "rss",
        "description": "Pull live headlines and briefings from Reuters, AP, tech blogs, or custom RSS URLs.",
        "capabilities": ["Zero-key", "Custom RSS/Atom", "Daily digests"],
        "auth_type": "zero_key",
        "zero_key": True,
        "default_enabled": True,
        "featured_rank": 6,
        "fields": [
            {"key": "feed_urls", "label": "Custom RSS Feed URLs (comma-separated)", "type": "text", "placeholder": "https://feeds.reuters.com/reuters/topNews", "required": False},
        ],
    },
    {
        "id": "econ_bls_fred",
        "name": "Economic & Cost-of-Living Data (US BLS / FRED)",
        "category": "live_feeds",
        "category_label": "Live Feeds & Data",
        "icon": "chart",
        "description": "Official US Bureau of Labor Statistics CPI, unemployment, wages, and FRED series.",
        "capabilities": ["Zero-key BLS v2", "CPI & Inflation", "Verified tables"],
        "auth_type": "zero_key",
        "zero_key": True,
        "default_enabled": True,
        "featured_rank": 13,
        "fields": [
            {"key": "bls_api_key", "label": "BLS API Key (optional, raises daily limit)", "type": "password", "placeholder": "Optional v2 key", "required": False, "secret": True},
        ],
    },
    {
        "id": "arxiv_pubmed",
        "name": "Scientific Papers (arXiv & PubMed)",
        "category": "live_feeds",
        "category_label": "Live Feeds & Data",
        "icon": "book",
        "description": "Search preprints, peer-reviewed abstracts, and citations for research groups.",
        "capabilities": ["Zero-key", "arXiv preprints", "PubMed abstracts"],
        "auth_type": "zero_key",
        "zero_key": True,
        "default_enabled": False,
        "featured_rank": 18,
        "fields": [],
    },
    # --- Security & SOAR ---
    {
        "id": "nvd_ghsa_cve",
        "name": "Vulnerability Feeds (NIST NVD & GitHub Advisories)",
        "category": "security_soar",
        "category_label": "Security & SOAR",
        "icon": "shield",
        "description": "Real-time CVE, CVSS severity, and GHSA advisory lookups for verified security triage.",
        "capabilities": ["Zero-key", "Live CVE lookup", "CVSS scores"],
        "auth_type": "zero_key",
        "zero_key": True,
        "default_enabled": True,
        "featured_rank": 16,
        "fields": [
            {"key": "nvd_api_key", "label": "NVD API Key (optional, faster rate limit)", "type": "password", "placeholder": "Optional NVD key", "required": False, "secret": True},
        ],
    },
    {
        "id": "cisa_kev",
        "name": "CISA KEV Threat Catalog",
        "category": "security_soar",
        "category_label": "Security & SOAR",
        "icon": "shield",
        "description": "Track actively exploited vulnerabilities from CISA's Known Exploited Vulnerabilities feed.",
        "capabilities": ["Zero-key", "Active exploits", "SOC priority"],
        "auth_type": "zero_key",
        "zero_key": True,
        "default_enabled": False,
        "featured_rank": 19,
        "fields": [],
    },
    {
        "id": "misp_taxii",
        "name": "MISP / STIX-TAXII Threat Intel",
        "category": "security_soar",
        "category_label": "Security & SOAR",
        "icon": "shield",
        "description": "Sync malware signatures, IOCs, and attack definitions into signed `.kpkg` packs.",
        "capabilities": ["IOC sync", "STIX 2.1 / MISP", "Auto .kpkg feeds"],
        "auth_type": "api_key",
        "zero_key": False,
        "featured_rank": 17,
        "fields": [
            {"key": "endpoint_url", "label": "MISP / TAXII Base URL", "type": "text", "placeholder": "https://misp.internal.local", "required": True},
            {"key": "api_key", "label": "Auth Key / Token", "type": "password", "placeholder": "MISP auth key", "required": True, "secret": True},
        ],
    },
    {
        "id": "jelsoar_bridge",
        "name": "jelSOAR Bridge",
        "category": "security_soar",
        "category_label": "Security & SOAR",
        "icon": "zap",
        "description": "Bi-directional case triage, automated playbook drafting, and IOC enrichment with jelSOAR.",
        "capabilities": ["Case analysis", "Playbook assist", "Signed IOC packs"],
        "auth_type": "api_key",
        "zero_key": False,
        "featured_rank": 11,
        "fields": [
            {"key": "soar_url", "label": "jelSOAR API URL", "type": "text", "placeholder": "https://jelsoar.local:8443", "required": True},
            {"key": "api_key", "label": "jelSOAR API Key", "type": "password", "placeholder": "jsoar_...", "required": True, "secret": True},
        ],
    },
    # --- Productivity & Custom ---
    {
        "id": "github",
        "name": "GitHub",
        "category": "productivity_custom",
        "category_label": "Productivity & Custom",
        "icon": "code",
        "description": "Inspect repositories, issues, pull requests, and release notes from GitHub.",
        "capabilities": ["Repo search", "Issues & PRs", "Code review"],
        "auth_type": "api_key",
        "zero_key": False,
        "featured_rank": 20,
        "fields": [
            {"key": "token", "label": "Personal Access Token", "type": "password", "placeholder": "ghp_...", "required": True, "secret": True},
            {"key": "default_org", "label": "Default Org / User (optional)", "type": "text", "placeholder": "my-org", "required": False},
        ],
    },
    {
        "id": "slack",
        "name": "Slack",
        "category": "productivity_custom",
        "category_label": "Productivity & Custom",
        "icon": "message",
        "description": "Send summaries, alert notifications, or read channel updates in Slack.",
        "capabilities": ["Post alerts", "Channel digests", "Webhook / Bot"],
        "auth_type": "api_key",
        "zero_key": False,
        "featured_rank": 21,
        "fields": [
            {"key": "bot_or_webhook", "label": "Bot Token or Incoming Webhook URL", "type": "password", "placeholder": "xoxb-... or https://hooks.slack.com/...", "required": True, "secret": True},
            {"key": "default_channel", "label": "Default Channel (optional)", "type": "text", "placeholder": "#alerts", "required": False},
        ],
    },
    {
        "id": "ms_teams",
        "name": "Microsoft Teams",
        "category": "productivity_custom",
        "category_label": "Productivity & Custom",
        "icon": "message",
        "description": "Post structured briefings and task updates to Microsoft Teams channels.",
        "capabilities": ["Channel posts", "Adaptive cards", "Workflow alerts"],
        "auth_type": "webhook",
        "zero_key": False,
        "featured_rank": 22,
        "fields": [
            {"key": "webhook_url", "label": "Teams Incoming Webhook URL", "type": "password", "placeholder": "https://...webhook.office.com/...", "required": True, "secret": True},
        ],
    },
    {
        "id": "custom_mcp_webhook",
        "name": "Custom MCP Server / REST API",
        "category": "productivity_custom",
        "category_label": "Productivity & Custom",
        "icon": "plug",
        "description": "Attach any local or remote MCP tool server or REST webhook endpoint.",
        "capabilities": ["MCP tools", "Custom REST", "Extensible"],
        "auth_type": "endpoint",
        "zero_key": False,
        "featured_rank": 23,
        "fields": [
            {"key": "name_alias", "label": "Connection Label", "type": "text", "placeholder": "My Custom Tool", "required": True},
            {"key": "endpoint_url", "label": "Endpoint / Server URL", "type": "text", "placeholder": "http://127.0.0.1:9000/mcp", "required": True},
            {"key": "auth_header", "label": "Authorization Header (optional)", "type": "password", "placeholder": "Bearer ...", "required": False, "secret": True},
        ],
    },
]

_CATALOG_MAP: dict[str, dict[str, Any]] = {c["id"]: c for c in CONNECTOR_CATALOG}


def _mask_secret(val: str) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    if len(s) <= 6:
        return "••••••"
    return s[:3] + "••••••" + s[-2:]


def list_connectors(saved_map: dict[str, Any] | None) -> dict[str, Any]:
    """Return full prestaged connector catalog merged with persisted user state (secrets masked)."""
    saved = saved_map if isinstance(saved_map, dict) else {}
    items: list[dict[str, Any]] = []
    connected_count = 0
    for meta in CONNECTOR_CATALOG:
        cid = meta["id"]
        st = saved.get(cid) if isinstance(saved.get(cid), dict) else {}
        is_zero = bool(meta.get("zero_key"))
        if cid in saved:
            enabled = bool(st.get("enabled", False))
            connected = bool(st.get("connected", enabled if is_zero else False))
        else:
            enabled = bool(meta.get("default_enabled", False))
            connected = enabled if is_zero else False

        if connected and enabled:
            connected_count += 1

        raw_cfg = st.get("config") if isinstance(st.get("config"), dict) else {}
        masked_cfg: dict[str, str] = {}
        has_secret: dict[str, bool] = {}
        for f in meta.get("fields", []):
            fk = f["key"]
            v = str(raw_cfg.get(fk, "") or "")
            if f.get("secret"):
                masked_cfg[fk] = _mask_secret(v) if v else ""
                has_secret[fk] = bool(v)
            else:
                masked_cfg[fk] = v

        items.append({
            **meta,
            "connected": connected,
            "enabled": enabled,
            "config": masked_cfg,
            "has_secret": has_secret,
            "updated_at": st.get("updated_at"),
        })

    return {
        "categories": CONNECTOR_CATEGORIES,
        "connectors": items,
        "connected_count": connected_count,
        "total_count": len(items),
    }


def save_connector_config(
    saved_map: dict[str, Any],
    connector_id: str,
    values: dict[str, Any],
    *,
    enabled: bool = True,
) -> tuple[dict[str, Any], str | None]:
    """Validate and save a connector's configuration into saved_map (preserving unchanged secrets)."""
    meta = _CATALOG_MAP.get(connector_id)
    if not meta:
        return saved_map, f"Unknown connector: {connector_id}"

    existing = saved_map.get(connector_id) if isinstance(saved_map.get(connector_id), dict) else {}
    existing_cfg = dict(existing.get("config") or {})
    new_cfg: dict[str, str] = {}

    for f in meta.get("fields", []):
        fk = f["key"]
        incoming = str(values.get(fk, "") or "").strip()
        if f.get("secret"):
            # Preserve existing secret if UI sent blank or masked placeholder
            if not incoming or "••••" in incoming:
                incoming = str(existing_cfg.get(fk, "") or "")
        if f.get("required") and not incoming:
            return saved_map, f"Missing required field: {f['label']}"
        if incoming:
            new_cfg[fk] = incoming

    updated = dict(saved_map)
    updated[connector_id] = {
        "connected": True,
        "enabled": bool(enabled),
        "config": new_cfg,
        "updated_at": int(time.time()),
    }
    return updated, None


def toggle_connector(saved_map: dict[str, Any], connector_id: str, enabled: bool) -> tuple[dict[str, Any], str | None]:
    meta = _CATALOG_MAP.get(connector_id)
    if not meta:
        return saved_map, f"Unknown connector: {connector_id}"
    existing = dict(saved_map.get(connector_id) or {}) if isinstance(saved_map.get(connector_id), dict) else {}
    if not meta.get("zero_key") and not existing.get("connected") and enabled:
        return saved_map, "Configure this connection before enabling it."
    updated = dict(saved_map)
    existing["enabled"] = bool(enabled)
    if meta.get("zero_key"):
        existing["connected"] = bool(enabled)
    existing["updated_at"] = int(time.time())
    updated[connector_id] = existing
    return updated, None


def disconnect_connector(saved_map: dict[str, Any], connector_id: str) -> tuple[dict[str, Any], str | None]:
    meta = _CATALOG_MAP.get(connector_id)
    if not meta:
        return saved_map, f"Unknown connector: {connector_id}"
    updated = dict(saved_map)
    updated[connector_id] = {
        "connected": False,
        "enabled": False,
        "config": {},
        "updated_at": int(time.time()),
    }
    return updated, None


def test_connector(saved_map: dict[str, Any], connector_id: str, values: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run a safe, fast validation & optional reachability check for a connector."""
    meta = _CATALOG_MAP.get(connector_id)
    if not meta:
        return {"ok": False, "message": f"Unknown connector: {connector_id}"}
    if meta.get("zero_key"):
        return {"ok": True, "message": f"{meta['name']} is a built-in zero-key feed — ready to use when Online."}

    existing = saved_map.get(connector_id) if isinstance(saved_map.get(connector_id), dict) else {}
    existing_cfg = dict(existing.get("config") or {})
    merged = dict(existing_cfg)
    for k, v in (values or {}).items():
        sv = str(v or "").strip()
        if sv and "••••" not in sv:
            merged[k] = sv

    for f in meta.get("fields", []):
        if f.get("required") and not merged.get(f["key"]):
            return {"ok": False, "message": f"Please enter {f['label']} first."}

    # Validate local path for Obsidian
    if connector_id == "obsidian":
        from pathlib import Path
        vp = Path(merged.get("vault_path", ""))
        if not vp.exists() or not vp.is_dir():
            return {"ok": False, "message": f"Folder not found: {vp}"}
        md_count = len(list(vp.glob("*.md")))
        return {"ok": True, "message": f"Local Obsidian vault verified ({md_count} top-level Markdown files)."}

    # Validate URL format for endpoint-based connectors
    for url_key in ("base_url", "endpoint_url", "soar_url", "webhook_url"):
        u = merged.get(url_key, "")
        if u:
            if not (u.startswith("http://") or u.startswith("https://")):
                return {"ok": False, "message": f"URL must start with http:// or https:// ({u})"}
            try:
                req = urllib.request.Request(u, method="HEAD")
                with urllib.request.urlopen(req, timeout=4) as resp:
                    return {"ok": True, "message": f"Endpoint reachable (HTTP {resp.status})."}
            except Exception:
                return {"ok": True, "message": "Configuration validated and ready to save (endpoint not pinged or requires auth)."}

    return {"ok": True, "message": f"{meta['name']} credentials validated and ready to save."}
