"""Live Runtime Tool Executors for jelSI Connect Services & Feeds.

Bridges the user's enabled Connect integrations (config['connectors']) directly into
LocalToolRegistry so jelSI's agent loop can genuinely fetch live news/data feeds,
search local Obsidian vaults, read Gmail/IMAP, query GitHub/Notion/Drive/Outlook,
check CISA KEV / MISP / jelSOAR, and post Slack/Teams notifications.
"""
from __future__ import annotations

import email
import imaplib
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .connectors import CONNECTOR_CATALOG

_UA = "jelSI-Agent/1.3.0 (+https://jelsoar.com)"

# Verified public zero-key RSS/Atom feed URLs for prestaged news connectors
_NEWS_FEED_URLS: dict[str, list[str]] = {
    "news_reuters": ["https://feeds.reuters.com/reuters/topNews", "https://news.google.com/rss/search?q=source:Reuters&hl=en-US&gl=US&ceid=US:en"],
    "news_ap": ["https://news.google.com/rss/search?q=source:Associated+Press&hl=en-US&gl=US&ceid=US:en"],
    "news_bbc": ["https://feeds.bbci.co.uk/news/world/rss.xml"],
    "news_npr": ["https://feeds.npr.org/1001/rss.xml"],
    "news_tech_ars": ["https://feeds.arstechnica.com/arstechnica/index", "https://www.wired.com/feed/rss"],
    "news_markets_ft": ["https://feeds.content.dowjones.io/public/rss/mw_topstories"],
    "news_cyber_infosec": ["https://www.bleepingcomputer.com/feed/", "https://feeds.feedburner.com/TheHackersNews"],
}

_CONNECT_INTENT_RE = re.compile(
    r"\b(gmail|email|inbox|outlook|office\s*365|google\s+drive|onedrive|google\s+calendar|calendar|"
    r"notion|obsidian|vault|reuters|ap\s+news|bbc|npr|hacker\s+news|ars\s+technica|marketwatch|"
    r"bleepingcomputer|the\s+hacker\s+news|rss|headlines?|latest\s+news|cisa\s+kev|kev\s+catalog|"
    r"world\s+bank|sec\s+edgar|10-k|10-q|usgs|earthquake|arxiv|pubmed|misp|jelsoar|slack|teams|"
    r"github\s+(?:issue|repo|pr|pull\s+request)|webhook)\b",
    re.IGNORECASE,
)


def get_active_connectors(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return map of currently enabled/connected Connect entries with raw config values."""
    saved = cfg.get("connectors") if isinstance(cfg.get("connectors"), dict) else {}
    active: dict[str, dict[str, Any]] = {}
    for meta in CONNECTOR_CATALOG:
        cid = meta["id"]
        st = saved.get(cid) if isinstance(saved.get(cid), dict) else None
        is_zero = bool(meta.get("zero_key"))
        if st is not None:
            enabled = bool(st.get("enabled", False))
            connected = bool(st.get("connected", enabled if is_zero else False))
            raw_cfg = st.get("config") if isinstance(st.get("config"), dict) else {}
        else:
            enabled = bool(meta.get("default_enabled", False))
            connected = enabled if is_zero else False
            raw_cfg = {}
        if enabled and connected:
            active[cid] = {"meta": meta, "config": raw_cfg}
    return active


def prompt_matches_active_connector(prompt: str, active_connectors: dict[str, dict[str, Any]], internet_enabled: bool) -> bool:
    """Fast <0.2ms check whether prompt targets a currently enabled Connect service."""
    if not active_connectors or not _CONNECT_INTENT_RE.search(prompt or ""):
        return False
    p = (prompt or "").lower()
    if "obsidian" in active_connectors and ("obsidian" in p or "vault" in p):
        return True
    if not internet_enabled:
        return False
    return True


def build_connect_tool_specs(cfg: dict[str, Any]) -> list[str]:
    """Return concise tool specification lines for every currently enabled Connect tool."""
    active = get_active_connectors(cfg)
    inet_on = bool((cfg.get("internet") or {}).get("enabled", False))
    lines: list[str] = []

    if "obsidian" in active:
        lines.append('- `connect_obsidian_search` {"query": "..."}: Searches local Markdown notes inside the connected Obsidian vault (100% offline).')

    if not inet_on:
        return lines

    news_ids = [cid for cid in active if cid.startswith("news_")]
    if news_ids:
        lines.append(f'- `connect_news_feed` {{"source": "{"|".join(news_ids[:6])}", "query": "optional keyword", "limit": 6}}: Fetches live headlines & URLs from enabled Connect news feeds ({", ".join(news_ids)}).')
    if "cisa_kev" in active:
        lines.append('- `connect_cisa_kev` {"query": "vendor or CVE", "limit": 8}: Searches CISA\'s live Known Exploited Vulnerabilities (KEV) catalog.')
    if "data_world_bank" in active:
        lines.append('- `connect_world_bank` {"country": "USA", "indicator": "NY.GDP.MKTP.CD", "years": 5}: Fetches official World Bank macroeconomic indicators.')
    if "data_sec_edgar" in active:
        lines.append('- `connect_sec_edgar` {"query": "AAPL or Apple", "limit": 5}: Looks up recent SEC EDGAR 10-K/10-Q/8-K corporate filings.')
    if "data_usgs_hazards" in active:
        lines.append('- `connect_usgs_earthquakes` {"min_magnitude": 4.5, "limit": 8}: Fetches live USGS global earthquake telemetry.')
    if "arxiv_pubmed" in active:
        lines.append('- `connect_arxiv_search` {"query": "topic", "limit": 5}: Searches live arXiv scientific preprints & abstracts.')
    if "gmail" in active or "imap_smtp" in active:
        lines.append('- `connect_email_search` {"query": "subject or sender", "limit": 5}: Searches recent emails from connected Gmail/IMAP account (read-only).')
    if "github" in active:
        lines.append('- `connect_github_search` {"repo": "owner/repo", "kind": "issues|pulls|repos", "query": "..."}: Queries GitHub repositories, issues, or pull requests.')
    if "notion" in active:
        lines.append('- `connect_notion_search` {"query": "..."}: Searches pages and databases in the connected Notion workspace.')
    if "slack" in active:
        lines.append('- `connect_slack_notify` {"text": "..."}: Posts a message to the connected Slack channel/webhook.')
    if "ms_teams" in active:
        lines.append('- `connect_teams_notify` {"text": "..."}: Posts a message to the connected Microsoft Teams webhook.')
    if "jelsoar_bridge" in active:
        lines.append('- `connect_jelsoar_query` {"endpoint": "/api/incidents", "query": "optional"}: Queries the connected jelSOAR instance for cases, alerts, or IOC enrichment.')
    if "misp_taxii" in active:
        lines.append('- `connect_misp_ioc` {"indicator": "IP, domain, hash, or CVE"}: Searches the connected MISP / STIX-TAXII server for threat intelligence matches.')
    if "custom_mcp_webhook" in active:
        lines.append('- `connect_custom_rest` {"method": "GET|POST", "path": "", "payload": {}}: Calls the configured custom REST/webhook endpoint.')
    return lines


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: float = 10.0) -> Any:
    hdrs = {"User-Agent": _UA, **(headers or {})}
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 10.0) -> Any:
    hdrs = {"User-Agent": _UA, "Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except Exception:
            return {"status": resp.status, "body": raw[:600]}


def _fetch_rss_items(url: str, query: str = "", limit: int = 6) -> list[dict[str, str]]:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=10) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    q_low = (query or "").strip().lower()
    items: list[dict[str, str]] = []
    # Support both RSS <item> and Atom <entry>
    nodes = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
    for node in nodes:
        title = (node.findtext("title") or node.findtext("{http://www.w3.org/2005/Atom}title") or "").strip()
        link = (node.findtext("link") or "").strip()
        if not link:
            lk_el = node.find("{http://www.w3.org/2005/Atom}link")
            if lk_el is not None:
                link = str(lk_el.attrib.get("href") or "").strip()
        pub = (node.findtext("pubDate") or node.findtext("{http://www.w3.org/2005/Atom}updated") or "").strip()
        if not title:
            continue
        if q_low and q_low not in title.lower():
            continue
        items.append({"title": title, "link": link, "published": pub})
        if len(items) >= limit:
            break
    return items


def execute_connect_tool(name: str, args: dict[str, Any], cfg: dict[str, Any]) -> str | None:
    """Execute a `connect_*` tool if handled here; returns None if `name` is not a Connect tool."""
    if not name.startswith("connect_"):
        return None
    active = get_active_connectors(cfg)
    inet_on = bool((cfg.get("internet") or {}).get("enabled", False))

    try:
        # 1. Local Offline Obsidian Vault Search
        if name == "connect_obsidian_search":
            if "obsidian" not in active:
                return "Error: Obsidian Local Vault is not connected in Connect."
            vpath = Path(str(active["obsidian"]["config"].get("vault_path") or "")).expanduser().resolve()
            if not vpath.exists() or not vpath.is_dir():
                return f"Error: Obsidian vault folder not found: {vpath}"
            q = str(args.get("query") or "").strip().lower()
            hits: list[str] = []
            for fp in sorted(vpath.rglob("*.md"))[:400]:
                try:
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if not q or q in txt.lower() or q in fp.name.lower():
                    rel = fp.relative_to(vpath)
                    idx = txt.lower().find(q) if q else 0
                    snippet = txt[max(0, idx - 80) : max(0, idx) + 260].replace("\n", " ").strip()
                    hits.append(f"- [{rel}] {snippet}")
                    if len(hits) >= 6:
                        break
            return "\n".join(hits) if hits else f"No matching Markdown notes found in Obsidian vault for '{q}'."

        if not inet_on:
            return "Error: Online Mode is OFF. Enable Online Mode to call external Connect services."

        # 2. Live News Feeds (Hacker News + RSS/Atom)
        if name == "connect_news_feed":
            src = str(args.get("source") or "").strip().lower()
            q = str(args.get("query") or "").strip()
            limit = max(1, min(10, int(args.get("limit", 6))))
            enabled_news = [cid for cid in active if cid.startswith("news_")]
            if not enabled_news:
                return "Error: No News Feeds are enabled in Connect."
            if not src or src not in active:
                src = enabled_news[0]

            if src == "news_hackernews":
                ids = _http_get_json("https://hacker-news.firebaseio.com/v0/topstories.json")[:20]
                out: list[str] = []
                for sid in ids:
                    it = _http_get_json(f"https://hacker-news.firebaseio.com/v0/item/{sid}.json", timeout=5)
                    title = str((it or {}).get("title") or "")
                    url = str((it or {}).get("url") or f"https://news.ycombinator.com/item?id={sid}")
                    if q and q.lower() not in title.lower():
                        continue
                    out.append(f"- {title} ({url})")
                    if len(out) >= limit:
                        break
                return f"[Hacker News Top Stories]\n" + ("\n".join(out) or "No matching HN stories.")

            urls: list[str] = []
            if src == "news_rss":
                raw_u = str(active[src]["config"].get("feed_urls") or "")
                urls = [u.strip() for u in raw_u.split(",") if u.strip().startswith("http")]
            if not urls:
                urls = _NEWS_FEED_URLS.get(src, _NEWS_FEED_URLS["news_bbc"])

            for u in urls:
                try:
                    items = _fetch_rss_items(u, query=q, limit=limit)
                    if items:
                        lines = [f"- {it['title']} ({it['link']}) [{it['published']}]" for it in items]
                        return f"[{src} live headlines]\n" + "\n".join(lines)
                except Exception:
                    continue
            return f"No live headlines retrieved from {src}."

        # 3. CISA KEV Catalog
        if name == "connect_cisa_kev":
            if "cisa_kev" not in active:
                return "Error: CISA KEV Threat Catalog is not enabled in Connect."
            q = str(args.get("query") or "").strip().lower()
            limit = max(1, min(12, int(args.get("limit", 8))))
            data = _http_get_json("https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json", timeout=12)
            vulns = data.get("vulnerabilities") or []
            matched = []
            for v in reversed(vulns):
                blob = f"{v.get('cveID','')} {v.get('vendorProject','')} {v.get('product','')} {v.get('vulnerabilityName','')}".lower()
                if not q or q in blob:
                    matched.append(
                        f"- {v.get('cveID')} | {v.get('vendorProject')} {v.get('product')} | Added: {v.get('dateAdded')} | Due: {v.get('dueDate')} | {v.get('vulnerabilityName')}"
                    )
                    if len(matched) >= limit:
                        break
            return f"[CISA KEV Live Catalog — {len(vulns)} total]\n" + ("\n".join(matched) or "No matching KEV entries.")

        # 4. World Bank Open Data
        if name == "connect_world_bank":
            if "data_world_bank" not in active:
                return "Error: World Bank Open Data is not enabled in Connect."
            country = re.sub(r"[^A-Za-z0-9;]", "", str(args.get("country") or "USA")) or "USA"
            ind = re.sub(r"[^A-Za-z0-9._-]", "", str(args.get("indicator") or "NY.GDP.MKTP.CD")) or "NY.GDP.MKTP.CD"
            years = max(1, min(15, int(args.get("years", 5))))
            data = _http_get_json(f"https://api.worldbank.org/v2/country/{country}/indicator/{ind}?format=json&per_page={years}")
            rows = data[1] if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list) else []
            out = [f"- {r.get('date')}: {r.get('value')} ({(r.get('indicator') or {}).get('value','')})" for r in rows if r.get("value") is not None]
            return f"[World Bank {country} / {ind}]\n" + ("\n".join(out) or "No data returned.")

        # 5. SEC EDGAR Filings
        if name == "connect_sec_edgar":
            if "data_sec_edgar" not in active:
                return "Error: SEC EDGAR is not enabled in Connect."
            q = str(args.get("query") or "").strip()
            limit = max(1, min(8, int(args.get("limit", 5))))
            email_ua = str(active["data_sec_edgar"]["config"].get("user_agent_email") or "support@jelsoar.com")
            url = f"https://efts.sec.gov/LATEST/search-index?q={urllib.parse.quote(q)}&forms=10-K,10-Q,8-K"
            data = _http_get_json(url, headers={"User-Agent": f"jelSI-Connect/1.3 ({email_ua})"})
            hits = (data.get("hits") or {}).get("hits") or []
            out = []
            for h in hits[:limit]:
                src = h.get("_source") or {}
                out.append(f"- {src.get('form','')} | {src.get('display_names',[''])[0]} | Filed: {src.get('file_date','')}")
            return f"[SEC EDGAR Filings for '{q}']\n" + ("\n".join(out) or "No matching SEC filings found.")

        # 6. USGS Earthquakes
        if name == "connect_usgs_earthquakes":
            if "data_usgs_hazards" not in active:
                return "Error: USGS Earthquakes feed is not enabled in Connect."
            min_mag = float(args.get("min_magnitude", 4.5))
            limit = max(1, min(12, int(args.get("limit", 8))))
            feed = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson" if min_mag < 4.5 else "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_day.geojson"
            data = _http_get_json(feed)
            out = []
            for f in (data.get("features") or []):
                p = f.get("properties") or {}
                mag = float(p.get("mag") or 0)
                if mag >= min_mag:
                    out.append(f"- M{mag:.1f} | {p.get('place')} | {p.get('url')}")
                    if len(out) >= limit:
                        break
            return f"[USGS Live Earthquakes >= M{min_mag}]\n" + ("\n".join(out) or "No recent earthquakes matching threshold.")

        # 7. arXiv Scientific Papers
        if name == "connect_arxiv_search":
            if "arxiv_pubmed" not in active:
                return "Error: Scientific Papers (arXiv & PubMed) is not enabled in Connect."
            q = str(args.get("query") or "").strip()
            limit = max(1, min(8, int(args.get("limit", 5))))
            url = f"https://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote(q)}&start=0&max_results={limit}"
            items = _fetch_rss_items(url, limit=limit)
            return f"[arXiv Papers for '{q}']\n" + ("\n".join(f"- {it['title']} ({it['link']})" for it in items) or "No papers found.")

        # 8. Gmail / IMAP Read-Only Search
        if name == "connect_email_search":
            q = str(args.get("query") or "").strip()
            limit = max(1, min(8, int(args.get("limit", 5))))
            if "gmail" in active:
                host, port = "imap.gmail.com", 993
                user = str(active["gmail"]["config"].get("account_email") or "")
                pwd = str(active["gmail"]["config"].get("app_password") or "")
            elif "imap_smtp" in active:
                hp = str(active["imap_smtp"]["config"].get("imap_host") or "")
                host, port = (hp.split(":")[0], int(hp.split(":")[1])) if ":" in hp else (hp, 993)
                user = str(active["imap_smtp"]["config"].get("username") or "")
                pwd = str(active["imap_smtp"]["config"].get("password") or "")
            else:
                return "Error: Gmail or IMAP Mail is not connected in Connect."
            with imaplib.IMAP4_SSL(host, port, timeout=10) as M:
                M.login(user, pwd)
                M.select("INBOX", readonly=True)
                crit = f'(TEXT "{q}")' if q else "ALL"
                _typ, data = M.search(None, crit)
                ids = (data[0].split() if data and data[0] else [])[-limit:]
                out = []
                for eid in reversed(ids):
                    _t, msg_data = M.fetch(eid, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
                    raw_h = msg_data[0][1] if msg_data and isinstance(msg_data[0], tuple) else b""
                    msg = email.message_from_bytes(raw_h)
                    out.append(f"- From: {msg.get('From','')} | Subject: {msg.get('Subject','')} | Date: {msg.get('Date','')}")
                return f"[Inbox Search '{q or 'recent'}']\n" + ("\n".join(out) or "No matching emails found.")

        # 9. GitHub REST API
        if name == "connect_github_search":
            if "github" not in active:
                return "Error: GitHub is not connected in Connect."
            tok = str(active["github"]["config"].get("token") or "")
            repo = str(args.get("repo") or "").strip()
            kind = str(args.get("kind") or "issues").strip().lower()
            q = str(args.get("query") or "").strip()
            hdrs = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"} if tok else {"Accept": "application/vnd.github+json"}
            if repo and kind in ("issues", "pulls"):
                data = _http_get_json(f"https://api.github.com/repos/{repo}/{kind}?per_page=8", headers=hdrs)
                out = [f"- #{x.get('number')} [{x.get('state')}] {x.get('title')} ({x.get('html_url')})" for x in (data if isinstance(data, list) else [])]
                return f"[GitHub {repo} {kind}]\n" + ("\n".join(out) or "None found.")
            data = _http_get_json(f"https://api.github.com/search/repositories?q={urllib.parse.quote(q or repo)}&per_page=6", headers=hdrs)
            out = [f"- {x.get('full_name')} (★{x.get('stargazers_count',0)}) — {str(x.get('description') or '')[:120]}" for x in (data.get("items") or [])]
            return f"[GitHub Search '{q or repo}']\n" + ("\n".join(out) or "No repositories found.")

        # 10. Notion Search
        if name == "connect_notion_search":
            if "notion" not in active:
                return "Error: Notion is not connected in Connect."
            key = str(active["notion"]["config"].get("api_key") or "")
            q = str(args.get("query") or "").strip()
            data = _http_post_json(
                "https://api.notion.com/v1/search",
                {"query": q, "page_size": 8},
                headers={"Authorization": f"Bearer {key}", "Notion-Version": "2022-06-28"},
            )
            out = [f"- [{r.get('object')}] {r.get('id')} ({r.get('url','')})" for r in (data.get("results") or [])]
            return f"[Notion Search '{q}']\n" + ("\n".join(out) or "No matching Notion pages.")

        # 11. Slack & Microsoft Teams Notifications
        if name == "connect_slack_notify":
            if "slack" not in active:
                return "Error: Slack is not connected in Connect."
            target = str(active["slack"]["config"].get("bot_or_webhook") or "")
            text = str(args.get("text") or "").strip()
            if target.startswith("https://"):
                res = _http_post_json(target, {"text": text})
                return f"Slack notification sent: {res}"
            ch = str(args.get("channel") or active["slack"]["config"].get("default_channel") or "#general")
            res = _http_post_json("https://slack.com/api/chat.postMessage", {"channel": ch, "text": text}, headers={"Authorization": f"Bearer {target}"})
            return f"Slack API response: {json.dumps(res)[:300]}"

        if name == "connect_teams_notify":
            if "ms_teams" not in active:
                return "Error: Microsoft Teams is not connected in Connect."
            url = str(active["ms_teams"]["config"].get("webhook_url") or "")
            text = str(args.get("text") or "").strip()
            res = _http_post_json(url, {"text": text})
            return f"Microsoft Teams notification sent: {res}"

        # 12. jelSOAR Bridge & MISP Threat Intel
        if name == "connect_jelsoar_query":
            if "jelsoar_bridge" not in active:
                return "Error: jelSOAR Bridge is not connected in Connect."
            base = str(active["jelsoar_bridge"]["config"].get("soar_url") or "").rstrip("/")
            key = str(active["jelsoar_bridge"]["config"].get("api_key") or "")
            ep = "/" + str(args.get("endpoint") or "/api/incidents").lstrip("/")
            data = _http_get_json(f"{base}{ep}", headers={"Authorization": f"Bearer {key}", "X-API-Key": key})
            return f"[jelSOAR {ep}]\n{json.dumps(data)[:2600]}"

        if name == "connect_misp_ioc":
            if "misp_taxii" not in active:
                return "Error: MISP / STIX-TAXII is not connected in Connect."
            base = str(active["misp_taxii"]["config"].get("endpoint_url") or "").rstrip("/")
            key = str(active["misp_taxii"]["config"].get("api_key") or "")
            ind = str(args.get("indicator") or "").strip()
            data = _http_post_json(
                f"{base}/attributes/restSearch",
                {"value": ind, "limit": 10},
                headers={"Authorization": key, "Accept": "application/json"},
            )
            return f"[MISP IOC Lookup '{ind}']\n{json.dumps(data)[:2600]}"

        # 13. Custom REST / Webhook
        if name == "connect_custom_rest":
            if "custom_mcp_webhook" not in active:
                return "Error: Custom MCP / REST endpoint is not connected in Connect."
            base = str(active["custom_mcp_webhook"]["config"].get("endpoint_url") or "").rstrip("/")
            auth = str(active["custom_mcp_webhook"]["config"].get("auth_header") or "").strip()
            path = str(args.get("path") or "").strip()
            url = f"{base}/{path.lstrip('/')}" if path else base
            hdrs = {"Authorization": auth} if auth else {}
            if str(args.get("method") or "GET").upper() == "POST":
                res = _http_post_json(url, args.get("payload") if isinstance(args.get("payload"), dict) else {}, headers=hdrs)
            else:
                res = _http_get_json(url, headers=hdrs)
            return f"[Custom REST {url}]\n{json.dumps(res)[:2400]}"

        return f"Unknown Connect tool: {name}"
    except Exception as exc:
        return f"Connect tool '{name}' error: {exc}"
