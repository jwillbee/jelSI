"""jelMesh Cluster Protocol v1.1 — Consent-Based P2P Federation, Signed Node Cards,
Granular Per-Peer ACLs, Context Sanitization, & Async Offline Delegation Queue.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import platform
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from ..core.guardrails import GuardrailEngine
from ..core.web_gateway import InternetDisabledError
from ..kpkg.router import KpkgManager
from ..ml.grounding import GroundingStore
from ..paths import CLUSTER_DIR, ensure_directories
from .identity import NodeIdentity
from .llm_bridge import _is_local_url
from .pqc import (
    PQC_AVAILABLE,
    PQC_SUITE_NAME,
    ReplayGuard,
    generate_unlock_pin,
    pqc_tunnel_open,
    pqc_tunnel_seal,
    scrypt_aes256_open,
    scrypt_aes256_seal,
)

PROTOCOL_VERSION = "jellm-mesh/2.0"
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def detect_lan_ipv4() -> tuple[str, list[str]]:
    """Detect this device's active LAN IPv4 address(es) without sending any network packets."""
    candidates: list[str] = []
    for target in (("10.255.255.255", 1), ("192.168.1.1", 80), ("8.8.8.8", 80)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(target)
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in candidates:
                    candidates.append(ip)
        except OSError:
            pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in candidates:
                candidates.append(ip)
    except OSError:
        pass

    def _rank(ip: str) -> int:
        try:
            addr = ipaddress.IPv4Address(ip)
            if addr.is_private:
                return 0 if ip.startswith(("192.168.", "10.")) else 1
        except Exception:
            pass
        return 2

    candidates.sort(key=_rank)
    return (candidates[0] if candidates else ""), candidates


def _wan_ssl_context() -> ssl.SSLContext:
    """Build a macOS/Windows/Linux-safe TLS context using certifi CA roots when installed."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _find_tailscale_binary() -> str | None:
    """Locate Tailscale CLI across Windows, macOS App Store/Homebrew, and Linux."""
    hit = shutil.which("tailscale")
    if hit:
        return hit
    candidates = [
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        "/opt/homebrew/bin/tailscale",
        "/usr/local/bin/tailscale",
        r"C:\Program Files\Tailscale\tailscale.exe",
        r"C:\Program Files (x86)\Tailscale\tailscale.exe",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    return None


def _detect_overlay_cgnat_ips(existing_ips: list[str]) -> list[str]:
    """Return any Tailscale/ZeroTier CGNAT IPv4 addresses (100.64.0.0/10), including macOS utun* interfaces."""
    cgnat = ipaddress.IPv4Network("100.64.0.0/10")
    found: list[str] = []
    for ip in existing_ips:
        try:
            if ipaddress.IPv4Address(ip) in cgnat and ip not in found:
                found.append(ip)
        except Exception:
            continue
    if not found and platform.system() in ("Darwin", "Linux"):
        # On macOS, socket.getaddrinfo(hostname) typically omits utun* Tailscale interfaces; inspect ifconfig/ip directly
        for cmd in (["/sbin/ifconfig"], ["ifconfig"], ["ip", "-4", "addr"]):
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
                if proc.returncode == 0 and proc.stdout:
                    for m in re.findall(r"\binet\s+(\d{1,3}(?:\.\d{1,3}){3})\b", proc.stdout):
                        try:
                            if ipaddress.IPv4Address(m) in cgnat and m not in found:
                                found.append(m)
                        except Exception:
                            continue
                    if found:
                        break
            except Exception:
                continue
    return found


def _lookup_public_ipv4() -> str:
    """Resolve public IPv4 cleanly on macOS, Windows, and Linux (certifi SSL + native curl fallback on macOS/Linux)."""
    ctx = _wan_ssl_context()
    services = (
        "https://api4.ipify.org",
        "https://checkip.amazonaws.com",
        "https://icanhazip.com",
        "https://ifconfig.me/ip",
    )
    for svc in services:
        try:
            req = urllib.request.Request(svc, headers={"User-Agent": "jelSI-Mesh/2.0"})
            with urllib.request.urlopen(req, timeout=3.5, context=ctx) as resp:
                cand = resp.read(64).decode("utf-8", errors="ignore").strip()
            addr = ipaddress.ip_address(cand)
            if isinstance(addr, ipaddress.IPv4Address) and not addr.is_private and not addr.is_loopback:
                return str(addr)
        except Exception:
            continue

    # Native OS curl fallback (uses macOS Keychain / system CA store directly if Python OpenSSL lacks certs)
    curl_bin = shutil.which("curl") or ("/usr/bin/curl" if Path("/usr/bin/curl").is_file() else None)
    if curl_bin:
        for svc in ("https://api4.ipify.org", "https://checkip.amazonaws.com"):
            try:
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if platform.system() == "Windows" else 0
                proc = subprocess.run(
                    [curl_bin, "-4", "-fsSL", "--max-time", "4", svc],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    creationflags=creation_flags,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    cand = proc.stdout.strip().splitlines()[0].strip()
                    addr = ipaddress.ip_address(cand)
                    if isinstance(addr, ipaddress.IPv4Address) and not addr.is_private and not addr.is_loopback:
                        return str(addr)
            except Exception:
                continue
    return ""


def detect_wan_endpoint(
    port: int = 8420,
    *,
    internet_enabled: bool = False,
    allow_public_lookup: bool = False,
) -> dict[str, Any]:
    """Auto-locate this jelSI instance's best Beyond-LAN / WAN reachable endpoint.

    Priority order:
      1. Tailscale MagicDNS HTTPS / Tailscale CGNAT overlay IP (100.64.0.0/10) — zero port-forwarding!
      2. Active local tunnel (ngrok local inspection API) — zero port-forwarding!
      3. Public IPv4 via macOS/Windows-safe HTTPS echo (when Internet Access is ON or user explicitly clicks Auto-Detect).
      4. Local LAN IPv4 fallback (clearly flagged `is_wan=False`).
    """
    p_int = int(port or 8420)
    # 1. Check Tailscale local CLI across Windows / macOS App Store / Homebrew / Linux
    ts_bin = _find_tailscale_binary()
    if ts_bin:
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if platform.system() == "Windows" else 0
            proc = subprocess.run([ts_bin, "status", "--json"], capture_output=True, text=True, timeout=3, creationflags=creation_flags)
            if proc.returncode == 0 and proc.stdout.strip():
                ts_data = json.loads(proc.stdout)
                self_node = ts_data.get("Self") or {}
                dns_name = str(self_node.get("DNSName") or "").strip().rstrip(".")
                ts_ips = list(self_node.get("TailscaleIPs") or [])
                if dns_name:
                    return {
                        "endpoint": f"https://{dns_name}",
                        "mode": "tailscale_dns",
                        "is_wan": True,
                        "hint": f"Auto-detected Tailscale MagicDNS ({dns_name}) — encrypted mesh, zero port-forwarding needed.",
                    }
                if ts_ips:
                    return {
                        "endpoint": f"http://{ts_ips[0]}:{p_int}",
                        "mode": "tailscale_ip",
                        "is_wan": True,
                        "hint": f"Auto-detected Tailscale WireGuard IP ({ts_ips[0]}:{p_int}) — encrypted mesh overlay.",
                    }
        except Exception:
            pass

    # Check local interfaces (including macOS utun*) for Tailscale/ZeroTier CGNAT IPv4 (100.64.0.0/10)
    lan_ip, all_ips = detect_lan_ipv4()
    for ip in _detect_overlay_cgnat_ips(all_ips):
        return {
            "endpoint": f"http://{ip}:{p_int}",
            "mode": "overlay_vpn",
            "is_wan": True,
            "hint": f"Auto-detected private overlay mesh IP ({ip}:{p_int}).",
        }

    # 2. Check active local ngrok tunnel API on loopback (zero external traffic)
    try:
        with _LOCAL_OPENER.open("http://127.0.0.1:4040/api/tunnels", timeout=1.0) as resp:
            tdata = json.loads(resp.read().decode("utf-8"))
            for t in tdata.get("tunnels") or []:
                pub_u = str(t.get("public_url") or "").strip().rstrip("/")
                if pub_u.lower().startswith("https://"):
                    return {
                        "endpoint": pub_u,
                        "mode": "tunnel",
                        "is_wan": True,
                        "hint": f"Auto-detected active HTTPS tunnel ({pub_u}).",
                    }
    except Exception:
        pass

    # 3. Public IPv4 lookup when Internet Access is ON or user explicitly clicked Auto-Detect
    if internet_enabled or allow_public_lookup:
        pub_ip = _lookup_public_ipv4()
        if pub_ip:
            return {
                "endpoint": f"https://{pub_ip}:{p_int}",
                "mode": "public_ip",
                "is_wan": True,
                "public_ip": pub_ip,
                "lan_ip": lan_ip,
                "hint": f"Auto-detected public WAN IP ({pub_ip}). Requires port {p_int} TLS/forwarding on your router, or run Tailscale / Cloudflare Tunnel for zero-config HTTPS.",
            }

    # 4. LAN fallback (explicitly marked is_wan=False so UI never misleads the user!)
    return {
        "endpoint": f"http://{lan_ip or '127.0.0.1'}:{p_int}",
        "lan_endpoint": f"http://{lan_ip or '127.0.0.1'}:{p_int}",
        "mode": "lan_only",
        "is_wan": False,
        "hint": (
            "Could not reach a public IP lookup (offline or blocked) and no Tailscale/tunnel was found — "
            "connect to the internet, start Tailscale, or paste a custom HTTPS tunnel URL for WAN sharing."
            if (internet_enabled or allow_public_lookup)
            else "No Tailscale/tunnel detected and Internet Access is OFF. Click Auto-Detect to look up your public WAN IP, or start Tailscale."
        ),
    }


def encrypt_connection_bundle(bundle: dict[str, Any], passphrase: str = "") -> str:
    """Compress & encrypt ALL jelSI connection parameters with NIST PQC v2 (Scrypt + AES-256-GCM)."""
    raw = zlib.compress(json.dumps(bundle, separators=(",", ":")).encode("utf-8"), level=9)
    pw = (passphrase or "").strip()
    if pw:
        # v2p: Memory-hard Scrypt (N=32768, r=8, p=1) + AES-256-GCM (128-bit Grover-safe PQC secrecy)
        ct_blob = scrypt_aes256_seal(raw, pw, aad=b"jelsi-key-v2p")
        blob = base64.urlsafe_b64encode(ct_blob).decode("ascii").rstrip("=")
        return f"jelsi-key://v2p.{blob}"
    nonce = secrets.token_bytes(12)
    key = secrets.token_bytes(32)
    ct = AESGCM(key).encrypt(nonce, raw, b"jelsi-key-v2")
    blob = base64.urlsafe_b64encode(key + nonce + ct).decode("ascii").rstrip("=")
    return f"jelsi-key://v2.{blob}"


def decrypt_connection_key(token: str, passphrase: str = "") -> dict[str, Any]:
    """Decrypt a `jelsi-key://v2p|v2|v1p|v1` connection key back into the verified invite bundle."""
    raw = (token or "").strip()
    if not raw.lower().startswith("jelsi-key://"):
        raise ValueError("Not a jelsi-key:// encrypted connection key.")
    body = raw.split("://", 1)[1].strip()
    if "." not in body:
        raise ValueError("Malformed encrypted jelSI connection key.")
    ver, b64 = body.split(".", 1)
    pad = "=" * ((4 - len(b64) % 4) % 4)
    buf = base64.urlsafe_b64decode(b64 + pad)
    try:
        if ver == "v2p":
            pw = (passphrase or "").strip()
            if not pw:
                raise PermissionError("This NIST PQC connection key requires its Unlock PIN / passphrase to decrypt.")
            plain = scrypt_aes256_open(buf, pw, aad=b"jelsi-key-v2p")
        elif ver == "v2":
            key, nonce, ct = buf[:32], buf[32:44], buf[44:]
            plain = AESGCM(key).decrypt(nonce, ct, b"jelsi-key-v2")
        elif ver == "v1p":
            pw = (passphrase or "").strip()
            if not pw:
                raise PermissionError("This encrypted jelSI connection key requires a passphrase to unlock.")
            salt, nonce, ct = buf[:16], buf[16:28], buf[28:]
            kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=120_000)
            key = kdf.derive(pw.encode("utf-8"))
            plain = AESGCM(key).decrypt(nonce, ct, b"jelsi-key-v1p")
        elif ver == "v1":
            key, nonce, ct = buf[:32], buf[32:44], buf[44:]
            plain = AESGCM(key).decrypt(nonce, ct, b"jelsi-key-v1")
        else:
            raise ValueError(f"Unsupported connection key version: {ver}")
        return json.loads(zlib.decompress(plain).decode("utf-8"))
    except PermissionError:
        raise
    except Exception as exc:
        raise PermissionError("Failed to decrypt jelSI connection key (wrong Unlock PIN / passphrase or corrupted key).") from exc


class RateLimitExceededError(PermissionError):
    """Raised when a peer exceeds its configured per-hour compute/query rate limit."""


DEFAULT_PEER_ACL: dict[str, Any] = {
    "allow_delegation": False,
    "share_kpkgs": True,
    "allowed_kpkg_ids": [],
    "max_requests_per_hour": 20,
}


class MeshCluster:
    def __init__(
        self,
        identity: NodeIdentity,
        grounding: GroundingStore,
        guardrails: GuardrailEngine,
        kpkg_manager: KpkgManager | None = None,
        peers_path: Path = CLUSTER_DIR / "cluster_peers.json",
        queue_path: Path = CLUSTER_DIR / "delegation_queue.json",
    ) -> None:
        ensure_directories()
        self.identity = identity
        self.grounding = grounding
        self.guardrails = guardrails
        self.kpkg = kpkg_manager
        self.peers_path = peers_path
        self.queue_path = queue_path
        self._lock = threading.RLock()
        self._peers: dict[str, dict[str, Any]] = self._load_json(self.peers_path, {})
        self._auth_keys_path = self.peers_path.parent / "wan_invites.json"
        self._auth_keys: dict[str, dict[str, Any]] = self._load_json(self._auth_keys_path, {})
        self._queue: list[dict[str, Any]] = self._load_json(self.queue_path, [])
        self._rate_windows: dict[str, list[float]] = {}  # requester_id -> list of epoch timestamps
        self._pqc_replay = ReplayGuard(ttl_seconds=360, max_entries=8192)

    def _save_auth_keys(self) -> None:
        self._auth_keys_path.parent.mkdir(parents=True, exist_ok=True)
        self._auth_keys_path.write_text(json.dumps(self._auth_keys, indent=2), encoding="utf-8")

    def _load_json(self, path: Path, default: Any) -> Any:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return default

    def _save_peers(self) -> None:
        self.peers_path.parent.mkdir(parents=True, exist_ok=True)
        self.peers_path.write_text(json.dumps(self._peers, indent=2), encoding="utf-8")

    def _save_queue(self) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self.queue_path.write_text(json.dumps(self._queue[-200:], indent=2), encoding="utf-8")

    def _ensure_acl(self, peer: dict[str, Any]) -> dict[str, Any]:
        acl = dict(DEFAULT_PEER_ACL)
        acl.update(peer.get("acl") or {})
        # Any trusted peer defaults to collaboration enabled unless explicitly disabled via update_peer_acl
        if peer.get("trust") == "trusted" and not peer.get("_acl_explicit"):
            acl["allow_delegation"] = True
        peer["acl"] = acl
        nick = str(peer.get("nickname") or "").strip()
        peer["nickname"] = nick
        peer["display_name"] = nick or str(peer.get("node_name") or peer.get("node_id") or "")
        return peer

    def build_manifest(self, cfg: dict[str, Any], compute_profile: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build signed Node Card advertising capabilities, compute profile, schedule, and shareable mounted .kpkg packages."""
        cluster_cfg = cfg.get("cluster", {})
        shareable_tags = cluster_cfg.get("shareable_tags", ["public", "shared"])
        docs = self.grounding.list_documents()
        shareable_count = sum(1 for d in docs if d["enabled"] and d["tag"] in shareable_tags)
        mounted_kpkgs = self.kpkg.advertise_shareable_packages() if self.kpkg else []

        manifest = {
            "protocol": PROTOCOL_VERSION,
            "node_id": self.identity.node_id,
            "node_name": cluster_cfg.get("node_name", "jelSI-Local-Node"),
            "public_key_b64": self.identity.public_key_b64,
            "mldsa65_public_key_b64": self.identity.mldsa65_public_key_b64,
            "mlkem768_public_key_b64": self.identity.mlkem768_public_key_b64,
            "pqc_enabled": self.identity.pqc_enabled,
            "active_model": cfg.get("model", {}).get("active_gguf", ""),
            "availability_schedule": cluster_cfg.get("availability_schedule", "When Desktop Active"),
            "mounted_packages": mounted_kpkgs,
            "compute_profile": compute_profile or {},
            "capabilities": {
                "peer_queries": bool(cluster_cfg.get("allow_peer_queries", False)),
                "knowledge_share": bool(cluster_cfg.get("allow_knowledge_share", False)),
                "shareable_docs": shareable_count,
                "kpkg_count": len(mounted_kpkgs),
                "async_delegation": True,
                "collab_swarm": True,
                "pqc_hybrid": self.identity.pqc_enabled,
            },
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        canonical = json.dumps(manifest, sort_keys=True).encode("utf-8")
        manifest.update(self.identity.sign_hybrid(canonical))
        return manifest

    def list_peers(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(self._ensure_acl(p)) for p in self._peers.values()]

    def register_peer_local(
        self,
        endpoint: str,
        node_name: str = "",
        node_id: str = "",
        public_key_b64: str = "",
        trust: str = "pending",
        node_card: dict[str, Any] | None = None,
        nickname: str | None = None,
        mldsa65_public_key_b64: str = "",
        mlkem768_public_key_b64: str = "",
    ) -> dict[str, Any]:
        clean_ep = endpoint.strip().rstrip("/")
        pid = node_id.strip() or f"peer-{abs(hash(clean_ep)) % 10**8}"
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            prev = self._peers.get(pid, {})
            existing_acl = dict(DEFAULT_PEER_ACL)
            if pid in self._peers:
                existing_acl.update(prev.get("acl") or {})
            final_nick = prev.get("nickname", "") if nickname is None else str(nickname).strip()[:64]
            shared_name = node_name.strip() or prev.get("node_name") or clean_ep
            mldsa_pub = mldsa65_public_key_b64 or prev.get("mldsa65_public_key_b64", "")
            mlkem_pub = mlkem768_public_key_b64 or prev.get("mlkem768_public_key_b64", "")
            entry = {
                "node_id": pid,
                "node_name": shared_name,
                "nickname": final_nick,
                "display_name": final_nick or shared_name,
                "endpoint": clean_ep,
                "public_key_b64": public_key_b64 or prev.get("public_key_b64", ""),
                "mldsa65_public_key_b64": mldsa_pub,
                "mlkem768_public_key_b64": mlkem_pub,
                "pqc_verified": bool(mldsa_pub),
                "trust": trust,  # pending | trusted | blocked
                "is_local": _is_local_url(clean_ep),
                "acl": existing_acl,
                "node_card": node_card or (prev.get("node_card") or {}),
                "last_seen": now,
            }
            self._peers[pid] = entry
            self._save_peers()
            return dict(self._ensure_acl(entry))

    def set_peer_nickname(self, node_id: str, nickname: str) -> dict[str, Any]:
        """Set or clear a local display nickname for a peer (leaves their shared node_name intact)."""
        with self._lock:
            if node_id not in self._peers:
                raise ValueError(f"Unknown peer: {node_id}")
            self._peers[node_id]["nickname"] = str(nickname or "").strip()[:64]
            self._ensure_acl(self._peers[node_id])
            self._save_peers()
            return dict(self._peers[node_id])

    def set_peer_trust(self, node_id: str, trust: str) -> dict[str, Any]:
        if trust not in ("pending", "trusted", "blocked"):
            raise ValueError("trust must be pending, trusted, or blocked")
        with self._lock:
            if node_id not in self._peers:
                raise ValueError(f"Unknown peer: {node_id}")
            peer = self._ensure_acl(self._peers[node_id])
            peer["trust"] = trust
            # Explicitly trusting a peer enables collaborative task delegation by default
            # (can still be turned off individually via update_peer_acl)
            if trust == "trusted" and not peer.get("_acl_explicit"):
                peer["acl"]["allow_delegation"] = True
            elif trust != "trusted":
                peer["acl"]["allow_delegation"] = False
            self._save_peers()
            return dict(self._ensure_acl(peer))

    def update_peer_acl(
        self,
        node_id: str,
        allow_delegation: bool | None = None,
        share_kpkgs: bool | None = None,
        allowed_kpkg_ids: list[str] | None = None,
        max_requests_per_hour: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if node_id not in self._peers:
                raise ValueError(f"Unknown peer: {node_id}")
            peer = self._ensure_acl(self._peers[node_id])
            acl = peer["acl"]
            if allow_delegation is not None:
                acl["allow_delegation"] = bool(allow_delegation)
                peer["_acl_explicit"] = True
            if share_kpkgs is not None:
                acl["share_kpkgs"] = bool(share_kpkgs)
            if allowed_kpkg_ids is not None:
                acl["allowed_kpkg_ids"] = [str(x).strip() for x in allowed_kpkg_ids if str(x).strip()]
            if max_requests_per_hour is not None:
                acl["max_requests_per_hour"] = max(1, min(1000, int(max_requests_per_hour)))
            self._save_peers()
            return dict(peer)

    def create_remote_invite(
        self,
        public_endpoint: str,
        cfg: dict[str, Any],
        *,
        allow_delegation: bool = True,
        allow_knowledge_share: bool = True,
        allow_rpc_pool: bool = False,
        expires_hours: int = 72,
        label: str = "",
        passphrase: str = "",
    ) -> dict[str, Any]:
        """Generate an Ed25519-signed & AES-256-GCM encrypted jelSI connection key (auto-locating WAN/LAN address if blank)."""
        detected_wan: dict[str, Any] | None = None
        clean_ep = (public_endpoint or "").strip().rstrip("/")
        if not clean_ep:
            detected_wan = detect_wan_endpoint(
                port=int(cfg.get("app", {}).get("port", 8420)),
                internet_enabled=bool(cfg.get("internet", {}).get("enabled", False)),
            )
            clean_ep = str(detected_wan.get("endpoint") or "").strip().rstrip("/")
        if not clean_ep or not re.match(r"^https?://", clean_ep, re.IGNORECASE):
            raise ValueError("A valid reachable endpoint URL (https://... or http://...) is required.")
        is_local = _is_local_url(clean_ep)
        # Allow Tailscale CGNAT overlay (100.64.0.0/10) over WireGuard HTTP as well as HTTPS WAN endpoints
        is_overlay = False
        try:
            import urllib.parse as _up
            h_ip = (_up.urlparse(clean_ep).hostname or "")
            is_overlay = ipaddress.IPv4Address(h_ip) in ipaddress.IPv4Network("100.64.0.0/10")
        except Exception:
            is_overlay = False
        if not is_local and not is_overlay and not clean_ep.lower().startswith("https://"):
            raise ValueError("Beyond-LAN (WAN) endpoints must use HTTPS (e.g., https://my-jelsi.example.com or a TLS tunnel).")

        invite_id = f"inv-{secrets.token_hex(6)}"
        auth_key = f"jelsi_auth_{secrets.token_urlsafe(24)}"
        auth_hash = hashlib.sha256(auth_key.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(hours=max(1, min(720, int(expires_hours))))).isoformat()
        node_name = cfg.get("cluster", {}).get("node_name", "jelSI-Local-Node")

        scopes = {
            "allow_delegation": bool(allow_delegation),
            "allow_knowledge_share": bool(allow_knowledge_share),
            "allow_rpc_pool": bool(allow_rpc_pool),
        }
        payload = {
            "protocol": "jelsi-wan-invite/2.0-pqc" if self.identity.pqc_enabled else "jelsi-wan-invite/1.0",
            "invite_id": invite_id,
            "node_id": self.identity.node_id,
            "node_name": node_name,
            "endpoint": clean_ep,
            "public_key_b64": self.identity.public_key_b64,
            "mldsa65_public_key_b64": self.identity.mldsa65_public_key_b64,
            "mlkem768_public_key_b64": self.identity.mlkem768_public_key_b64,
            "is_wan": not is_local,
            "scopes": scopes,
            "created_at": now.isoformat(),
            "expires_at": expires_at,
            "label": (label or "")[:64],
        }
        canonical = json.dumps(payload, sort_keys=True).encode("utf-8")
        payload.update(self.identity.sign_hybrid(canonical))
        full_bundle = {**payload, "auth_key": auth_key}
        encoded = base64.urlsafe_b64encode(json.dumps(full_bundle, separators=(",", ":")).encode("utf-8")).decode("ascii")
        invite_token = f"jelsi-invite://{encoded}"
        # True NIST PQC secrecy: if no passphrase entered, auto-generate a high-entropy Unlock PIN so
        # NO AES key is ever embedded in plaintext inside the connection string!
        effective_pw = (passphrase or "").strip() or generate_unlock_pin()
        auto_pin = effective_pw if not (passphrase or "").strip() else ""
        encrypted_key = encrypt_connection_bundle(full_bundle, passphrase=effective_pw)

        with self._lock:
            self._auth_keys[invite_id] = {
                "invite_id": invite_id,
                "label": payload["label"] or clean_ep,
                "endpoint": clean_ep,
                "auth_hash": auth_hash,
                "auth_hint": auth_key[:14] + "..." + auth_key[-4:],
                "scopes": scopes,
                "created_at": now.isoformat(),
                "expires_at": expires_at,
                "revoked": False,
                "redeemed_by": [],
            }
            self._save_auth_keys()

        return {
            "invite_id": invite_id,
            "encrypted_key": encrypted_key,
            "unlock_pin": auto_pin,
            "passphrase_protected": True,
            "pqc_compliant": bool(self.identity.pqc_enabled),
            "pqc_suite": PQC_SUITE_NAME if self.identity.pqc_enabled else "Ed25519 + Scrypt + AES-256-GCM",
            "invite_token": invite_token,
            "auth_key": auth_key,
            "endpoint": clean_ep,
            "detected_wan": detected_wan,
            "is_wan": not is_local,
            "scopes": scopes,
            "expires_at": expires_at,
            "node_id": self.identity.node_id,
            "node_name": node_name,
        }

    def list_remote_invites(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for rec in self._auth_keys.values():
                item = dict(rec)
                item.pop("auth_hash", None)
                out.append(item)
            out.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            return out

    def revoke_remote_invite(self, invite_id: str) -> bool:
        with self._lock:
            if invite_id not in self._auth_keys:
                return False
            self._auth_keys[invite_id]["revoked"] = True
            self._save_auth_keys()
            return True

    def verify_remote_auth_key(self, auth_key: str) -> dict[str, Any] | None:
        if not auth_key or len(auth_key) < 12:
            return None
        cand_hash = hashlib.sha256(auth_key.strip().encode("utf-8")).hexdigest()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            for rec in self._auth_keys.values():
                if rec.get("revoked"):
                    continue
                if rec.get("expires_at") and rec["expires_at"] < now_iso:
                    continue
                if hmac.compare_digest(cand_hash, str(rec.get("auth_hash", ""))):
                    return dict(rec)
        return None

    @staticmethod
    def parse_remote_invite(invite_input: str, *, passphrase: str = "") -> dict[str, Any]:
        raw = (invite_input or "").strip()
        if not raw:
            raise ValueError("Connection key or invite token is required.")
        if raw.lower().startswith("jelsi-key://"):
            bundle = decrypt_connection_key(raw, passphrase=passphrase)
        elif raw.lower().startswith("jelsi-invite://"):
            b64 = raw.split("://", 1)[1].strip()
            pad = "=" * ((4 - len(b64) % 4) % 4)
            decoded = base64.urlsafe_b64decode(b64 + pad).decode("utf-8")
            bundle = json.loads(decoded)
        else:
            bundle = json.loads(raw)
        if not isinstance(bundle, dict) or not bundle.get("node_id") or not bundle.get("endpoint") or not bundle.get("public_key_b64"):
            raise ValueError("Invalid jelSI invite bundle: missing node_id, endpoint, or public_key_b64.")

        sig = str(bundle.get("signature_b64") or "")
        pqc_sig = str(bundle.get("pqc_signature_b64") or "")
        mldsa_pub = str(bundle.get("mldsa65_public_key_b64") or "")
        signed_part = {k: v for k, v in bundle.items() if k not in ("signature_b64", "pqc_signature_b64", "auth_key")}
        canonical = json.dumps(signed_part, sort_keys=True).encode("utf-8")
        if not NodeIdentity.verify_hybrid(
            str(bundle["public_key_b64"]),
            canonical,
            sig,
            mldsa65_public_key_b64=mldsa_pub,
            pqc_signature_b64=pqc_sig,
        ):
            raise PermissionError("Remote jelSI invite hybrid Ed25519 + NIST ML-DSA-65 signature verification failed!")
        exp = str(bundle.get("expires_at") or "")
        if exp and exp < datetime.now(timezone.utc).isoformat():
            raise PermissionError("Remote jelSI invite has expired. Request a fresh invite & authorization key.")
        return bundle

    def accept_remote_invite(
        self,
        invite_input: str,
        *,
        auth_key_override: str = "",
        nickname: str = "",
        passphrase: str = "",
        cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Decrypt, verify & register a remote (LAN or Beyond-LAN WAN) jelSI instance using its encrypted key or invite."""
        bundle = self.parse_remote_invite(invite_input, passphrase=passphrase)
        auth_key = (auth_key_override or str(bundle.get("auth_key") or "")).strip()
        if not auth_key:
            raise PermissionError("Authorization key is required to connect to a remote jelSI instance.")
        if str(bundle["node_id"]) == self.identity.node_id:
            raise ValueError("Cannot pair a jelSI node with itself.")

        clean_ep = str(bundle["endpoint"]).strip().rstrip("/")
        is_local = _is_local_url(clean_ep)
        if not is_local and not clean_ep.lower().startswith("https://"):
            raise PermissionError("Beyond-LAN peer endpoint must use HTTPS.")

        scopes = bundle.get("scopes") if isinstance(bundle.get("scopes"), dict) else {}
        peer = self.register_peer_local(
            endpoint=clean_ep,
            node_name=str(bundle.get("node_name") or clean_ep),
            node_id=str(bundle["node_id"]),
            public_key_b64=str(bundle["public_key_b64"]),
            mldsa65_public_key_b64=str(bundle.get("mldsa65_public_key_b64") or ""),
            mlkem768_public_key_b64=str(bundle.get("mlkem768_public_key_b64") or ""),
            trust="trusted",
            nickname=nickname or None,
        )
        self.update_peer_acl(
            peer["node_id"],
            allow_delegation=bool(scopes.get("allow_delegation", True)),
        )
        with self._lock:
            rec = self._peers[peer["node_id"]]
            rec["is_wan"] = not is_local
            rec["wan_auth_key_hint"] = auth_key[:12] + "..." + auth_key[-4:]
            rec["acl"]["allow_rpc_pool"] = bool(scopes.get("allow_rpc_pool", False))
            rec["acl"]["allow_knowledge_share"] = bool(scopes.get("allow_knowledge_share", True))
            self._save_peers()
            peer = dict(self._ensure_acl(rec))

        mutual_redeemed = False
        redeem_note = ""
        inet_enabled = bool((cfg or {}).get("internet", {}).get("enabled", False))
        if is_local or inet_enabled:
            try:
                my_name = (cfg or {}).get("cluster", {}).get("node_name", "jelSI-Local-Node")
                lan_ip, _ = detect_lan_ipv4()
                body_obj = {
                    "auth_key": auth_key,
                    "node_id": self.identity.node_id,
                    "node_name": my_name,
                    "public_key_b64": self.identity.public_key_b64,
                    "mldsa65_public_key_b64": self.identity.mldsa65_public_key_b64,
                    "mlkem768_public_key_b64": self.identity.mlkem768_public_key_b64,
                    "endpoint": f"http://{lan_ip or '127.0.0.1'}:{(cfg or {}).get('app', {}).get('port', 8420)}",
                    "ts": datetime.now(timezone.utc).isoformat(),
                }
                canon = json.dumps(body_obj, sort_keys=True).encode("utf-8")
                body_obj.update(self.identity.sign_hybrid(canon))
                req = urllib.request.Request(
                    f"{clean_ep}/api/v1/cluster/invite/redeem",
                    data=json.dumps(body_obj).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                opener = _LOCAL_OPENER if is_local else urllib.request.build_opener()
                with opener.open(req, timeout=6) as resp:
                    if resp.status == 200:
                        mutual_redeemed = True
            except Exception as exc:
                redeem_note = f"Registered locally; remote live handshake pending ({type(exc).__name__})."
        elif not is_local:
            redeem_note = "Registered as WAN peer! Turn ON Internet Access in Settings to connect beyond your LAN."

        return {
            "peer": peer,
            "is_wan": not is_local,
            "mutual_redeemed": mutual_redeemed,
            "note": redeem_note or "Verified Ed25519 signature & authorization key — remote peer paired!",
        }

    def handle_remote_invite_redeem(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Server endpoint: verify remote peer's authorization key + Ed25519 signature & trust them automatically."""
        auth_key = str(payload.get("auth_key") or "").strip()
        inv = self.verify_remote_auth_key(auth_key)
        if not inv:
            raise PermissionError("Invalid, expired, or revoked jelSI authorization key.")

        pub = str(payload.get("public_key_b64") or "").strip()
        mldsa_pub = str(payload.get("mldsa65_public_key_b64") or "").strip()
        mlkem_pub = str(payload.get("mlkem768_public_key_b64") or "").strip()
        sig = str(payload.get("signature_b64") or "").strip()
        pqc_sig = str(payload.get("pqc_signature_b64") or "").strip()
        signed_part = {k: v for k, v in payload.items() if k not in ("signature_b64", "pqc_signature_b64")}
        if not NodeIdentity.verify_hybrid(
            pub,
            json.dumps(signed_part, sort_keys=True).encode("utf-8"),
            sig,
            mldsa65_public_key_b64=mldsa_pub,
            pqc_signature_b64=pqc_sig,
        ):
            raise PermissionError("Invalid peer Hybrid Ed25519 + ML-DSA-65 signature during authorization key redemption.")

        pid = str(payload.get("node_id") or "").strip()
        pname = str(payload.get("node_name") or pid).strip()
        pep = str(payload.get("endpoint") or "").strip()
        scopes = inv.get("scopes") or {}
        peer = self.register_peer_local(
            endpoint=pep or f"https://{pid}.wan.jelsi",
            node_name=pname,
            node_id=pid,
            public_key_b64=pub,
            mldsa65_public_key_b64=mldsa_pub,
            mlkem768_public_key_b64=mlkem_pub,
            trust="trusted",
        )
        self.update_peer_acl(peer["node_id"], allow_delegation=bool(scopes.get("allow_delegation", True)))
        with self._lock:
            self._auth_keys[inv["invite_id"]].setdefault("redeemed_by", []).append(pid)
            self._save_auth_keys()
        return {"paired": True, "node_id": self.identity.node_id, "scopes": scopes}

    def refresh_peer_telemetry(
        self,
        node_id: str,
        *,
        node_name: str = "",
        node_card: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Update cached peer shared name & Node Card after a live liveness probe."""
        with self._lock:
            if node_id not in self._peers:
                return None
            p = self._peers[node_id]
            if node_name.strip():
                p["node_name"] = node_name.strip()
            if node_card:
                merged = dict(p.get("node_card") or {})
                merged.update(node_card)
                p["node_card"] = merged
            p["last_seen"] = datetime.now(timezone.utc).isoformat()
            self._ensure_acl(p)
            self._save_peers()
            return dict(p)

    def delete_peer(self, node_id: str) -> bool:
        with self._lock:
            if node_id in self._peers:
                del self._peers[node_id]
                self._save_peers()
                return True
            return False

    def handle_incoming_handshake(
        self,
        payload: dict[str, Any],
        cfg: dict[str, Any],
        compute_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sig = payload.get("signature_b64", "")
        pqc_sig = payload.get("pqc_signature_b64", "")
        pub = payload.get("public_key_b64", "")
        mldsa_pub = payload.get("mldsa65_public_key_b64", "")
        mlkem_pub = payload.get("mlkem768_public_key_b64", "")
        unsigned = {k: v for k, v in payload.items() if k not in ("signature_b64", "pqc_signature_b64")}
        verified = False
        if sig and pub:
            verified = NodeIdentity.verify_hybrid(
                pub,
                json.dumps(unsigned, sort_keys=True).encode("utf-8"),
                sig,
                mldsa65_public_key_b64=mldsa_pub,
                pqc_signature_b64=pqc_sig,
            )

        if cfg.get("cluster", {}).get("require_signed_requests", True) and not verified:
            raise PermissionError("Invalid or missing Hybrid Ed25519 + ML-DSA-65 handshake signature.")

        peer = self.register_peer_local(
            endpoint=payload.get("endpoint", "unknown"),
            node_name=payload.get("node_name", "Peer Node"),
            node_id=payload.get("node_id", ""),
            public_key_b64=pub,
            mldsa65_public_key_b64=mldsa_pub,
            mlkem768_public_key_b64=mlkem_pub,
            trust="pending",
            node_card={
                "active_model": payload.get("active_model", ""),
                "availability_schedule": payload.get("availability_schedule", ""),
                "mounted_packages": payload.get("mounted_packages", []),
                "compute_profile": payload.get("compute_profile", {}),
                "capabilities": payload.get("capabilities", {}),
            },
        )
        return {
            "accepted": True,
            "signature_verified": verified,
            "peer_status": peer["trust"],
            "manifest": self.build_manifest(cfg, compute_profile=compute_profile),
        }

    def handshake_with_peer(
        self,
        endpoint: str,
        cfg: dict[str, Any],
        nickname: str = "",
        compute_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_ep = endpoint.strip().rstrip("/")
        if not _is_local_url(clean_ep) and not cfg.get("internet", {}).get("enabled", False):
            raise InternetDisabledError("Enable Internet Access in Settings to connect to non-LAN cluster peers.")

        manifest = self.build_manifest(cfg, compute_profile=compute_profile)
        app_cfg = cfg.get("app", {})
        port = int(app_cfg.get("port", 8420))
        lan_ip, _ = detect_lan_ipv4()
        is_target_loopback = any(h in clean_ep.lower() for h in ("://127.0.0.1", "://localhost", "://[::1]"))
        if not is_target_loopback and lan_ip:
            my_host = lan_ip
        else:
            cfg_host = str(app_cfg.get("host", "127.0.0.1"))
            my_host = lan_ip if (cfg_host in ("0.0.0.0", "") and lan_ip) else ("127.0.0.1" if cfg_host in ("0.0.0.0", "") else cfg_host)
        manifest["endpoint"] = f"http://{my_host}:{port}"
        unsigned = {k: v for k, v in manifest.items() if k not in ("signature_b64", "pqc_signature_b64")}
        manifest.update(self.identity.sign_hybrid(json.dumps(unsigned, sort_keys=True).encode("utf-8")))

        req = urllib.request.Request(
            f"{clean_ep}/api/v1/cluster/handshake",
            data=json.dumps(manifest).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = _LOCAL_OPENER if _is_local_url(clean_ep) else urllib.request
        with opener.urlopen(req, timeout=15) if opener is urllib.request else opener.open(req, timeout=15) as resp:
            reply = json.loads(resp.read().decode("utf-8"))

        remote_m = reply.get("manifest", {})
        clean_nick = str(nickname or "").strip()
        peer = self.register_peer_local(
            endpoint=clean_ep,
            node_name=remote_m.get("node_name", clean_ep),
            node_id=remote_m.get("node_id", ""),
            public_key_b64=remote_m.get("public_key_b64", ""),
            mldsa65_public_key_b64=remote_m.get("mldsa65_public_key_b64", ""),
            mlkem768_public_key_b64=remote_m.get("mlkem768_public_key_b64", ""),
            trust="trusted",
            node_card={
                "active_model": remote_m.get("active_model", ""),
                "availability_schedule": remote_m.get("availability_schedule", ""),
                "mounted_packages": remote_m.get("mounted_packages", []),
                "compute_profile": remote_m.get("compute_profile", {}),
                "capabilities": remote_m.get("capabilities", {}),
            },
            nickname=clean_nick if clean_nick else None,
        )
        # Outbound handshake implies mutual collaboration intent on our side
        if peer.get("node_id") and not peer.get("_acl_explicit"):
            peer = self.set_peer_trust(peer["node_id"], "trusted")
        return {"peer": peer, "remote_reply": reply}

    def find_matching_peers(self, prompt: str) -> list[dict[str, Any]]:
        """Inspect trusted peers' signed Node Cards for specialist mounted .kpkg matches."""
        q_low = prompt.lower()
        matches: list[dict[str, Any]] = []
        for p in self.list_peers():
            if p.get("trust") != "trusted":
                continue
            card = p.get("node_card") or {}
            pkgs = card.get("mounted_packages") or []
            matched_pkgs = []
            for pkg in pkgs:
                kws = [k.lower() for k in pkg.get("trigger_keywords", [])]
                dom = str(pkg.get("domain", "")).lower()
                if any(kw in q_low for kw in kws) or (dom and dom != "general" and dom in q_low):
                    matched_pkgs.append(pkg["package_id"])
            if matched_pkgs:
                matches.append(
                    {
                        "node_id": p["node_id"],
                        "node_name": p["node_name"],
                        "matched_kpkg_ids": matched_pkgs,
                        "active_model": card.get("active_model", ""),
                    }
                )
        return matches

    def _enforce_peer_rate_limit(self, requester_id: str, max_per_hour: int) -> None:
        now = time.time()
        window_start = now - 3600.0
        with self._lock:
            stamps = [t for t in self._rate_windows.get(requester_id, []) if t >= window_start]
            if len(stamps) >= max_per_hour:
                raise RateLimitExceededError(
                    f"Peer '{requester_id}' exceeded its ACL rate limit ({max_per_hour} requests/hour)."
                )
            stamps.append(now)
            self._rate_windows[requester_id] = stamps

    def sanitize_subquery(self, raw_prompt: str, guardrails_cfg: dict[str, Any]) -> str:
        """Strip personal conversation context & redact PII before sending a delegated sub-query to a peer."""
        clean, _ = self.guardrails.sanitize_for_external(raw_prompt.strip(), guardrails_cfg)
        return clean[:2000]

    def handle_incoming_delegation(
        self,
        payload: dict[str, Any],
        cfg: dict[str, Any],
        executor_fn: Callable[[str, list[str]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Enforce node policy, Ed25519 signature, trust, per-peer ACLs, and hourly rate limit."""
        cluster_cfg = cfg.get("cluster", {})
        if not cluster_cfg.get("allow_peer_queries", False):
            raise PermissionError("This jelSI node has Peer Queries / Delegation disabled.")

        requester_id = str(payload.get("requester_id", "")).strip()
        with self._lock:
            peer = self._peers.get(requester_id)
        if not peer or peer.get("trust") != "trusted":
            raise PermissionError(f"Requester '{requester_id}' is not a trusted peer on this node.")

        peer = self._ensure_acl(peer)
        acl = peer["acl"]
        if not acl.get("allow_delegation", False):
            raise PermissionError(f"Per-peer ACL denies sub-query delegation for '{peer['node_name']}'.")

        # Verify Ed25519 signature on delegation envelope
        if cluster_cfg.get("require_signed_requests", True):
            sig = str(payload.get("signature_b64", ""))
            pub = str(peer.get("public_key_b64", ""))
            unsigned = {k: v for k, v in payload.items() if k != "signature_b64"}
            if not (sig and pub and NodeIdentity.verify(pub, json.dumps(unsigned, sort_keys=True).encode("utf-8"), sig)):
                raise PermissionError("Invalid Ed25519 signature on incoming delegated sub-query.")

        # Compute ACL-permitted non-private .kpkg IDs before consuming hourly compute quota
        allowed_ids = list(acl.get("allowed_kpkg_ids", []))
        if self.kpkg:
            shareable_ids = {p["package_id"] for p in self.kpkg.advertise_shareable_packages()}
            allowed_ids = [pid for pid in allowed_ids if pid in shareable_ids]

        requested_pkg = str(payload.get("kpkg_id", "")).strip()
        if requested_pkg:
            if requested_pkg not in allowed_ids:
                raise PermissionError(f"Peer ACL does not authorize access to .kpkg '{requested_pkg}'.")
            allowed_ids = [requested_pkg]

        sub_prompt = str(payload.get("prompt", "")).strip()
        if not sub_prompt:
            raise ValueError("Delegated prompt cannot be empty.")

        self._enforce_peer_rate_limit(requester_id, int(acl.get("max_requests_per_hour", 20)))

        out = executor_fn(sub_prompt, allowed_ids)
        safe_reply, _ = self.guardrails.sanitize_for_external(out.get("content", ""), cfg.get("guardrails", {}))
        return {
            "protocol": PROTOCOL_VERSION,
            "responder_node_id": self.identity.node_id,
            "responder_name": cluster_cfg.get("node_name", "jelSI-Local-Node"),
            "scoped_kpkg_ids": allowed_ids,
            "content": safe_reply,
            "citations": len(out.get("citations", [])),
            "ts": datetime.now(timezone.utc).isoformat(),
        }

    def delegate_subquery(
        self,
        peer_node_id: str,
        raw_prompt: str,
        cfg: dict[str, Any],
        kpkg_id: str = "",
    ) -> dict[str, Any]:
        """Send a sanitized, signed sub-query synchronously; queue locally if the peer desktop is offline."""
        with self._lock:
            peer = self._peers.get(peer_node_id)
        if not peer:
            raise ValueError(f"Unknown peer: {peer_node_id}")
        if peer.get("trust") != "trusted":
            raise PermissionError(f"Peer '{peer['node_name']}' is not marked as trusted.")
        if not peer.get("is_local") and not cfg.get("internet", {}).get("enabled", False):
            raise InternetDisabledError("Enable Internet Access in Settings to delegate to non-LAN peers.")

        clean_prompt = self.sanitize_subquery(raw_prompt, cfg.get("guardrails", {}))
        task_id = "del-" + uuid.uuid4().hex[:10]
        now = datetime.now(timezone.utc).isoformat()
        envelope = {
            "task_id": task_id,
            "requester_id": self.identity.node_id,
            "prompt": clean_prompt,
            "kpkg_id": kpkg_id.strip(),
            "ts": now,
        }
        envelope["signature_b64"] = self.identity.sign(json.dumps(envelope, sort_keys=True).encode("utf-8"))

        record = {
            "task_id": task_id,
            "peer_id": peer_node_id,
            "peer_name": peer["node_name"],
            "endpoint": peer["endpoint"],
            "kpkg_id": kpkg_id.strip(),
            "sanitized_prompt": clean_prompt,
            "envelope": envelope,
            "status": "queued",
            "response": "",
            "error": "",
            "created_at": now,
            "updated_at": now,
        }

        delivered = self._try_send_delegation(record)
        with self._lock:
            self._queue.append(delivered)
            self._save_queue()
        return {k: v for k, v in delivered.items() if k != "envelope"}

    def find_peer_by_endpoint(self, endpoint: str) -> dict[str, Any] | None:
        clean = (endpoint or "").strip().rstrip("/").lower()
        if not clean:
            return None
        with self._lock:
            for p in self._peers.values():
                if str(p.get("endpoint") or "").strip().rstrip("/").lower() == clean:
                    return dict(self._ensure_acl(p))
        return None

    def open_pqc_tunnel(self, envelope_msg: dict[str, Any]) -> tuple[dict[str, Any], str, dict[str, Any]]:
        """Authenticate, anti-replay check, and decrypt an incoming opaque /api/v1/cluster/pqc envelope."""
        sender_id = str(envelope_msg.get("sender_id") or "").strip()
        if not sender_id:
            raise PermissionError("Missing sender_id in PQC tunnel envelope.")
        with self._lock:
            raw_peer = self._peers.get(sender_id)
            peer = dict(self._ensure_acl(raw_peer)) if raw_peer else None
        if not peer or peer.get("trust") != "trusted":
            raise PermissionError(f"Sender '{sender_id}' is not a trusted peer on this node.")
        pub_b64 = str(peer.get("public_key_b64") or "").strip()
        if not pub_b64:
            raise PermissionError("Trusted peer is missing public key.")
        route, inner_payload = pqc_tunnel_open(
            self.identity,
            envelope_msg,
            expected_sender_pub_b64=pub_b64,
            expected_sender_mldsa65_pub_b64=str(peer.get("mldsa65_public_key_b64") or ""),
            replay_guard=self._pqc_replay,
        )
        return peer, route, inner_payload

    def seal_pqc_tunnel_response(self, peer: dict[str, Any], response_payload: dict[str, Any]) -> dict[str, Any]:
        """Encrypt + bucket-pad + hybrid-sign a response back to a trusted peer's ML-KEM-768 key."""
        peer_ek = str(peer.get("mlkem768_public_key_b64") or "").strip()
        if not peer_ek:
            raise PermissionError("Peer is missing ML-KEM-768 public key for encrypted response.")
        return pqc_tunnel_seal(
            self.identity,
            recipient_id=str(peer["node_id"]),
            recipient_mlkem768_pub_b64=peer_ek,
            inner_route="response",
            inner_payload=response_payload,
        )

    def post_peer_json(
        self,
        peer: dict[str, Any],
        route: str,
        payload: dict[str, Any],
        *,
        timeout: float = 20.0,
        opener: Any = None,
    ) -> dict[str, Any]:
        """Send a P2P JSON request via the Single Opaque PQC Tunnel (/api/v1/cluster/pqc) whenever peer has ML-KEM-768 key.

        Both request AND response are ML-KEM-768 + AES-256-GCM encrypted, size-bucket padded, and hybrid-signed.
        Falls back to direct POST ONLY for legacy peers that have no ML-KEM-768 key (anti-downgrade).
        """
        ep = str(peer.get("endpoint") or "").strip().rstrip("/")
        peer_ek = str(peer.get("mlkem768_public_key_b64") or "").strip()
        if opener is not None:
            http_open = opener.open
        elif _is_local_url(ep):
            http_open = _LOCAL_OPENER.open
        else:
            http_open = urllib.request.urlopen

        if PQC_AVAILABLE and self.identity.pqc_enabled and peer_ek and peer.get("node_id"):
            sealed_req = pqc_tunnel_seal(
                self.identity,
                recipient_id=str(peer["node_id"]),
                recipient_mlkem768_pub_b64=peer_ek,
                inner_route=route,
                inner_payload=payload,
            )
            req = urllib.request.Request(
                f"{ep}/api/v1/cluster/pqc",
                data=json.dumps(sealed_req).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with http_open(req, timeout=timeout) as resp:
                resp_obj = json.loads(resp.read().decode("utf-8"))
            if isinstance(resp_obj, dict) and resp_obj.get("v") == "pqc-tunnel/1":
                _r, inner_resp = pqc_tunnel_open(
                    self.identity,
                    resp_obj,
                    expected_sender_pub_b64=str(peer.get("public_key_b64") or ""),
                    expected_sender_mldsa65_pub_b64=str(peer.get("mldsa65_public_key_b64") or ""),
                    replay_guard=self._pqc_replay,
                )
                if isinstance(inner_resp, dict) and inner_resp.get("_pqc_error"):
                    raise PermissionError(str(inner_resp.get("_pqc_error")))
                return inner_resp
            raise PermissionError("Anti-downgrade violation: PQC peer returned unencrypted tunnel response.")

        # Legacy non-PQC peer fallback (only when peer has no ML-KEM-768 key)
        req = urllib.request.Request(
            f"{ep}{route}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with http_open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _try_send_delegation(self, record: dict[str, Any]) -> dict[str, Any]:
        peer = self.find_peer_by_endpoint(str(record.get("endpoint") or ""))
        now = datetime.now(timezone.utc).isoformat()
        try:
            if peer is not None:
                data = self.post_peer_json(peer, "/api/v1/cluster/delegate", record["envelope"], timeout=20)
            else:
                req = urllib.request.Request(
                    f"{record['endpoint']}/api/v1/cluster/delegate",
                    data=json.dumps(record["envelope"]).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                ep_url = str(record.get("endpoint") or "").strip().rstrip("/")
                open_fn = _LOCAL_OPENER.open if _is_local_url(ep_url) else urllib.request.urlopen
                with open_fn(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            record["status"] = "completed"
            record["response"] = data.get("content", "")
            record["error"] = ""
            record["updated_at"] = now
        except urllib.error.HTTPError as he:
            body = he.read().decode("utf-8", errors="ignore")
            record["status"] = "rejected" if he.code in (401, 403, 429) else "queued"
            record["error"] = f"HTTP {he.code}: {body[:200]}"
            record["updated_at"] = now
        except Exception as exc:
            # Peer offline / asleep / unreachable -> remain queued for async retry
            record["status"] = "queued"
            record["error"] = f"Peer offline (queued for async delivery): {exc}"
            record["updated_at"] = now
        return record

    def list_delegation_queue(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{k: v for k, v in r.items() if k != "envelope"} for r in reversed(self._queue[-60:])]

    def flush_delegation_queue(self) -> dict[str, Any]:
        resolved = 0
        still_queued = 0
        with self._lock:
            for rec in self._queue:
                if rec.get("status") == "queued":
                    self._try_send_delegation(rec)
                    if rec["status"] == "completed":
                        resolved += 1
                    elif rec["status"] == "queued":
                        still_queued += 1
            self._save_queue()
        return {"resolved": resolved, "still_queued": still_queued, "queue": self.list_delegation_queue()}

    def handle_knowledge_share_request(self, query: str, cfg: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
        cluster_cfg = cfg.get("cluster", {})
        if not cluster_cfg.get("allow_knowledge_share", False):
            raise PermissionError("This jelSI node has Knowledge Sharing disabled.")

        allowed_tags = list(cluster_cfg.get("shareable_tags", ["public", "shared"]))
        hits = self.grounding.retrieve(query, top_k=top_k, allowed_tags=allowed_tags)
        guard_cfg = cfg.get("guardrails", {})
        sanitized_snippets = []
        for h in hits:
            clean_txt, _ = self.guardrails.sanitize_for_external(h["content"], guard_cfg)
            sanitized_snippets.append(
                {
                    "title": h["doc_title"],
                    "tag": h["tag"],
                    "score": h["score"],
                    "content": clean_txt,
                }
            )
        return {
            "protocol": PROTOCOL_VERSION,
            "node_id": self.identity.node_id,
            "node_name": cluster_cfg.get("node_name", "jelSI-Local-Node"),
            "snippets": sanitized_snippets,
        }

    def pull_knowledge_from_peer(
        self,
        node_id: str,
        query: str,
        cfg: dict[str, Any],
        import_to_grounding: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            peer = self._peers.get(node_id)
        if not peer:
            raise ValueError(f"Unknown peer: {node_id}")
        if peer["trust"] != "trusted":
            raise PermissionError(f"Peer '{peer['node_name']}' is not marked as trusted.")
        if not peer["is_local"] and not cfg.get("internet", {}).get("enabled", False):
            raise InternetDisabledError("Enable Internet Access to query remote cluster peers.")

        data = self.post_peer_json(
            peer,
            "/api/v1/cluster/knowledge/pull",
            {"query": query, "top_k": 3, "requester_id": self.identity.node_id},
            timeout=20,
        )

        imported_docs = []
        if import_to_grounding:
            for s in data.get("snippets", []):
                doc = self.grounding.add_document(
                    title=f"[Peer: {peer['node_name']}] {s['title']}",
                    text=s["content"],
                    source=f"cluster:{peer['node_id']}",
                    tag="shared",
                )
                imported_docs.append(doc)
        return {"peer": peer["node_name"], "snippets": data.get("snippets", []), "imported": imported_docs}

    # --- Peer-to-Peer .kpkg Catalog Browsing & Individual Download (Per-Peer Show/Hide ACL + Hybrid PQC Signed) ---

    def _verify_trusted_kpkg_requester(self, payload: dict[str, Any], signed_fields: dict[str, Any]) -> dict[str, Any]:
        """Verify trusted peer identity + hybrid Ed25519/ML-DSA-65 signature for .kpkg catalog/download requests."""
        requester_id = str(payload.get("requester_id") or "").strip()
        if not requester_id:
            raise PermissionError("Missing requester_id in .kpkg mesh request.")
        with self._lock:
            peer = self._peers.get(requester_id)
            peer_copy = dict(self._ensure_acl(peer)) if peer else None
        if not peer_copy:
            raise PermissionError(f"Unknown peer '{requester_id}'.")
        if peer_copy.get("trust") != "trusted":
            raise PermissionError(f"Peer '{peer_copy.get('node_name', requester_id)}' is not trusted.")
        pub_b64 = str(peer_copy.get("public_key_b64") or "").strip()
        if not pub_b64:
            raise PermissionError("Peer public key is missing; re-handshake required.")
        canonical = json.dumps(signed_fields, sort_keys=True).encode("utf-8")
        sig_b64 = str(payload.get("signature_b64") or "")
        pqc_sig = str(payload.get("pqc_signature_b64") or payload.get("mldsa65_signature_b64") or "")
        mldsa_pub = str(peer_copy.get("mldsa65_public_key_b64") or "")
        ok = NodeIdentity.verify_hybrid(
            pub_b64,
            canonical,
            sig_b64,
            mldsa65_public_key_b64=mldsa_pub,
            pqc_signature_b64=pqc_sig,
        )
        if not ok:
            raise PermissionError("Cryptographic signature verification failed for .kpkg mesh request.")
        return peer_copy

    def handle_incoming_kpkg_catalog(self, payload: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
        """Serve this node's shareable .kpkg catalog to a trusted peer if 'share_kpkgs' is enabled for that connection."""
        signed_fields = {
            "action": "kpkg_catalog",
            "requester_id": str(payload.get("requester_id") or "").strip(),
            "ts": str(payload.get("ts") or ""),
        }
        peer = self._verify_trusted_kpkg_requester(payload, signed_fields)
        cluster_cfg = cfg.get("cluster", {})
        if not peer["acl"].get("share_kpkgs", True):
            return {
                "protocol": PROTOCOL_VERSION,
                "node_id": self.identity.node_id,
                "node_name": cluster_cfg.get("node_name", "jelSI-Local-Node"),
                "visible": False,
                "packages": [],
                "message": "This peer has hidden their Knowledge Packs for your connection.",
            }
        packs = self.kpkg.get_shareable_catalog() if self.kpkg else []
        return {
            "protocol": PROTOCOL_VERSION,
            "node_id": self.identity.node_id,
            "node_name": cluster_cfg.get("node_name", "jelSI-Local-Node"),
            "visible": True,
            "packages": packs,
        }

    def handle_incoming_kpkg_download(self, payload: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
        """Serve raw signed .kpkg bytes to a trusted peer when 'share_kpkgs' is allowed for that connection."""
        package_id = str(payload.get("package_id") or "").strip()
        signed_fields = {
            "action": "kpkg_download",
            "package_id": package_id,
            "requester_id": str(payload.get("requester_id") or "").strip(),
            "ts": str(payload.get("ts") or ""),
        }
        peer = self._verify_trusted_kpkg_requester(payload, signed_fields)
        if not peer["acl"].get("share_kpkgs", True):
            raise PermissionError("This peer has hidden their Knowledge Packs for your connection.")
        if not self.kpkg:
            raise ValueError("Knowledge Pack manager is unavailable on this node.")
        filename, raw_bytes, sha = self.kpkg.get_shareable_package_bytes(package_id)
        return {
            "protocol": PROTOCOL_VERSION,
            "node_id": self.identity.node_id,
            "filename": filename,
            "package_id": package_id,
            "sha256": sha,
            "size_bytes": len(raw_bytes),
            "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
        }

    def fetch_peer_kpkg_catalog(self, node_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
        """Query a connected trusted peer's visible .kpkg catalog and mark packs already installed locally."""
        with self._lock:
            peer = dict(self._ensure_acl(self._peers[node_id])) if node_id in self._peers else None
        if not peer:
            raise ValueError(f"Unknown peer: {node_id}")
        if peer.get("trust") != "trusted":
            raise PermissionError(f"Peer '{peer['display_name']}' must be marked Trusted to browse their Knowledge Packs.")
        if not peer.get("is_local") and not cfg.get("internet", {}).get("enabled", False):
            raise InternetDisabledError("Enable Online Mode to browse Knowledge Packs from remote WAN peers.")

        signed_fields = {
            "action": "kpkg_catalog",
            "requester_id": self.identity.node_id,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        body = dict(signed_fields)
        body.update(self.identity.sign_hybrid(json.dumps(signed_fields, sort_keys=True).encode("utf-8")))
        data = self.post_peer_json(peer, "/api/v1/cluster/kpkg/catalog", body, timeout=15)

        local_ids = {p.get("package_id") for p in (self.kpkg.list_packages() if self.kpkg else []) if not p.get("error")}
        local_shas = {p.get("sha256") for p in (self.kpkg.list_packages() if self.kpkg else []) if p.get("sha256")}
        enriched = []
        for p in data.get("packages", []):
            item = dict(p)
            item["already_installed"] = bool(
                (item.get("package_id") and item.get("package_id") in local_ids)
                or (item.get("sha256") and item.get("sha256") in local_shas)
            )
            enriched.append(item)
        return {
            "peer_id": node_id,
            "peer_name": peer["display_name"],
            "visible": bool(data.get("visible", True)),
            "message": str(data.get("message") or ""),
            "packages": enriched,
        }

    def download_peer_kpkg(self, node_id: str, package_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
        """Download an individual .kpkg from a trusted peer, cryptographically verify it, and mount it locally."""
        with self._lock:
            peer = dict(self._ensure_acl(self._peers[node_id])) if node_id in self._peers else None
        if not peer:
            raise ValueError(f"Unknown peer: {node_id}")
        if peer.get("trust") != "trusted":
            raise PermissionError(f"Peer '{peer['display_name']}' must be marked Trusted to download Knowledge Packs.")
        if not peer.get("is_local") and not cfg.get("internet", {}).get("enabled", False):
            raise InternetDisabledError("Enable Online Mode to download Knowledge Packs from remote WAN peers.")
        if not self.kpkg:
            raise ValueError("Local Knowledge Pack manager is unavailable.")

        signed_fields = {
            "action": "kpkg_download",
            "package_id": str(package_id or "").strip(),
            "requester_id": self.identity.node_id,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        body = dict(signed_fields)
        body.update(self.identity.sign_hybrid(json.dumps(signed_fields, sort_keys=True).encode("utf-8")))
        data = self.post_peer_json(peer, "/api/v1/cluster/kpkg/download", body, timeout=60)

        raw_b64 = str(data.get("data_b64") or "")
        if not raw_b64:
            raise ValueError("Peer returned an empty Knowledge Pack payload.")
        raw_bytes = base64.b64decode(raw_b64.encode("ascii"))
        filename = str(data.get("filename") or f"{package_id}.kpkg")
        # Full cryptographic verification (Ed25519 + Merkle root + zero-code allowlist) happens inside import_kpkg_bytes!
        installed = self.kpkg.import_kpkg_bytes(filename, raw_bytes, auto_mount=True)
        return {
            "peer_id": node_id,
            "peer_name": peer["display_name"],
            "installed": installed,
        }
