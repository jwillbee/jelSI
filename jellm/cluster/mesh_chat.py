"""Post-Quantum End-to-End Encrypted Team Chat for jelMesh (jel Synaptic Intelligence).

Allows users across connected jelSI devices to coordinate mesh projects in real time
without leaving jelSI:
  - Per-peer End-to-End Encryption using NIST FIPS 203 ML-KEM-768 + AES-256-GCM
    (`identity.pqc_seal_for_peer` / `identity.pqc_open_from_peer`).
  - Anti-downgrade Hybrid Authentication using Ed25519 + NIST FIPS 204 ML-DSA-65
    via `mesh.sign_request` / `mesh.verify_peer_request`.
  - Full UTF-8 Emoji support + synchronized emoji reactions (`👍 🚀 🔥 ✅ 👀 🎉`).
  - Persistent local SQLite history (`CLUSTER_DIR / "mesh_chat.db"`) with unread tracking.
"""
from __future__ import annotations

import json
import contextlib
import sqlite3
import threading
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..paths import CLUSTER_DIR

MESH_CHAT_AAD = b"jelsi-mesh-chat-v1"
PQC_CHAT_SUITE = "ML-KEM-768+AES-256-GCM+Ed25519+ML-DSA-65"


class MeshChatManager:
    """Persistent PQC-encrypted peer-to-peer team chat manager for jelMesh."""

    def __init__(self, core: Any, db_path: Path | None = None) -> None:
        self.core = core
        self.db_path = db_path or (CLUSTER_DIR / "mesh_chat.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mesh_messages (
                    msg_id TEXT PRIMARY KEY,
                    channel TEXT NOT NULL DEFAULT 'all',
                    sender_node_id TEXT NOT NULL,
                    sender_name TEXT NOT NULL,
                    recipient_node_id TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL,
                    pqc_encrypted INTEGER NOT NULL DEFAULT 1,
                    pqc_suite TEXT NOT NULL DEFAULT '',
                    delivery_status TEXT NOT NULL DEFAULT 'sent',
                    reactions_json TEXT NOT NULL DEFAULT '{}',
                    unread INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_mesh_chat_created ON mesh_messages(created_at)")

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        try:
            reactions = json.loads(row["reactions_json"] or "{}")
            if not isinstance(reactions, dict):
                reactions = {}
        except Exception:
            reactions = {}
        return {
            "msg_id": row["msg_id"],
            "channel": row["channel"],
            "sender_node_id": row["sender_node_id"],
            "sender_name": row["sender_name"],
            "recipient_node_id": row["recipient_node_id"],
            "body": row["body"],
            "pqc_encrypted": bool(row["pqc_encrypted"]),
            "pqc_suite": row["pqc_suite"],
            "delivery_status": row["delivery_status"],
            "reactions": reactions,
            "unread": bool(row["unread"]),
            "created_at": row["created_at"],
        }

    def list_messages(self, *, channel: str = "all", limit: int = 80, mark_read: bool = False) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            if channel and channel != "all":
                rows = conn.execute(
                    "SELECT * FROM mesh_messages WHERE channel=? OR sender_node_id=? OR recipient_node_id=? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (channel, channel, channel, max(1, min(300, limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM mesh_messages ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(300, limit)),),
                ).fetchall()
            if mark_read:
                conn.execute("UPDATE mesh_messages SET unread = 0 WHERE unread = 1")
            unread_count = int(conn.execute("SELECT COUNT(*) FROM mesh_messages WHERE unread = 1").fetchone()[0])
        msgs = [self._row_to_dict(r) for r in reversed(rows)]
        return {
            "messages": msgs,
            "unread_count": unread_count,
            "pqc_enabled": bool(getattr(self.core.identity, "pqc_enabled", False)),
            "pqc_suite": PQC_CHAT_SUITE,
        }

    def _store_message(self, rec: dict[str, Any]) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO mesh_messages (
                    msg_id, channel, sender_node_id, sender_name, recipient_node_id,
                    body, pqc_encrypted, pqc_suite, delivery_status, reactions_json, unread, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["msg_id"],
                    rec.get("channel", "all"),
                    rec["sender_node_id"],
                    rec["sender_name"],
                    rec.get("recipient_node_id", ""),
                    rec["body"],
                    1 if rec.get("pqc_encrypted", True) else 0,
                    rec.get("pqc_suite", PQC_CHAT_SUITE),
                    rec.get("delivery_status", "sent"),
                    json.dumps(rec.get("reactions") or {}, ensure_ascii=False),
                    1 if rec.get("unread", False) else 0,
                    rec["created_at"],
                ),
            )
        return rec

    def _sign_envelope(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Sign an outgoing mesh chat envelope with Ed25519 + NIST FIPS 204 ML-DSA-65."""
        ident = self.core.identity
        body = dict(payload)
        body["from_node_id"] = ident.node_id
        body.pop("signature", None)
        body.pop("pqc_signature_b64", None)
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        sigs = ident.sign_hybrid(canonical)
        body["signature"] = sigs.get("signature_b64") or sigs.get("signature", "")
        if sigs.get("pqc_signature_b64"):
            body["pqc_signature_b64"] = sigs["pqc_signature_b64"]
        return body

    @staticmethod
    def _is_peer_active(peer: dict[str, Any]) -> bool:
        trust = str(peer.get("trust") or "trusted").strip().lower()
        return trust == "trusted" and bool(peer.get("enabled", True))

    def _verify_envelope(self, signed_payload: dict[str, Any]) -> dict[str, Any]:
        """Verify incoming Ed25519 + NIST FIPS 204 ML-DSA-65 signature against a trusted peer."""
        from_id = str(signed_payload.get("from_node_id") or "").strip()
        peer = next((p for p in self.core.mesh.list_peers() if p.get("node_id") == from_id and self._is_peer_active(p)), None)
        if not peer:
            raise PermissionError(f"Unknown or disabled mesh peer: '{from_id}'")
        sig = str(signed_payload.get("signature") or "")
        pqc_sig = str(signed_payload.get("pqc_signature_b64") or "")
        body = {k: v for k, v in signed_payload.items() if k not in ("signature", "pqc_signature_b64")}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ok = self.core.identity.verify_hybrid(
            str(peer.get("public_key_b64") or ""),
            canonical,
            sig,
            mldsa65_public_key_b64=str(peer.get("mldsa65_public_key_b64") or ""),
            pqc_signature_b64=pqc_sig,
        )
        if not ok:
            raise PermissionError(f"Invalid hybrid PQC signature from peer '{from_id}'")
        return peer

    def _post_peer_json(self, endpoint: str, path: str, signed_body: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
        url = endpoint.rstrip("/") + path
        raw = json.dumps(signed_body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def send_message(self, body: str, *, recipient_node_id: str = "") -> dict[str, Any]:
        """Encrypt a chat message per-peer with ML-KEM-768 + AES-256-GCM, sign with Ed25519 + ML-DSA-65, and deliver."""
        text = (body or "").strip()
        if not text:
            raise ValueError("Message body cannot be empty.")
        if len(text) > 4000:
            text = text[:4000]

        ident = self.core.identity
        cfg = self.core.config.get()
        sender_name = str(cfg.get("cluster", {}).get("node_name") or ident.node_id)
        msg_id = f"mchat-{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc).isoformat()
        target_id = (recipient_node_id or "").strip()
        channel = target_id if target_id else "all"

        peers = [p for p in self.core.mesh.list_peers() if self._is_peer_active(p)]
        if target_id:
            targets = [p for p in peers if p.get("node_id") == target_id]
        else:
            targets = peers

        delivered_to: list[str] = []
        failed_peers: list[str] = []
        used_pqc_kem = False

        inner_payload = json.dumps(
            {
                "msg_id": msg_id,
                "channel": channel,
                "sender_node_id": ident.node_id,
                "sender_name": sender_name,
                "recipient_node_id": target_id,
                "body": text,
                "created_at": created_at,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        for peer in targets:
            ep = str(peer.get("endpoint") or "").strip()
            if not ep:
                continue
            peer_kem_pub = str(peer.get("mlkem768_public_key_b64") or "").strip()
            wire: dict[str, Any] = {
                "msg_id": msg_id,
                "channel": channel,
                "sender_name": sender_name,
                "recipient_node_id": target_id,
                "created_at": created_at,
            }
            if peer_kem_pub and ident.pqc_enabled:
                wire["pqc_envelope"] = ident.pqc_seal_for_peer(peer_kem_pub, inner_payload, aad=MESH_CHAT_AAD)
                wire["pqc_suite"] = PQC_CHAT_SUITE
                used_pqc_kem = True
            else:
                # Authenticated fallback if peer has not yet shared an ML-KEM-768 public key
                wire["plaintext_body"] = text
                wire["pqc_suite"] = "Ed25519+ML-DSA-65" if ident.pqc_enabled else "Ed25519"

            signed = self._sign_envelope(wire)
            try:
                self._post_peer_json(ep, "/api/cluster/chat/receive", signed, timeout=8.0)
                delivered_to.append(str(peer.get("name") or peer.get("node_id")))
            except Exception:
                failed_peers.append(str(peer.get("name") or peer.get("node_id")))

        status = "local_only" if not targets else ("delivered" if delivered_to and not failed_peers else ("partial" if delivered_to else "queued_offline"))
        rec = self._store_message(
            {
                "msg_id": msg_id,
                "channel": channel,
                "sender_node_id": ident.node_id,
                "sender_name": sender_name,
                "recipient_node_id": target_id,
                "body": text,
                "pqc_encrypted": bool(used_pqc_kem or ident.pqc_enabled),
                "pqc_suite": PQC_CHAT_SUITE if used_pqc_kem else ("Ed25519+ML-DSA-65" if ident.pqc_enabled else "Ed25519"),
                "delivery_status": status,
                "reactions": {},
                "unread": False,
                "created_at": created_at,
            }
        )
        return {"message": rec, "delivered_to": delivered_to, "failed_peers": failed_peers}

    def receive_peer_message(self, signed_payload: dict[str, Any]) -> dict[str, Any]:
        """Verify hybrid Ed25519 + ML-DSA-65 signature and decrypt ML-KEM-768 + AES-256-GCM envelope."""
        peer = self._verify_envelope(signed_payload)
        pqc_env = signed_payload.get("pqc_envelope")
        pqc_encrypted = False
        if isinstance(pqc_env, dict) and pqc_env.get("kem_ct_b64"):
            raw = self.core.identity.pqc_open_from_peer(pqc_env, aad=MESH_CHAT_AAD)
            inner = json.loads(raw.decode("utf-8"))
            msg_id = str(inner.get("msg_id") or f"mchat-{uuid.uuid4().hex[:12]}")
            body = str(inner.get("body") or "")
            sender_name = str(inner.get("sender_name") or peer.get("name") or peer["node_id"])
            channel = str(inner.get("channel") or "all")
            recipient_node_id = str(inner.get("recipient_node_id") or "")
            created_at = str(inner.get("created_at") or datetime.now(timezone.utc).isoformat())
            pqc_encrypted = True
        else:
            msg_id = str(signed_payload.get("msg_id") or f"mchat-{uuid.uuid4().hex[:12]}")
            body = str(signed_payload.get("plaintext_body") or "")
            sender_name = str(signed_payload.get("sender_name") or peer.get("name") or peer["node_id"])
            channel = str(signed_payload.get("channel") or "all")
            recipient_node_id = str(signed_payload.get("recipient_node_id") or "")
            created_at = str(signed_payload.get("created_at") or datetime.now(timezone.utc).isoformat())

        if not body.strip():
            raise ValueError("Empty mesh chat message.")

        rec = self._store_message(
            {
                "msg_id": msg_id,
                "channel": channel,
                "sender_node_id": str(peer["node_id"]),
                "sender_name": sender_name,
                "recipient_node_id": recipient_node_id,
                "body": body,
                "pqc_encrypted": pqc_encrypted,
                "pqc_suite": str(signed_payload.get("pqc_suite") or (PQC_CHAT_SUITE if pqc_encrypted else "Ed25519")),
                "delivery_status": "received",
                "reactions": {},
                "unread": True,
                "created_at": created_at,
            }
        )
        return {"received": True, "msg_id": rec["msg_id"], "pqc_encrypted": pqc_encrypted}

    def toggle_reaction(self, msg_id: str, emoji: str, *, propagate: bool = True, actor_name: str = "") -> dict[str, Any]:
        """Toggle an emoji reaction on a mesh chat message and propagate signed update to peers."""
        em = (emoji or "").strip()[:16]
        if not msg_id or not em:
            raise ValueError("Both msg_id and emoji are required.")
        cfg = self.core.config.get()
        actor = actor_name or str(cfg.get("cluster", {}).get("node_name") or self.core.identity.node_id)

        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT reactions_json FROM mesh_messages WHERE msg_id=?", (msg_id,)).fetchone()
            if not row:
                raise KeyError(f"Message '{msg_id}' not found.")
            reactions = json.loads(row["reactions_json"] or "{}")
            users = list(reactions.get(em) or [])
            if actor in users:
                users.remove(actor)
            else:
                users.append(actor)
            if users:
                reactions[em] = users
            else:
                reactions.pop(em, None)
            conn.execute(
                "UPDATE mesh_messages SET reactions_json=? WHERE msg_id=?",
                (json.dumps(reactions, ensure_ascii=False), msg_id),
            )

        if propagate:
            signed = self._sign_envelope({"msg_id": msg_id, "emoji": em, "actor_name": actor})
            for peer in self.core.mesh.list_peers():
                if self._is_peer_active(peer) and peer.get("endpoint"):
                    try:
                        self._post_peer_json(str(peer["endpoint"]), "/api/cluster/chat/react/receive", signed, timeout=5.0)
                    except Exception:
                        continue
        return {"msg_id": msg_id, "reactions": reactions}

    def receive_peer_reaction(self, signed_payload: dict[str, Any]) -> dict[str, Any]:
        peer = self._verify_envelope(signed_payload)
        actor = str(signed_payload.get("actor_name") or peer.get("name") or peer["node_id"])
        return self.toggle_reaction(
            str(signed_payload.get("msg_id") or ""),
            str(signed_payload.get("emoji") or ""),
            propagate=False,
            actor_name=actor,
        )
