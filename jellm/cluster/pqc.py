"""NIST Post-Quantum Cryptography (PQC) Hybrid Primitives for jelSI (72 KB pure Python).

Implements genuine NIST-standardized post-quantum security alongside classical Ed25519:
  - NIST FIPS 203 (ML-KEM-768 / Kyber-768): Level 3 post-quantum Key Encapsulation (192-bit eq.)
  - NIST FIPS 204 (ML-DSA-65 / Dilithium3): Level 3 post-quantum Digital Signatures (192-bit eq.)
  - Memory-Hard Scrypt (N=2^15, r=8, p=1) + AES-256-GCM: 128-bit Grover-safe symmetric encryption
"""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

try:
    from kyber_py.ml_kem import ML_KEM_768
    from dilithium_py.ml_dsa import ML_DSA_65
    PQC_AVAILABLE = True
except Exception:  # pragma: no cover - graceful degradation only if optional libs missing
    ML_KEM_768 = None  # type: ignore[assignment]
    ML_DSA_65 = None  # type: ignore[assignment]
    PQC_AVAILABLE = False

PQC_SUITE_NAME = "Hybrid Ed25519 + ML-DSA-65 (FIPS 204) / ML-KEM-768 (FIPS 203) / AES-256-GCM / Scrypt"
PQC_STANDARDS = [
    "NIST FIPS 203 (ML-KEM-768)",
    "NIST FIPS 204 (ML-DSA-65)",
    "AES-256-GCM (128-bit Post-Quantum Symmetric)",
    "Scrypt Memory-Hard KDF (N=32768, r=8, p=1)",
]


def _require_pqc() -> None:
    if not PQC_AVAILABLE or ML_KEM_768 is None or ML_DSA_65 is None:
        raise RuntimeError("NIST PQC libraries (kyber-py, dilithium-py) are not installed.")


_PQC_LIB_LOCK = threading.Lock()


# --- NIST FIPS 204: ML-DSA-65 Digital Signatures ---

def mldsa65_keygen() -> tuple[bytes, bytes]:
    """Generate a NIST FIPS 204 ML-DSA-65 (public_key, secret_key) pair."""
    _require_pqc()
    with _PQC_LIB_LOCK:
        pk, sk = ML_DSA_65.keygen()
    return bytes(pk), bytes(sk)


def mldsa65_sign(secret_key: bytes, payload: bytes) -> bytes:
    """Sign arbitrary bytes with NIST FIPS 204 ML-DSA-65 (thread-safe)."""
    _require_pqc()
    with _PQC_LIB_LOCK:
        return bytes(ML_DSA_65.sign(secret_key, payload))


def mldsa65_verify(public_key: bytes, payload: bytes, signature: bytes) -> bool:
    """Verify a NIST FIPS 204 ML-DSA-65 signature (thread-safe)."""
    if not PQC_AVAILABLE or ML_DSA_65 is None:
        return False
    try:
        with _PQC_LIB_LOCK:
            return bool(ML_DSA_65.verify(public_key, payload, signature))
    except Exception:
        return False


# --- NIST FIPS 203: ML-KEM-768 Key Encapsulation + AES-256-GCM ---

def mlkem768_keygen() -> tuple[bytes, bytes]:
    """Generate a NIST FIPS 203 ML-KEM-768 (encapsulation_key, decapsulation_key) pair."""
    _require_pqc()
    with _PQC_LIB_LOCK:
        ek, dk = ML_KEM_768.keygen()
    return bytes(ek), bytes(dk)


def mlkem768_seal(peer_ek: bytes, plaintext: bytes, *, aad: bytes = b"jelsi-pqc-kem-v1") -> dict[str, str]:
    """Encrypt plaintext directly to a peer's ML-KEM-768 public encapsulation key (harvest-now-decrypt-later safe)."""
    _require_pqc()
    with _PQC_LIB_LOCK:
        shared_secret, kem_ct = ML_KEM_768.encaps(peer_ek)
    aes_key = hashlib.sha256(b"jelsi-mlkem768-aes256gcm|" + bytes(shared_secret) + b"|" + aad).digest()
    nonce = secrets.token_bytes(12)
    ct = AESGCM(aes_key).encrypt(nonce, plaintext, aad)
    return {
        "suite": "ML-KEM-768+AES-256-GCM",
        "kem_ct_b64": base64.b64encode(bytes(kem_ct)).decode("ascii"),
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
    }


def mlkem768_open(my_dk: bytes, envelope: dict[str, Any], *, aad: bytes = b"jelsi-pqc-kem-v1") -> bytes:
    """Decrypt an ML-KEM-768 + AES-256-GCM sealed envelope using this node's decapsulation key."""
    _require_pqc()
    kem_ct = base64.b64decode(str(envelope["kem_ct_b64"]))
    nonce = base64.b64decode(str(envelope["nonce_b64"]))
    ct = base64.b64decode(str(envelope["ciphertext_b64"]))
    with _PQC_LIB_LOCK:
        shared_secret = ML_KEM_768.decaps(my_dk, kem_ct)
    aes_key = hashlib.sha256(b"jelsi-mlkem768-aes256gcm|" + bytes(shared_secret) + b"|" + aad).digest()
    return AESGCM(aes_key).decrypt(nonce, ct, aad)


# --- Memory-Hard Scrypt + AES-256-GCM (Grover-Safe Passphrase Encryption) ---

def derive_scrypt_key(passphrase: str, salt: bytes) -> bytes:
    """Derive a 256-bit AES key using memory-hard Scrypt (N=32768, r=8, p=1 -> ~32 MB work factor)."""
    return hashlib.scrypt(
        passphrase.encode("utf-8"),
        salt=salt,
        n=32768,
        r=8,
        p=1,
        maxmem=64 * 1024 * 1024,
        dklen=32,
    )


def scrypt_aes256_seal(plaintext: bytes, passphrase: str, *, aad: bytes = b"jelsi-key-v2p") -> bytes:
    """Encrypt bytes with Scrypt-derived 256-bit key + AES-256-GCM. Returns salt(16) + nonce(12) + ct."""
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(12)
    key = derive_scrypt_key(passphrase, salt)
    ct = AESGCM(key).encrypt(nonce, plaintext, aad)
    return salt + nonce + ct


def scrypt_aes256_open(blob: bytes, passphrase: str, *, aad: bytes = b"jelsi-key-v2p") -> bytes:
    """Decrypt salt(16) + nonce(12) + ct produced by scrypt_aes256_seal."""
    if len(blob) < 44:
        raise ValueError("Corrupted encrypted envelope.")
    salt, nonce, ct = blob[:16], blob[16:28], blob[28:]
    key = derive_scrypt_key(passphrase, salt)
    return AESGCM(key).decrypt(nonce, ct, aad)


def generate_unlock_pin() -> str:
    """Generate a high-entropy, human-readable 12-char one-time PQC unlock PIN (~62 bits + Scrypt)."""
    alphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    g1 = "".join(secrets.choice(alphabet) for _ in range(4))
    g2 = "".join(secrets.choice(alphabet) for _ in range(4))
    g3 = "".join(secrets.choice(alphabet) for _ in range(4))
    return f"JELS-{g1}-{g2}-{g3}"


# --- Single Opaque PQC Tunnel (ML-KEM-768 + AES-256-GCM + Hybrid Sign + Size-Bucket Padding + Anti-Replay) ---

PQC_TUNNEL_VERSION = "pqc-tunnel/1"
_SIZE_BUCKETS = (2048, 8192, 32768, 131072)


class ReplayGuard:
    """Thread-safe seen-message-ID cache with automatic TTL pruning to block replay attacks."""

    def __init__(self, ttl_seconds: int = 360, max_entries: int = 8192) -> None:
        self._ttl = max(30, int(ttl_seconds))
        self._max_entries = max(256, int(max_entries))
        self._seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def check_and_record(self, msg_id: str, now_ts: float | None = None) -> bool:
        """Return True if msg_id is fresh (and record it); return False if it is a replay."""
        mid = (msg_id or "").strip()
        if not mid or len(mid) > 128:
            return False
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            if len(self._seen) >= self._max_entries:
                cutoff = now - self._ttl
                self._seen = {k: v for k, v in self._seen.items() if v > cutoff}
            exp = self._seen.get(mid)
            if exp is not None and exp > (now - self._ttl):
                return False
            self._seen[mid] = now
            return True


def _pad_to_bucket(raw_json_bytes: bytes) -> bytes:
    """Pad UTF-8 JSON bytes into a fixed size bucket so packet lengths don't leak traffic type."""
    cur = len(raw_json_bytes)
    target = 0
    for b in _SIZE_BUCKETS:
        if cur + 24 <= b:
            target = b
            break
    if target == 0:
        # Above 128 KB, round up to next 64 KB multiple
        step = 65536
        target = ((cur + 24 + step - 1) // step) * step
    pad_len = max(16, target - cur - 16)
    # Random hex padding inside the inner JSON envelope (encrypted, never visible on the wire)
    pad_str = secrets.token_hex((pad_len + 1) // 2)[:pad_len]
    # Splice `"_pad":"..."` right before the closing `}` of the JSON object
    if raw_json_bytes.endswith(b"}"):
        return raw_json_bytes[:-1] + f',"_pad":"{pad_str}"}}'.encode("utf-8")
    return raw_json_bytes


def _tunnel_aad(sender_id: str, recipient_id: str, msg_id: str, ts: str) -> bytes:
    return f"{PQC_TUNNEL_VERSION}|{sender_id}|{recipient_id}|{msg_id}|{ts}".encode("utf-8")


def _tunnel_sign_canonical(header: dict[str, str], envelope: dict[str, str]) -> bytes:
    obj = {
        "v": header["v"],
        "sender_id": header["sender_id"],
        "recipient_id": header["recipient_id"],
        "msg_id": header["msg_id"],
        "ts": header["ts"],
        "suite": envelope.get("suite", ""),
        "kem_ct_b64": envelope.get("kem_ct_b64", ""),
        "nonce_b64": envelope.get("nonce_b64", ""),
        "ciphertext_b64": envelope.get("ciphertext_b64", ""),
    }
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def pqc_tunnel_seal(
    sender_identity: Any,
    *,
    recipient_id: str,
    recipient_mlkem768_pub_b64: str,
    inner_route: str,
    inner_payload: dict[str, Any],
) -> dict[str, Any]:
    """Encrypt + bucket-pad + hybrid-sign any P2P route & payload into an opaque ML-KEM-768 + AES-256-GCM envelope."""
    _require_pqc()
    ek_bytes = base64.b64decode(str(recipient_mlkem768_pub_b64).encode("ascii"))
    msg_id = uuid.uuid4().hex
    ts = datetime.now(timezone.utc).isoformat()
    header = {
        "v": PQC_TUNNEL_VERSION,
        "sender_id": str(sender_identity.node_id),
        "recipient_id": str(recipient_id),
        "msg_id": msg_id,
        "ts": ts,
    }
    aad = _tunnel_aad(header["sender_id"], header["recipient_id"], msg_id, ts)
    inner_raw = json.dumps(
        {"route": str(inner_route), "payload": inner_payload},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    padded_inner = _pad_to_bucket(inner_raw)
    envelope = mlkem768_seal(ek_bytes, padded_inner, aad=aad)
    sig_blob = sender_identity.sign_hybrid(_tunnel_sign_canonical(header, envelope))
    out: dict[str, Any] = dict(header)
    out["envelope"] = envelope
    out.update(sig_blob)
    return out


def pqc_tunnel_open(
    my_identity: Any,
    msg: dict[str, Any],
    *,
    expected_sender_pub_b64: str,
    expected_sender_mldsa65_pub_b64: str = "",
    replay_guard: ReplayGuard | None = None,
    max_skew_sec: int = 300,
) -> tuple[str, dict[str, Any]]:
    """Verify anti-replay, recipient binding, hybrid Ed25519+ML-DSA-65 signature, and decrypt an opaque PQC envelope."""
    _require_pqc()
    if not isinstance(msg, dict) or msg.get("v") != PQC_TUNNEL_VERSION:
        raise PermissionError("Invalid or unsupported PQC tunnel envelope version.")
    sender_id = str(msg.get("sender_id") or "").strip()
    recipient_id = str(msg.get("recipient_id") or "").strip()
    msg_id = str(msg.get("msg_id") or "").strip()
    ts = str(msg.get("ts") or "").strip()
    envelope = msg.get("envelope")
    if not sender_id or not msg_id or not ts or not isinstance(envelope, dict):
        raise PermissionError("Malformed PQC tunnel envelope.")
    if recipient_id != str(my_identity.node_id):
        raise PermissionError("PQC tunnel recipient_id mismatch (possible reflection/redirect attack).")

    # Timestamp skew check (blocks stale replays)
    try:
        msg_dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        skew = abs((datetime.now(timezone.utc) - msg_dt).total_seconds())
    except Exception as exc:
        raise PermissionError(f"Invalid PQC tunnel timestamp: {exc}") from exc
    if skew > max_skew_sec:
        raise PermissionError(f"PQC tunnel message timestamp skew too large ({int(skew)}s > {max_skew_sec}s).")

    # Encrypt-then-Sign: verify hybrid Ed25519 + ML-DSA-65 signature BEFORE decrypting!
    header = {
        "v": PQC_TUNNEL_VERSION,
        "sender_id": sender_id,
        "recipient_id": recipient_id,
        "msg_id": msg_id,
        "ts": ts,
    }
    canonical = _tunnel_sign_canonical(header, envelope)
    sig_b64 = str(msg.get("signature_b64") or "")
    pqc_sig_b64 = str(msg.get("pqc_signature_b64") or "")
    if not my_identity.verify_hybrid(
        expected_sender_pub_b64,
        canonical,
        sig_b64,
        mldsa65_public_key_b64=expected_sender_mldsa65_pub_b64,
        pqc_signature_b64=pqc_sig_b64,
    ):
        raise PermissionError("PQC tunnel hybrid cryptographic signature verification FAILED.")

    # Anti-replay check AFTER signature verification (prevents unauthenticated DoS filling replay cache)
    if replay_guard is not None and not replay_guard.check_and_record(msg_id):
        raise PermissionError("PQC tunnel replay detected: duplicate msg_id rejected.")

    # Decrypt ML-KEM-768 + AES-256-GCM bound to AAD
    aad = _tunnel_aad(sender_id, recipient_id, msg_id, ts)
    try:
        plain_bytes = my_identity.pqc_open_from_peer(envelope, aad=aad)
    except Exception as exc:
        raise PermissionError(f"PQC tunnel AEAD decryption failed (tampered ciphertext): {exc}") from exc

    inner = json.loads(plain_bytes.decode("utf-8"))
    if not isinstance(inner, dict) or not isinstance(inner.get("route"), str):
        raise PermissionError("Malformed inner PQC tunnel payload.")
    payload = inner.get("payload")
    return inner["route"], payload if isinstance(payload, dict) else {}
