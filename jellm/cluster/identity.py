"""Hybrid Post-Quantum Cryptographic Node Identity for jelMesh clustering.

Combines classical Ed25519 with NIST-standardized Post-Quantum Cryptography:
  - NIST FIPS 204 (ML-DSA-65): Hybrid post-quantum digital signatures
  - NIST FIPS 203 (ML-KEM-768): Post-quantum key encapsulation for sealed peer payloads

Existing Ed25519 node_identity.json files are seamlessly upgraded in place (preserving
node_id and all existing peer trust relationships & signed .kpkg packs).
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from ..paths import CLUSTER_DIR, ensure_directories
from .pqc import (
    PQC_AVAILABLE,
    PQC_STANDARDS,
    PQC_SUITE_NAME,
    mldsa65_keygen,
    mldsa65_sign,
    mldsa65_verify,
    mlkem768_keygen,
    mlkem768_open,
    mlkem768_seal,
)


class NodeIdentity:
    def __init__(self, cluster_dir: Path = CLUSTER_DIR) -> None:
        ensure_directories()
        self.cluster_dir = cluster_dir
        self.cluster_dir.mkdir(parents=True, exist_ok=True)
        self.key_path = self.cluster_dir / "node_identity.json"
        (
            self._private_key,
            self.public_key_b64,
            self.node_id,
            self._mldsa65_sk,
            self.mldsa65_public_key_b64,
            self._mlkem768_dk,
            self.mlkem768_public_key_b64,
        ) = self._load_or_create()

    def _load_or_create(self) -> tuple[Ed25519PrivateKey, str, str, bytes, str, bytes, str]:
        data: dict[str, Any] = {}
        dirty = False
        priv: Ed25519PrivateKey | None = None
        pub_b64 = ""
        node_id = ""

        if self.key_path.exists():
            try:
                data = json.loads(self.key_path.read_text(encoding="utf-8"))
                priv_raw = base64.b64decode(data["private_key_b64"])
                priv = Ed25519PrivateKey.from_private_bytes(priv_raw)
                pub_b64 = str(data["public_key_b64"])
                node_id = str(data["node_id"])
            except Exception:
                data = {}
                priv = None

        if priv is None:
            priv = Ed25519PrivateKey.generate()
            priv_raw = priv.private_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PrivateFormat.Raw,
                encryption_algorithm=serialization.NoEncryption(),
            )
            pub_raw = priv.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )
            pub_b64 = base64.b64encode(pub_raw).decode("ascii")
            node_id = "jellm-" + hashlib.sha256(pub_raw).hexdigest()[:16]
            data["node_id"] = node_id
            data["public_key_b64"] = pub_b64
            data["private_key_b64"] = base64.b64encode(priv_raw).decode("ascii")
            dirty = True

        # Upgrade seamlessly with NIST FIPS 204 (ML-DSA-65) + FIPS 203 (ML-KEM-768) keys
        mldsa_sk = b""
        mldsa_pk_b64 = ""
        mlkem_dk = b""
        mlkem_ek_b64 = ""
        if PQC_AVAILABLE:
            if data.get("mldsa65_private_key_b64") and data.get("mldsa65_public_key_b64"):
                try:
                    mldsa_sk = base64.b64decode(data["mldsa65_private_key_b64"])
                    mldsa_pk_b64 = str(data["mldsa65_public_key_b64"])
                except Exception:
                    mldsa_sk = b""
            if not mldsa_sk:
                pk, sk = mldsa65_keygen()
                mldsa_sk = sk
                mldsa_pk_b64 = base64.b64encode(pk).decode("ascii")
                data["mldsa65_public_key_b64"] = mldsa_pk_b64
                data["mldsa65_private_key_b64"] = base64.b64encode(sk).decode("ascii")
                dirty = True

            if data.get("mlkem768_private_key_b64") and data.get("mlkem768_public_key_b64"):
                try:
                    mlkem_dk = base64.b64decode(data["mlkem768_private_key_b64"])
                    mlkem_ek_b64 = str(data["mlkem768_public_key_b64"])
                except Exception:
                    mlkem_dk = b""
            if not mlkem_dk:
                ek, dk = mlkem768_keygen()
                mlkem_dk = dk
                mlkem_ek_b64 = base64.b64encode(ek).decode("ascii")
                data["mlkem768_public_key_b64"] = mlkem_ek_b64
                data["mlkem768_private_key_b64"] = base64.b64encode(dk).decode("ascii")
                dirty = True

        if dirty:
            data["pqc_suite"] = PQC_SUITE_NAME if PQC_AVAILABLE else "Ed25519"
            self.key_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        return priv, pub_b64, node_id, mldsa_sk, mldsa_pk_b64, mlkem_dk, mlkem_ek_b64

    @property
    def pqc_enabled(self) -> bool:
        return bool(PQC_AVAILABLE and self._mldsa65_sk and self._mlkem768_dk)

    def sign(self, payload: bytes) -> str:
        sig = self._private_key.sign(payload)
        return base64.b64encode(sig).decode("ascii")

    def sign_pqc(self, payload: bytes) -> str:
        """Sign payload using NIST FIPS 204 ML-DSA-65."""
        if not self.pqc_enabled:
            return ""
        return base64.b64encode(mldsa65_sign(self._mldsa65_sk, payload)).decode("ascii")

    def sign_hybrid(self, payload: bytes) -> dict[str, str]:
        """Return dual Hybrid PQC signatures: classical Ed25519 + NIST FIPS 204 ML-DSA-65."""
        out = {"signature_b64": self.sign(payload)}
        if self.pqc_enabled:
            out["pqc_signature_b64"] = self.sign_pqc(payload)
        return out

    @staticmethod
    def verify(public_key_b64: str, payload: bytes, signature_b64: str) -> bool:
        try:
            pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key_b64))
            pub.verify(base64.b64decode(signature_b64), payload)
            return True
        except Exception:
            return False

    @staticmethod
    def verify_pqc(mldsa65_public_key_b64: str, payload: bytes, pqc_signature_b64: str) -> bool:
        if not (PQC_AVAILABLE and mldsa65_public_key_b64 and pqc_signature_b64):
            return False
        try:
            pk = base64.b64decode(mldsa65_public_key_b64)
            sig = base64.b64decode(pqc_signature_b64)
            return mldsa65_verify(pk, payload, sig)
        except Exception:
            return False

    @classmethod
    def verify_hybrid(
        cls,
        public_key_b64: str,
        payload: bytes,
        signature_b64: str,
        *,
        mldsa65_public_key_b64: str = "",
        pqc_signature_b64: str = "",
        require_pqc: bool = False,
    ) -> bool:
        """Verify classical Ed25519 AND NIST FIPS 204 ML-DSA-65 (anti-downgrade whenever PQC key is present)."""
        if not cls.verify(public_key_b64, payload, signature_b64):
            return False
        has_pqc_key = bool(mldsa65_public_key_b64)
        if require_pqc or has_pqc_key:
            if not (mldsa65_public_key_b64 and pqc_signature_b64):
                return False
            return cls.verify_pqc(mldsa65_public_key_b64, payload, pqc_signature_b64)
        return True

    def pqc_seal_for_peer(self, peer_mlkem768_pub_b64: str, plaintext: bytes, *, aad: bytes = b"jelsi-pqc-kem-v1") -> dict[str, str]:
        """Seal bytes to a remote peer's NIST FIPS 203 ML-KEM-768 encapsulation key + AES-256-GCM."""
        return mlkem768_seal(base64.b64decode(peer_mlkem768_pub_b64), plaintext, aad=aad)

    def pqc_open_from_peer(self, envelope: dict[str, Any], *, aad: bytes = b"jelsi-pqc-kem-v1") -> bytes:
        """Open a NIST FIPS 203 ML-KEM-768 + AES-256-GCM envelope using this node's decapsulation key."""
        if not self._mlkem768_dk:
            raise RuntimeError("ML-KEM-768 decapsulation key unavailable on this node.")
        return mlkem768_open(self._mlkem768_dk, envelope, aad=aad)

    def public_info(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "public_key_b64": self.public_key_b64,
            "mldsa65_public_key_b64": self.mldsa65_public_key_b64,
            "mlkem768_public_key_b64": self.mlkem768_public_key_b64,
            "pqc_enabled": self.pqc_enabled,
            "algorithm": PQC_SUITE_NAME if self.pqc_enabled else "Ed25519",
            "pqc_standards": list(PQC_STANDARDS) if self.pqc_enabled else [],
        }
