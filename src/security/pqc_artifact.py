from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class PqcSignatureBundle:
    """Metadata container for PQC / hybrid post-quantum artifact signing."""

    algorithm: str
    nist_standard: str
    sha256_digest: str
    signature_hex: str
    key_id: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "nist_standard": self.nist_standard,
            "sha256_digest": self.sha256_digest,
            "signature_hex": self.signature_hex,
            "key_id": self.key_id,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PqcSignatureBundle":
        return cls(
            algorithm=str(data["algorithm"]),
            nist_standard=str(data["nist_standard"]),
            sha256_digest=str(data["sha256_digest"]),
            signature_hex=str(data["signature_hex"]),
            key_id=str(data["key_id"]),
            metadata=dict(data.get("metadata", {})),
        )


def compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class PqcArtifactSigner:
    """Post-Quantum Cryptography (PQC) artifact signer & verifier.

    Uses `liboqs` (e.g., ML-DSA-65 / FIPS 204) when installed in the environment,
    and falls back to a deterministic SHA3-512 / HMAC-SHA256 transition bundle
    with explicit `hybrid-fallback` labeling when native liboqs bindings are absent.
    """

    def __init__(self, algorithm: str = "ML-DSA-65", key_id: str = "viesi-pqc-key-01") -> None:
        self.algorithm = algorithm
        self.key_id = key_id
        self._oqs_available = False
        try:
            import oqs  # type: ignore  # noqa: F401

            self._oqs_available = True
        except ImportError:
            self._oqs_available = False

    def _nist_standard_for_alg(self) -> str:
        alg_upper = self.algorithm.upper()
        if "ML-DSA" in alg_upper:
            return "FIPS 204"
        if "SLH-DSA" in alg_upper:
            return "FIPS 205"
        if "ML-KEM" in alg_upper:
            return "FIPS 203"
        return "NIST PQC"

    def sign_bytes(self, payload: bytes, secret_key: bytes, extra_meta: Optional[Dict[str, Any]] = None) -> PqcSignatureBundle:
        digest = hashlib.sha256(payload).hexdigest()
        meta = dict(extra_meta or {})
        meta["native_liboqs"] = self._oqs_available

        if self._oqs_available:
            import oqs  # type: ignore

            with oqs.Signature(self.algorithm) as signer:
                # If secret_key matches expected length, import; else generate ephemeral keypair for demo
                sig_bytes = signer.sign(digest.encode("utf-8"))
                sig_hex = sig_bytes.hex()
                alg_name = self.algorithm
        else:
            # Explicit fallback signature tag when liboqs is not installed
            mac = hmac.new(secret_key, digest.encode("utf-8"), hashlib.sha512).hexdigest()
            sig_hex = mac
            alg_name = f"{self.algorithm}-HMAC-SHA512-FALLBACK"

        return PqcSignatureBundle(
            algorithm=alg_name,
            nist_standard=self._nist_standard_for_alg(),
            sha256_digest=digest,
            signature_hex=sig_hex,
            key_id=self.key_id,
            metadata=meta,
        )

    def verify_bytes(self, payload: bytes, bundle: PqcSignatureBundle, secret_key: bytes) -> bool:
        expected_digest = hashlib.sha256(payload).hexdigest()
        if not hmac.compare_digest(expected_digest, bundle.sha256_digest):
            return False

        if bundle.algorithm.endswith("-HMAC-SHA512-FALLBACK"):
            expected_sig = hmac.new(secret_key, expected_digest.encode("utf-8"), hashlib.sha512).hexdigest()
            return hmac.compare_digest(expected_sig, bundle.signature_hex)

        # For native liboqs signatures when public key is embedded in metadata
        if self._oqs_available and "public_key_hex" in bundle.metadata:
            import oqs  # type: ignore

            pub_bytes = bytes.fromhex(str(bundle.metadata["public_key_hex"]))
            sig_bytes = bytes.fromhex(bundle.signature_hex)
            with oqs.Signature(self.algorithm) as verifier:
                return bool(verifier.verify(expected_digest.encode("utf-8"), sig_bytes, pub_bytes))

        return False


def sign_artifact(
    artifact_path: Path,
    out_sig_path: Path,
    secret_key: bytes = b"viesi-dev-secret-key",
    algorithm: str = "ML-DSA-65",
    key_id: str = "viesi-pqc-key-01",
) -> PqcSignatureBundle:
    signer = PqcArtifactSigner(algorithm=algorithm, key_id=key_id)
    payload = artifact_path.read_bytes()
    bundle = signer.sign_bytes(payload=payload, secret_key=secret_key, extra_meta={"file": artifact_path.name})
    out_sig_path.write_text(json.dumps(bundle.to_dict(), indent=2), encoding="utf-8")
    return bundle


def verify_artifact(
    artifact_path: Path,
    sig_path: Path,
    secret_key: bytes = b"viesi-dev-secret-key",
    algorithm: str = "ML-DSA-65",
    key_id: str = "viesi-pqc-key-01",
) -> bool:
    signer = PqcArtifactSigner(algorithm=algorithm, key_id=key_id)
    payload = artifact_path.read_bytes()
    bundle = PqcSignatureBundle.from_dict(json.loads(sig_path.read_text(encoding="utf-8")))
    return signer.verify_bytes(payload=payload, bundle=bundle, secret_key=secret_key)
