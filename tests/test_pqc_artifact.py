from __future__ import annotations

from pathlib import Path
from src.security.pqc_artifact import sign_artifact, verify_artifact


def test_pqc_sign_and_verify(tmp_path: Path) -> None:
    artifact = tmp_path / "benchmark_results.json"
    sig_file = tmp_path / "benchmark_results.json.pqc.json"
    artifact.write_text('{"status": "ok"}', encoding="utf-8")

    key = b"test-secret-key-for-viesi"
    bundle = sign_artifact(artifact, sig_file, secret_key=key)
    assert bundle.sha256_digest
    assert verify_artifact(artifact, sig_file, secret_key=key) is True

    # Tamper with artifact and confirm verification fails
    artifact.write_text('{"status": "tampered"}', encoding="utf-8")
    assert verify_artifact(artifact, sig_file, secret_key=key) is False
