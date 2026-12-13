"""CPU unit tests for secret-scrubbing coding agent trajectory exporter."""

from __future__ import annotations

import tarfile
from pathlib import Path

from piguard.cli.export_trajectories import audit_clean_text, export_trajectories, scrub_text


def test_scrub_text_and_audit_remove_tokens_urls_and_env_literals() -> None:
    sample = (
        "HF=hf_AbCdEfGhIjKlMnOpQrStUvWxYz "
        "Header: Bearer superSecretBearerTokenValue123456 "
        "Tailnet: https://atlas.tailnet-demo." "ts.net:27420/mcp "
        "OPENAI_API_KEY=sk-proj-" "VeryFakeOpenAIKey987654321 "
        "Literal: CUSTOM_LITERAL_SECRET_9999"
    )
    cleaned, n = scrub_text(sample, literal_secrets=["CUSTOM_LITERAL_SECRET_9999"])
    assert n >= 5
    assert "hf_AbCdEfGhIjKl" not in cleaned
    assert "superSecretBearerTokenValue" not in cleaned
    assert ".ts.net" not in cleaned
    assert "sk-proj-VeryFakeOpenAIKey" not in cleaned
    assert "CUSTOM_LITERAL_SECRET_9999" not in cleaned
    assert audit_clean_text(cleaned, literal_secrets=["CUSTOM_LITERAL_SECRET_9999"]) == []


def test_export_trajectories_creates_clean_archive(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('WHITECIRCLE_API_KEY="wc_live_test_secret_token_abc123"\n', encoding="utf-8")

    src = tmp_path / "session.jsonl"
    src.write_text(
        '{"msg": "ran with wc_live_test_secret_token_abc123 and hf_DemoTokenValue123456789"}\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "clean"
    archive = tmp_path / "trajectories.tar.gz"
    summary = export_trajectories(
        sources=[("main_session", src)],
        out_dir=out_dir,
        archive_path=archive,
        env_files=[env_file],
        environ={},
    )
    assert summary["audit_passed"] is True
    assert summary["redactions_applied"] >= 2
    assert archive.is_file()

    clean_text = (out_dir / "main_session.jsonl").read_text(encoding="utf-8")
    assert "wc_live_test_secret_token_abc123" not in clean_text
    assert "hf_DemoTokenValue" not in clean_text

    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()
        assert "trajectories/main_session.jsonl" in names
