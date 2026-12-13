from pathlib import Path
import json

import pytest

from piguard.cli.verify_claim_rows import verify

ROOT = Path(__file__).resolve().parents[3] / "piguard/results"


def test_released_claims_recompute_from_unique_episode_rows(tmp_path):
    table = ROOT / "claim-table.json"
    outcomes = ROOT / "episode-outcomes.jsonl"
    summary = verify(table, outcomes)
    assert summary["rows"] == 2310
    assert summary["unknown_critical_history"] == 306
    lines = outcomes.read_text().splitlines()
    changed = json.loads(lines[0])
    changed["solved"] = not changed["solved"]
    corrupt = tmp_path / "outcomes.jsonl"
    corrupt.write_text("\n".join([json.dumps(changed), *lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="Hard solves"):
        verify(table, corrupt)
    corrupt.write_text("\n".join([*lines, lines[0]]) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        verify(table, corrupt)
