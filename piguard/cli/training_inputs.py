"""Portable CPU input preflight for the two published Halo recipes."""
import hashlib
import json
import re
from pathlib import Path

import yaml

from piguard.cli.materialize_training_inputs import DEFAULT_LOCK, canonical_line, parse_lock

ROOT = Path(__file__).resolve().parents[2]


def verify_inputs(recipe, directory):
    base = recipe["base_revision"]
    if not re.fullmatch(r"[a-f0-9]{40}", base):
        raise ValueError("A pinned base revision is required")
    entries = {item.repo: item for item in parse_lock(json.loads(DEFAULT_LOCK.read_bytes()))}
    inputs = []
    for stage in recipe["stages"]:
        trainer = ROOT / (stage["trainer"].replace(".", "/") + ".py")
        if not trainer.is_file():
            raise FileNotFoundError(trainer)
        config = yaml.safe_load((ROOT / stage["config"]).read_text())
        dataset, = config["dataset"]
        item = entries[dataset.removesuffix("@train")]
        if stage.get("revision", item.revision) != item.revision or stage.get("sha256", item.source_sha256) != item.source_sha256:
            raise ValueError(f"Dataset pin mismatch for {stage['name']}")
        path = (directory / item.output).resolve(strict=True)
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"Training file outside input directory for {stage['name']}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item.output_sha256:
                raise ValueError(f"Input digest mismatch for {stage['name']}")
            stream.seek(0)
            ordered = hashlib.sha256()
            count = 0
            for line in stream:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Invalid record in {stage['name']}")
                ordered.update(canonical_line(row))
                count += 1
        if count != item.rows or (item.ordered_sha256 and ordered.hexdigest() != item.ordered_sha256):
            raise ValueError(f"Ordered records mismatch for {stage['name']}")
        inputs.append((stage, config, path))
    return inputs
