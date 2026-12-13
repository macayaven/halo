"""Package only the companion's Python runtime, without host or account metadata."""

import argparse
import gzip
import io
import tarfile
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
MODULES = {
    "bench": "_isolation _supervisor _worker board clock peripherals proxies runner safety scenario static_check",
    "bringup": (
        "breadboard cli freenove hardware_pi pairing shuttle_build shuttle_hardware shuttle_io "
        "shuttle_runner shuttle_verifier verifier wiring_notes"
    ),
    "environment": "logic",
    "tasks": "blind_challenge contamination generator hard_generator",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    files = ["piguard/__init__.py", "verifier_engine.py", "project_requirements.py"]
    for package, names in MODULES.items():
        files.extend(f"piguard/{package}/{module}.py" for module in ["__init__", *names.split()])
    with (
        args.archive.open("xb") as target,
        gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for name in sorted(files):
            source = STUDIO / name
            if source.resolve() != source or not source.is_file():
                parser.error(f"Missing regular companion source file {name}")
            data = source.read_bytes()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


if __name__ == "__main__":
    main()
