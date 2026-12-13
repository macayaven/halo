"""Build PiGuard Truss runtime assets from the pinned public Halo image."""

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REGISTRY = "https://public.ecr.aws"
REPOSITORY = "whitecircle/halo"
IMAGE_DIGEST = "sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
MANIFEST_TYPE = "application/vnd.docker.distribution.manifest.v2+json"
RUNTIME_LAYERS = {
    "sha256:caff95f5c593b8e6a31085961789272cfcb5632e98ba2eede893a67b6928fc93": (
        "opt/halo-license/APACHE-2.0.txt",
        "opt/halo-license/LICENSE",
    ),
    "sha256:54d52878101508b4fd19b6f768414426dcbc4e3fd752fcee4642016bcd7956a0": (
        "opt/halo/engine_source_patch.py",
        "opt/halo/patch_vllm_source.py",
    ),
    "sha256:e792b9f9410e23c9688df02245b3e427757f13d24ccb6729142f98df50a7df60": (
        "opt/vllm_patches/vllm_topp_split_guard_patch.py",
    ),
    "sha256:f7c4897cc355b3ab7890af866c7af44aa6f0fa4b66bac18d4cdabeb5182ea578": ("opt/gpt_oss_text_tool_parser.py",),
    "sha256:c877e711a0f7f75a01f342cbfcfc0c405e8b4274524d578a5297bbd28321c65e": ("opt/gpt_oss_reasoning_parser.py",),
    "sha256:a8d58d9cdccff1d8a889f9e006b94ae2e94a2dbf65632614135f80f3f8f9d553": (
        "opt/vllm_patches/sitecustomize.py",
        "opt/vllm_patches/vllm_image_identity_patch.py",
        "opt/vllm_patches/vllm_layerwise_reload_patch.py",
        "opt/vllm_patches/vllm_reasoning_forced_end_patch.py",
        "opt/vllm_patches/vllm_thinking_budget_completion_patch.py",
        "opt/vllm_patches/vllm_weight_transfer_reinit_patch.py",
    ),
}


def fetch(path, *, max_bytes, token=None):
    request = Request(f"{REGISTRY}/{path}", headers={"Accept": MANIFEST_TYPE})
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urlopen(request, timeout=30) as response:
            data = response.read(max_bytes + 1)
    except HTTPError as error:
        raise ValueError(f"Public Halo registry returned HTTP {error.code}") from None
    except (URLError, TimeoutError):
        raise ValueError("Could not reach the public Halo registry") from None
    if len(data) > max_bytes:
        raise ValueError("Public Halo registry response exceeded the expected size")
    return data


def verify(data, expected_digest):
    if "sha256:" + hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError(f"Digest mismatch for {expected_digest}")


def extract_blob(data, paths, output):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for path in paths:
            member = archive.getmember(path)
            if not member.isfile() or member.size > 200_000:
                raise ValueError(f"Unexpected Halo archive member {path}")
            target = output / path.removeprefix("opt/")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)


def create_runtime_assets(output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"Create the parent directory first: {output.parent}")

    access = json.loads(fetch(f"token/?service=public.ecr.aws&scope=repository:{REPOSITORY}:pull", max_bytes=32_000))
    token = access["token"]
    manifest_bytes = fetch(f"v2/{REPOSITORY}/manifests/{IMAGE_DIGEST}", max_bytes=128_000, token=token)
    verify(manifest_bytes, IMAGE_DIGEST)
    manifest = json.loads(manifest_bytes)
    if manifest["mediaType"] != MANIFEST_TYPE:
        raise ValueError("Unexpected Halo image manifest format")
    sizes = {layer["digest"]: layer["size"] for layer in manifest["layers"]}

    with tempfile.TemporaryDirectory(prefix="halo-assets-", dir=output.parent) as temp:
        staging = Path(temp) / "assets"
        staging.mkdir(mode=0o700)
        for digest, paths in RUNTIME_LAYERS.items():
            size = sizes.get(digest)
            if type(size) is not int or not 1 <= size <= 100_000:
                raise ValueError(f"Missing or unexpectedly large layer {digest}")
            blob = fetch(f"v2/{REPOSITORY}/blobs/{digest}", max_bytes=size, token=token)
            verify(blob, digest)
            extract_blob(blob, paths, staging)
        bootstrap = Path(__file__).with_name("runtime_bootstrap")
        for name in ("prepare_vllm.py", "PROVENANCE.md"):
            shutil.copyfile(bootstrap / name, staging / name)

        # Claim the final name exclusively before publishing the complete directory.
        output.mkdir(mode=0o700)
        try:
            staging.rename(output)
        except OSError:
            output.rmdir()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True, help="New private directory for --runtime-assets")
    args = parser.parse_args()
    try:
        create_runtime_assets(args.output)
    except (ValueError, KeyError, OSError, tarfile.TarError) as error:
        parser.error(str(error))
    sys.stdout.write(f"Halo runtime assets ready: {args.output.absolute()}\n")


if __name__ == "__main__":
    main()
