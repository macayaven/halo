import hashlib
import io
import json
import tarfile

import pytest
from deploy.baseten import fetch_halo_runtime as runtime


def descriptor(data):
    return {"digest": "sha256:" + hashlib.sha256(data).hexdigest(), "size": len(data)}


def runtime_layer():
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name, body in (("opt/plugin.py", b"verified plugin\n"), ("../../unwanted", b"unwanted")):
            member = tarfile.TarInfo(name)
            member.size = len(body)
            tar.addfile(member, io.BytesIO(body))
    return archive.getvalue()


def test_fetch_creates_a_private_bundle_and_rejects_digest_mismatch(tmp_path, monkeypatch):
    blob = runtime_layer()
    layer = descriptor(blob)
    manifest = json.dumps({"mediaType": runtime.MANIFEST_TYPE, "layers": [layer]}).encode()
    monkeypatch.setattr(runtime, "IMAGE_DIGEST", descriptor(manifest)["digest"])
    monkeypatch.setattr(runtime, "RUNTIME_LAYERS", {layer["digest"]: ("opt/plugin.py",)})
    objects = {
        f"token/?service=public.ecr.aws&scope=repository:{runtime.REPOSITORY}:pull": b'{"token":"test-only"}',
        f"v2/{runtime.REPOSITORY}/manifests/{runtime.IMAGE_DIGEST}": manifest,
        f"v2/{runtime.REPOSITORY}/blobs/{layer['digest']}": blob,
    }
    monkeypatch.setattr(runtime, "fetch", lambda path, **kwargs: objects[path])

    output = tmp_path / "assets"
    runtime.create_runtime_assets(output)
    assert output.stat().st_mode & 0o777 == 0o700
    assert (output / "plugin.py").read_bytes() == b"verified plugin\n"
    assert (output / "prepare_vllm.py").is_file()
    assert not (tmp_path / "unwanted").exists()

    objects[f"v2/{runtime.REPOSITORY}/blobs/{layer['digest']}"] = blob[:-1] + bytes([blob[-1] ^ 1])
    failed_output = tmp_path / "failed"
    with pytest.raises(ValueError, match="Digest mismatch"):
        runtime.create_runtime_assets(failed_output)
    assert not failed_output.exists()


def test_fetch_preserves_existing_directory_without_contacting_registry(tmp_path, monkeypatch):
    output = tmp_path / "assets"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("existing")
    monkeypatch.setattr(runtime, "fetch", lambda *a, **k: pytest.fail("Registry contacted for occupied output"))

    with pytest.raises(FileExistsError):
        runtime.create_runtime_assets(output)
    assert list(output.iterdir()) == [marker]
    assert marker.read_text() == "existing"


def test_prepare_overlay_patches_copies_and_preserves_installed_source(tmp_path, monkeypatch):
    # The overlay check alone requires POSIX fcntl.
    from deploy.baseten.runtime_bootstrap.prepare_vllm import prepare_overlay  # noqa: PLC0415

    installed = tmp_path / "packages" / "vllm"
    installed.mkdir(parents=True)
    unchanged = installed / "__init__.py"
    unchanged.write_text("")
    target = installed / "renderer.py"
    target.write_text("HARMONY = True\n")
    target.chmod(0o400)
    monkeypatch.syspath_prepend(str(installed.parent))

    patch_dir = tmp_path / "patch"
    patch_dir.mkdir()
    patch = patch_dir / "patch_vllm_source.py"
    patch.write_text(
        "from importlib.util import find_spec\n"
        "from pathlib import Path\n"
        "import sys\n"
        "from types import SimpleNamespace\n"
        'EDITS = [SimpleNamespace(path="renderer.py")]\n'
        'if __name__ == "__main__":\n'
        '    package = Path(next(iter(find_spec("vllm").submodule_search_locations)))\n'
        '    target = package / "renderer.py"\n'
        '    if "--verify" not in sys.argv:\n'
        '        target.write_text("HARMONY = False\\n")\n'
        '    assert target.read_text() == "HARMONY = False\\n"\n'
    )
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    prepare_overlay(patch, overlay)
    prepare_overlay(patch, overlay)
    assert target.read_text() == "HARMONY = True\n"
    assert (overlay / "vllm" / "renderer.py").read_text() == "HARMONY = False\n"
    assert not (overlay / "vllm" / "renderer.py").is_symlink()
    assert (overlay / "vllm" / "__init__.py").resolve() == unchanged
