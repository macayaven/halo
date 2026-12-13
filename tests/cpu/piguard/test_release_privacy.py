"""Private-release audit conformance uses inert marker text and a temporary git repository."""
import gzip
import io
import subprocess
import tarfile

from piguard.cli.release_privacy import audit_history, inspect_content


def test_nested_members_are_checked():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        payload = gzip.compress(b"restricted-example")
        member = tarfile.TarInfo("notes.txt.gz")
        member.size = len(payload)
        tf.addfile(member, io.BytesIO(payload))
    assert inspect_content("evidence.tgz", buf.getvalue(), markers=(b"restricted-example",)) == {"marker": 1}


def test_removed_non_tip_content_is_checked(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()
    git("init", "-q")
    git("-c", "user.name=Test", "-c", "user.email=tester@localhost", "commit", "-qm", "base", "--allow-empty")
    base = git("rev-parse", "HEAD")
    path = tmp_path / "example.txt"
    path.write_text("restricted-example")
    git("add", "example.txt")
    git("-c", "user.name=Test", "-c", "user.email=tester@localhost", "commit", "-qm", "sample")
    path.write_text("cleared")
    git("add", "example.txt")
    git("-c", "user.name=Test", "-c", "user.email=tester@localhost", "commit", "-qm", "replacement")
    assert audit_history(tmp_path, base, "HEAD", markers=(b"restricted-example",))["findings"] == {"marker": 1}


def test_archive_member_name_is_also_reviewed():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        entry = tarfile.TarInfo("notes/restricted-example.txt")
        archive.addfile(entry, io.BytesIO())
    assert inspect_content("evidence.tar", buf.getvalue(), markers=(b"restricted-example",)) == {"member_name_marker": 1}


def test_vault_reference_matches_vault_names_with_spaces():
    sample = b"op://Agent " + b"Runtime/item/field"
    assert inspect_content("note.txt", sample)["vault_reference"] == 1
