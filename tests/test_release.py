"""Release checks use an isolated inventory with real project files."""

from __future__ import annotations

import hashlib
import shutil
import stat
import struct
import subprocess
import sys
from io import BytesIO
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import pytest

from tools import evidence


def trial(tmp_path):
    names = ("LICENSE", "README.md", "results/audit/deployment.json")
    data = {}
    for key in names:
        dest = tmp_path / key
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(evidence.ROOT / key, dest)
        data[key] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (tmp_path / evidence.MANIFEST).write_text("".join(f"{data[k]}  {k}\n" for k in names))
    return data


def test_release_round_trip_and_corruption(tmp_path):
    data = trial(tmp_path)
    assert evidence.check(tmp_path) == (data, 3)
    assert evidence.check(tmp_path, evidence_only=True) == (data, 1)
    a, b = tmp_path / "first.zip", tmp_path / "second.zip"
    evidence.make_zip(a, tmp_path, data)
    evidence.make_zip(b, tmp_path, data)
    assert a.read_bytes() == b.read_bytes()
    assert evidence.inspect_zip(a, tmp_path, data) == evidence.digest(b)
    pin = evidence.digest(tmp_path / evidence.MANIFEST)
    assert evidence.verify_zip(a, pin) == len(data)
    with pytest.raises(FileExistsError):
        evidence.make_zip(a, tmp_path, data)
    with ZipFile(b, "a") as z:
        z.writestr("extra.txt", "not part of the release")
    with pytest.raises(ValueError):
        evidence.inspect_zip(b, tmp_path, data)
    with pytest.raises(ValueError, match="unexpected ZIP member"):
        evidence.verify_zip(b, pin)
    (tmp_path / "LICENSE").write_bytes(b"altered")
    assert evidence.verify_zip(a, pin) == len(data)
    with pytest.raises(ValueError, match="checksum"):
        evidence.check(tmp_path)


def git_style_zip(*, name="demo/index.html", payload=b"lab", link=False, manifest=None):
    prefix = "ProbeFork-0.1.0/"
    if manifest is None:
        manifest = f"{hashlib.sha256(b'lab').hexdigest()}  demo/index.html\n".encode()
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.mkdir(prefix)
        archive.mkdir(prefix + "demo/")
        archive.writestr(prefix + "SHA256SUMS", manifest)
        if name:
            entry = ZipInfo(prefix + name)
            if link:
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(entry, payload, compress_type=ZIP_DEFLATED)
    return stream, hashlib.sha256(manifest).hexdigest()


def test_download_check_is_standalone_and_read_only(tmp_path):
    stream, pin = git_style_zip()
    script = tmp_path / "evidence.py"
    shutil.copyfile(evidence.__file__, script)
    path = tmp_path / "download.zip"
    path.write_bytes(stream.getvalue())
    command = [sys.executable, "-IBS", script, "--verify-zip", path, pin]
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "without extracting" in result.stdout
    for bad in (command + ["--index"], command[:-1] + ["0" * 64]):
        failed = subprocess.run(bad, cwd=tmp_path, capture_output=True, text=True, check=False)
        assert failed.returncode and "Verified" not in failed.stdout
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_download_rejects_substituted_manifest_and_duplicates():
    stream, pin = git_style_zip()
    forged, _ = git_style_zip(
        payload=b"altered",
        manifest=f"{hashlib.sha256(b'altered').hexdigest()}  demo/index.html\n".encode(),
    )
    with pytest.raises(ValueError, match="digest mismatch"):
        evidence.verify_zip(forged, pin)
    with ZipFile(stream, "a") as archive, pytest.warns(UserWarning, match="Duplicate"):
        archive.writestr("ProbeFork-0.1.0/demo/index.html", b"lab")
    with pytest.raises(ValueError, match="unexpected ZIP member"):
        evidence.verify_zip(stream, pin)


@pytest.mark.parametrize(
    "modification, reason",
    [
        ({"payload": b"changed"}, "archive mismatch"),
        ({"name": None}, "missing ZIP member"),
        ({"name": "../demo/index.html"}, "unexpected ZIP member"),
        ({"link": True}, "regular ZIP file"),
        ({"manifest": b"malformed\n"}, "malformed checksum"),
    ],
)
def test_download_rejects_invalid_entries(modification, reason):
    with pytest.raises(ValueError, match=reason):
        evidence.verify_zip(*git_style_zip(**modification))


def test_download_checks_directory_headers_and_declared_sizes():
    stream, pin = git_style_zip()
    damaged = bytearray(stream.getvalue())
    damaged[:4] = b"XXXX"  # Corrupt only the first directory's local header.
    with pytest.raises(BadZipFile):
        evidence.verify_zip(BytesIO(damaged), pin)

    damaged = bytearray(stream.getvalue())
    # The last entry is the three-byte lab. Overstate its length in both headers.
    with ZipFile(stream) as archive:
        payload = archive.infolist()[-1]
    struct.pack_into("<I", damaged, payload.header_offset + 22, 4)
    struct.pack_into("<I", damaged, damaged.rindex(b"PK\x01\x02") + 24, 4)
    with pytest.raises(ValueError, match="incorrect ZIP size"):
        evidence.verify_zip(BytesIO(damaged), pin)


def test_corrupt_compressed_data_is_a_cli_error(tmp_path):
    stream, pin = git_style_zip()
    damaged = bytearray(stream.getvalue())
    with ZipFile(stream) as archive:
        payload = archive.infolist()[-1]
    start = payload.header_offset + 30 + len(payload.filename.encode()) + len(payload.extra)
    damaged[start] = 7  # Invalid DEFLATE block type.
    path = tmp_path / "damaged.zip"
    path.write_bytes(damaged)
    result = subprocess.run(
        [sys.executable, "-IBS", evidence.__file__, "--verify-zip", path, pin],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 2
    assert "error:" in result.stderr and "Traceback" not in result.stderr


def test_reject_duplicate_records():
    valid = "a" * 64 + "  README.md\n"
    for record in ("", valid + valid, "more text\n", valid + valid.lower()):
        with pytest.raises(ValueError):
            evidence.parse(record)


@pytest.mark.parametrize(
    "entry",
    [
        "/tmp/log",
        "",
        ".",
        "a//b",
        "a/../b",
        "./escape",
        "a\\b",
        "c:run",
        "work/demo.html",
        "x/.git/HEAD",
        "SHA256SUMS",
    ],
)
def test_package_paths(entry):
    with pytest.raises(ValueError):
        evidence.validate(entry)
