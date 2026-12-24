"""Release checks use an isolated inventory with real project files."""

from __future__ import annotations

import hashlib
import shutil
from zipfile import ZipFile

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
    with pytest.raises(FileExistsError):
        evidence.make_zip(a, tmp_path, data)
    with ZipFile(b, "a") as z:
        z.writestr("extra.txt", "not part of the release")
    with pytest.raises(ValueError):
        evidence.inspect_zip(b, tmp_path, data)
    (tmp_path / "LICENSE").write_bytes(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        evidence.check(tmp_path)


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
