"""Check the release manifest using the Python standard library.

Run 'python -BS -m tools.evidence' in a complete checkout. For a download,
pass --verify-zip and the expected SHA-256 of the manifest. These checks
detect file damage and local drift. They do not establish scientific validity.
Generation uses the complete staged Git file list and refuses unstaged
edits. A verified extracted checkout needs no Git.
"""

from __future__ import annotations

import argparse
import re
import stat
import subprocess
import zlib
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS"
LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")
PREFIX = "ProbeFork/"
STORED = {".gz", ".npz", ".png", ".whl", ".zip"}


def validate(key):
    path = PurePosixPath(key)
    if (
        not key
        or path.is_absolute()
        or path.as_posix() != key
        or key == MANIFEST
        or key == "."
        or set(path.parts).intersection({"..", ".git", "work", ".venv"})
        or any(c in key for c in ("\\", "\r", "\n", "\x00", ":"))
    ):
        raise ValueError(f"unsafe release path {key!r}")
    return key


def parse(text):
    data = {}
    for i, line in enumerate(text.splitlines(), 1):
        found = LINE.fullmatch(line)
        if not found:
            raise ValueError(f"malformed checksum at line {i}")
        digest, key = found.groups()
        if validate(key) in data:
            raise ValueError(f"duplicate path {key}")
        data[key] = digest
    if not data or list(data) != sorted(data) or len({k.casefold() for k in data}) != len(data):
        raise ValueError("expected sorted distinct paths")
    return data


def checked_file(root, key):
    p = root
    for item in PurePosixPath(key).parts:
        p = p / item
        if p.is_symlink():
            raise ValueError(f"unexpected symbolic link at {key}")
    if not p.is_file():
        raise ValueError(f"missing release file {key}")
    return p


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def staged(root):
    files = (
        subprocess.check_output(["git", "ls-files", "-z", "--cached"], cwd=root)
        .decode()
        .split("\0")
    )
    return sorted(validate(k) for k in files if k and k != MANIFEST)


def create(root):
    changed = (
        subprocess.check_output(["git", "diff", "--name-only", "-z"], cwd=root).decode().split("\0")
    )
    extra = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--others", "--exclude-standard"], cwd=root
        )
        .decode()
        .split("\0")
    )
    missed = sorted(k for k in changed + extra if k and k != MANIFEST)
    if missed:
        raise ValueError(f"stage release files first, including {missed[:5]}")
    lines = [f"{digest(checked_file(root, k))}  {k}\n" for k in staged(root)]
    text = "".join(lines)
    parse(text)
    dest = root / MANIFEST
    if dest.is_symlink():
        raise ValueError("expected a regular manifest file")
    if dest.exists() and dest.read_bytes() == text.encode():
        return
    tmp = dest.with_suffix(".tmp")
    with tmp.open("xb") as f:
        f.write(text.encode())
    tmp.replace(dest)


def check(root, *, current_index=False, evidence_only=False):
    raw = checked_file(root, MANIFEST).read_text(encoding="utf-8")
    records = parse(raw)
    if current_index and list(records) != staged(root):
        raise ValueError("manifest inventory differs from index")
    selected = {
        k: v
        for k, v in records.items()
        if not evidence_only or k.startswith(("results/", "probefork/data/")) or "/evidence/" in k
    }
    if not selected:
        raise ValueError("no files selected")
    invalid = [k for k, expected in selected.items() if digest(checked_file(root, k)) != expected]
    if invalid:
        raise ValueError(f"checksum failures for {invalid[:8]}")
    return records, len(selected)


def make_zip(path, root, records):
    # Portable POSIX permissions and fixed timestamps give stable metadata.
    with ZipFile(path, "x") as dest:
        for key in sorted([*records, MANIFEST]):
            p = checked_file(root, key)
            mode = 0o755 if p.stat().st_mode & 0o111 else 0o644
            z = ZipInfo(PREFIX + key, (2026, 12, 20, 12, 0, 0))
            z.create_system = 3
            z.external_attr = (stat.S_IFREG | mode) << 16
            z.compress_type = ZIP_STORED if p.suffix in STORED else ZIP_DEFLATED
            dest.writestr(z, p.read_bytes())


def _member_digest(z, member):
    with z.open(member) as f:
        value = file_digest(f, "sha256").hexdigest()
        if f.tell() != member.file_size:
            raise ValueError(f"incorrect ZIP size at {member.filename}")
        return value


def _check_members(z, prefix, records, *, allow_git=False):
    """Check the exact inventory and hash files one chunk at a time."""
    wanted = {prefix + k for k in (*records, MANIFEST)}
    folders = set()
    if allow_git:
        # Git also emits directories and can omit the POSIX type on ordinary files.
        for key in records:
            folders.update(prefix + str(p) + "/" for p in PurePosixPath(key).parents if p.parts)
        folders.add(prefix)
    for member in z.infolist():
        name = member.filename
        mode = stat.S_IFMT(member.external_attr >> 16)
        if name != member.orig_filename:
            raise ValueError("noncanonical ZIP name")
        if name in folders:
            if member.file_size or mode not in (0, stat.S_IFDIR):
                raise ValueError(f"invalid ZIP directory at {name}")
            # An empty directory still has a local header distinct from its index entry.
            with z.open(member) as f:
                if f.read(1):
                    raise ValueError(f"nonempty ZIP directory at {name}")
            folders.remove(name)
            continue
        if name not in wanted:
            raise ValueError(f"unexpected ZIP member at {name}")
        wanted.remove(name)
        if mode != stat.S_IFREG and not (allow_git and mode == 0):
            raise ValueError(f"expected regular ZIP file at {name}")
    if wanted:
        raise ValueError(f"missing ZIP member at {min(wanted)}")
    for key, expected in records.items():
        if _member_digest(z, z.getinfo(prefix + key)) != expected:
            raise ValueError(f"archive mismatch for {key}")


def inspect_zip(path, root, records):
    with ZipFile(path) as z:
        _check_members(z, PREFIX, records)
        if z.read(PREFIX + MANIFEST) != (root / MANIFEST).read_bytes():
            raise ValueError("unexpected ZIP manifest")
    return digest(path)


def verify_zip(path, manifest_sha256):
    """Check a download against an independently obtained manifest digest, without extraction."""
    if not re.fullmatch("[0-9a-f]{64}", manifest_sha256):
        raise ValueError("expected the 64 lowercase hex digits of the SHA256SUMS digest")
    with ZipFile(path) as z:
        manifests = [m for m in z.infolist() if m.filename.partition("/")[2] == MANIFEST]
        if len(manifests) != 1:
            raise ValueError("expected a single top-level repository manifest")
        manifest = manifests[0]
        prefix = validate(manifest.filename.partition("/")[0]) + "/"
        # Compare with the external digest before parsing the path list.
        if _member_digest(z, manifest) != manifest_sha256:
            raise ValueError("SHA256SUMS digest mismatch")
        records = parse(z.read(manifest).decode("utf-8"))
        _check_members(z, prefix, records, allow_git=True)
        return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="store_true", help="require exact Git inventory")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--write", action="store_true", help="maintainer only, after staging the release"
    )
    action.add_argument("--evidence-only", action="store_true")
    action.add_argument(
        "--zip", type=Path, help="write and test a new ZIP from the checked manifest"
    )
    action.add_argument("--check-zip", type=Path)
    action.add_argument(
        "--verify-zip",
        nargs=2,
        metavar=("ZIP", "MANIFEST_SHA256"),
        help="verify a release or GitHub ZIP without a checkout or extraction",
    )
    args = parser.parse_args()
    if args.verify_zip:
        if args.index:
            parser.error("--verify-zip checks an archive and cannot verify a Git index")
        try:
            n = verify_zip(*args.verify_zip)
        except (BadZipFile, EOFError, OSError, ValueError, RuntimeError, zlib.error) as exc:
            parser.error(str(exc))
        print(f"Verified the pinned {MANIFEST} and {n:,} files without extracting the ZIP.")
        return
    if args.write:
        create(ROOT)
    data, n = check(ROOT, current_index=args.index, evidence_only=args.evidence_only)
    print(f"Verified {n:,} files against {MANIFEST}.", flush=True)
    if args.zip:
        make_zip(args.zip, ROOT, data)
    path = args.zip or args.check_zip
    if path:
        print(inspect_zip(path, ROOT, data), "", path.name)


if __name__ == "__main__":
    main()
