"""Build the article twice, including a clean rebuild of the actual submission tarball."""
from __future__ import annotations

import argparse
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

from . import references, tabulate

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
EPOCH = 1797681600
INCLUDE = re.compile(r"(?m)^[ \t]*\\(?:input|readrows)\{([a-zA-Z0-9_/\-]+)\}[ \t]*$")
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]+\])?\{(figures/[a-zA-Z0-9_-]+\.pdf)\}")
PDFTEX = ["pdflatex", "-halt-on-error", "-file-line-error", "-no-shell-escape",
          "-interaction=nonstopmode", "main.tex"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources(directory=PAPER):
    """Inline our article sections and generated table rows. Leave TeX system files alone."""
    inputs = {}

    def expand(key):
        path = key + ".tex"
        if path in inputs:
            raise ValueError(f"duplicate manuscript include {path}")
        stream = (directory/path).read_text(encoding="utf8")
        inputs[path] = stream.encode("utf8")
        return INCLUDE.sub(lambda m: expand(m[1]).rstrip("\n"), stream)

    flat = expand("main")
    figures = {key: (directory/key).read_bytes() for key in GRAPHIC.findall(flat)}
    expected = set(p.relative_to(directory).as_posix() for glob in
                   ("*.tex", "generated/*.tex", "figures/*.pdf") for p in directory.glob(glob))
    if set(inputs).union(figures) != expected:
        raise ValueError(f"check source coverage {expected.symmetric_difference(set(inputs).union(figures))}")
    database = references.build(directory).encode()
    if database != (directory/"references.bib").read_bytes():
        raise ValueError("stale bibliography, regenerate the selected publication")
    # The primitive used by the modular source has no role in the flattened tree.
    flat = re.sub(r"(?m)^% The LaTeX file hooks[^\n]*\n\\newcommand\{\\readrows\}.*\n", "", flat)
    return {**inputs, **figures, "references.bib": database}, {"main.tex": flat.encode(), **figures}


def write_all(dest, files):
    for name, data in files.items():
        target = dest/name
        target.parent.mkdir(exist_ok=True,parents=True)
        with target.open("xb") as f:
            f.write(data)


def compile_tex(dest, bibliography):
    # References can change the pagination on a late pass. A fourth or fifth
    # pass is useful only when the preceding pass asked for another layout.
    cmd = [PDFTEX] + ([["bibtex", "main"]] if bibliography else []) + [PDFTEX]*4
    env = {**os.environ, "SOURCE_DATE_EPOCH": str(EPOCH), "FORCE_SOURCE_DATE": "1"}
    for index, args in enumerate(cmd):
        if index >= len(cmd) - 2:
            latest = (dest/"main.log").read_text(errors="replace")
            if not any(s in latest for s in (
                "Label(s) may have changed", "Rerun to get", "Rerun to get cross-references right",
                "has changed. Rerun", "Rerun LaTeX"
            )):
                break
        log = dest/f"pass-{index}.txt"
        with log.open("wb") as sink:
            result = subprocess.run(args, cwd=dest, env=env, stdout=sink, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"TeX build failed. See {log}")
    info = (dest/"main.log").read_text(errors="replace")
    issues = [s for s in info.splitlines() if any(v in s for v in (
        "Overfull", "LaTeX Warning", "Package natbib Warning", "Package hyperref Warning",
        "Missing character:", "multiply defined", "undefined references", "Rerun to get"))]
    if bibliography:
        issues.extend(s for s in (dest/"main.blg").read_text().splitlines() if "Warning--" in s)
    if issues:
        raise ValueError(f"unresolved build issues in {dest}: {issues[:6]}")
    match = re.search(r"Output written on main\.pdf \((\d+) pages?",info)
    if not match:
        raise ValueError("missing PDF output")
    return (dest/"main.pdf").read_bytes(), int(match[1])


def tarball(files):
    content = BytesIO()
    with gzip.GzipFile(fileobj=content, mode="wb", mtime=0, filename="") as sink:
        with tarfile.open(fileobj=sink, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, data in sorted(files.items()):
                item = tarfile.TarInfo(name)
                item.size = len(data)
                item.mtime = EPOCH
                item.mode = 0o644
                archive.addfile(item, BytesIO(data))
    return content.getvalue()


def unpack(data, expected):
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        if sorted(archive.getnames()) != sorted(expected):
            raise ValueError("submission inventory")
        files = {member.name: archive.extractfile(member).read() for member in archive}
    if files != expected:
        raise ValueError("submission contents")
    return files


def publish(dest, data, check):
    if check:
        if dest.read_bytes() != data:
            raise ValueError(f"rebuild differs from {dest}")
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    staged = dest.with_suffix(dest.suffix + ".tmp")
    with staged.open("xb") as f:
        f.write(data)
    staged.replace(dest)


def build(out, *, check=False, directory=PAPER, tables=tabulate,
          stem="fixed-batches", source_name="fixed-batches-source.tar.gz"):
    for binary in ("pdflatex", "bibtex"):
        if not shutil.which(binary):
            raise RuntimeError(f"{binary} must be on PATH")
    tables.build(check=True)
    scratch = ROOT/"work"/"paper"
    scratch.mkdir(exist_ok=True, parents=True)
    # Keep the logs so any discrepancy can be diagnosed on the actual build.
    work = Path(tempfile.mkdtemp(prefix="build-",dir=scratch))
    print("Build log folder", work.relative_to(ROOT),flush=True)
    original, flat = sources(directory)
    write_all(work/"modular",original)
    pdf, pages = compile_tex(work/"modular", True)
    flat["main.bbl"] = (work/"modular"/"main.bbl").read_bytes()
    archive = tarball(flat)
    write_all(work/"submission",unpack(archive,flat))
    copy, pages2 = compile_tex(work/"submission", False)
    if copy != pdf or pages != pages2:
        raise ValueError(f"modular and arXiv builds differ, inspect {work}")
    publish(out/"pdf"/(stem+".pdf"),pdf,check)
    publish(out/source_name,archive,check)
    print(json.dumps(dict(pages=pages, identical_rebuild=True, pdf=digest(pdf),
                          source=digest(archive), files=sorted(flat)), indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"output")
    parser.add_argument("--check",action="store_true")
    config=parser.parse_args()
    build(config.out,check=config.check)
