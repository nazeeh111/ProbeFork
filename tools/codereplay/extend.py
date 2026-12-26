"""Compile a finite enumerator and give it only public reports."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from .tables import HERE, decode, require, summarize


class Filler:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, prefix="codereplay-", delete=False) as f:
            binary = self.binary = Path(f.name)
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-O3",
                "-std=c++17",
                str(HERE / "fill.cpp"),
                "-o",
                str(binary),
            ],
            check=True,
        )
        binary.chmod(0o700)
        self.child = subprocess.Popen(
            [str(binary.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.solve = lru_cache(maxsize=64)(self._solve)

    def _solve(self, report):
        print(*report, file=self.child.stdin, flush=True)
        data = self.child.stdout.readline()
        require(data, "failed column solver")
        supports = decode(data, report)
        m, n, r = report[:3]
        for arm in supports:
            require(0 <= arm[0] <= arm[-1] < (1 << m) and len(arm) == n, "invalid answer")
            require(summarize(m, r, arm) == report, "report mismatch")
        return supports

    def __enter__(self):
        return self

    def __exit__(self, exc, *rest):
        try:
            self.child.stdin.close()
            self.child.stdout.close()
            status = self.child.wait()
            if exc is None:
                require(status == 0, "column solver exit", status)
        finally:
            self.binary.unlink()
