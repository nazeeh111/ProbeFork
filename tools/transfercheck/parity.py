"""Optional independent numerical comparison against the pinned native encoder."""

import ctypes
import os
import subprocess
import sys

import numpy as np

from . import ROOT, require
from .features import code
from .inputs import bits, cuts


def check_small(fn, sample):
    """Take all prefixes fitting the original row limit. Visit reachable histories."""
    m = len(sample.q[0])
    histories = candidates = legal = 0
    for n in range(2, 25):
        full = (1 << n) - 1
        for cols, words in zip(sample.menus, sample.words, strict=True):
            rows = [full]
            columns = [c & full for c in cols]
            for h in (3, 2, 1):
                if not rows:
                    break
                count = len(rows)
                histories += count
                candidates += count * m
                menus = np.tile(np.array(columns, dtype="u4"), (count, 1))
                live = np.array(rows, dtype="u4")
                got = np.empty((count, m, 34), dtype="f4")
                active = np.empty((count, m), dtype="u1")
                fn(
                    count,
                    n,
                    m,
                    h,
                    menus.ctypes.data,
                    live.ctypes.data,
                    got.ctypes.data,
                    active.ctypes.data,
                )
                children = set()
                for i, survivors in enumerate(rows):
                    support = sum(1 << words[r] for r in bits(survivors))
                    for j, c in enumerate(columns):
                        raw = code(support, cuts(m)[j], n, m, h)
                        yes, no = c & survivors, survivors & ~c
                        allowed = yes != 0 and no != 0
                        require(
                            int(active[i, j]) == allowed
                            and got[i, j].astype("<f4", copy=False).tobytes() == raw,
                            f"native parity at {(n, m, h, i, j)}",
                        )
                        if allowed:
                            legal += 1
                            children.update(child for child in (no, yes) if child.bit_count() > 1)
                rows = sorted(children)
    return {"histories": histories, "vectors": candidates, "legal": legal}


def parity(*populations):
    """Compile only the old, row-limited kernel as an external comparator."""
    base = ROOT / "work/transfercheck"
    base.mkdir(exist_ok=True, parents=True)
    tmp = str(base)
    lib = base / "reference.so"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            str(ROOT / "experiments/kernels.cpp"),
            "-o",
            str(lib),
        ],
        env={**os.environ, "TMPDIR": tmp, "CLANG_MODULE_CACHE_PATH": tmp},
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).pf_inputs
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4
    fn.restype = None
    return {
        n: check_small(fn, samples[0])
        for population in populations
        for n, samples in population.items()
    }
