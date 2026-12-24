"""Black-box checks for compressed higher-order diagnosis."""

from __future__ import annotations

from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("left", "right", "base")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rejects(fn, *args, error=ValueError, **kwargs):
    try:
        fn(*args, **kwargs)
    except error:
        return
    raise ValueError(f"accepted invalid input for {fn!r}")


def history(mask, answer):
    return tuple((j, (answer >> j) & 1) for j in range(mask.bit_length()) if mask & (1 << j))


def bounds(k):
    """Predictions of the construction and all-triples corollary."""
    d = k - 3
    if d < 2:
        faces = 0
    elif d < 15:
        faces = sum((r + 2) // 3 for r in (d // 2, (d + 1) // 2))
    else:
        p = min(x for x in range(3, d // 2 + 1) if 2 ** (x - 1) >= comb(d - x, 3))
        faces = comb(p, 3) + comb(d - p, 3)
    left = 6 + (2 if d == 1 else 2 * faces)
    return {
        "order": k,
        "tests": k + 4,
        "budget": k + 1,
        "rows": 54 + 120 * (2**d - 1) - (8 if d == 1 else 14 * faces),
        "faces": faces,
        "fixed": 2,
        "left": left,
        "right": left - 1,
    }


def report_fields(observed, readings, total, word):
    """Validate evidence directly, without using the production report verifier."""
    mask = sum(1 << j for j, _ in readings)
    answer = sum(bit << j for j, bit in readings)
    check(
        (observed.mask, observed.bits, observed.size) == (mask, answer, total),
        "report describes the wrong observed pattern",
    )
    names = observed.witnesses
    words = [word(i) for i in names]
    check(
        len(set(names)) == len(names) and all((w & mask) == answer for w in words),
        "incompatible or duplicate witnesses",
    )
    split = observed.separator
    if observed.verdict == "unresolved":
        check(
            len(names) == 2 and type(split) is int and bool((words[0] ^ words[1]) & (1 << split)),
            "unresolved claim lacks a separating test",
        )
    else:
        check(
            split is None
            and total == len(names)
            and len(set(words)) == 1
            and observed.verdict == ("identified" if total == 1 else "ambiguous"),
            "invalid positive certificate",
        )
