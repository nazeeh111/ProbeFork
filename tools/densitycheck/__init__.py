"""Independent finite checks of the high-density endpoint and interpolation."""

from collections import Counter

Pair = tuple[int, int]


def require(condition: bool, message: str) -> None:
    """Keep the checks active in optimized Python as well."""
    if not condition:
        raise AssertionError(message)


def parity(word: int) -> int:
    return word.bit_count() & 1


def differences(rows: list[Pair], mask: int) -> tuple[bool, bool, bool]:
    """Compare the labeled counts, size profile and singleton names at one batch."""
    a = Counter(x & mask for x, _ in rows)
    b = Counter(y & mask for _, y in rows)
    return (
        a != b,
        sorted(a.values()) != sorted(b.values()),
        any((a[x & mask] == 1) != (b[y & mask] == 1) for x, y in rows),
    )
