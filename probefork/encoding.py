"""Canonical JSON representation of proof integers, independent of interpreter limits."""

from __future__ import annotations


def encode(x: int) -> int | str:
    # 2048 bits fit in 617 decimal digits, below even CPython's minimum
    # configurable limit. Power-of-two bases are exempt from that limit.
    return x if x.bit_length() <= 2048 else hex(x)


def number(x) -> int:
    if type(x) is int and x.bit_length() <= 2048:
        return x
    if type(x) is str and x.startswith("0x"):
        n = int(x, 16)
        if encode(n) == x:
            return n
    raise ValueError("noncanonical proof integer")


def node(live: int, budget: int) -> str:
    return f"{encode(live)}/{encode(budget)}"
