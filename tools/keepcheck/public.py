"""Replay both public planner priorities, JSON proofs and off-path choices.

This optional integration step imports the released package and uses
the separate solver in joint.py as its expected result.
"""

from __future__ import annotations

from hashlib import sha256
import json
import sys

from probefork import PreservingRollout, Retention, Table, check_retention

from .joint import bits, check, exact, follow
from .swapped import sparse, symmetric


def public(pair, j):
    h = pair.b + 1
    cols = pair.side(j)
    board = Table(pair.n, cols)
    protected = pair.protected
    priority = sum(1 << i for i in protected)
    expected, _ = exact(pair.n, cols, h, priority)
    options = {}
    for direction in ("keep", "total"):
        optimizer = Retention(board, protected, first=direction)
        raw = json.dumps(optimizer.proof(h), sort_keys=True, separators=(",", ":"))
        data = json.loads(raw)
        check(
            check_retention(board, h, protected, data, first=direction),
            "invalid public certificate",
        )
        assertion = (data["solved"], data["kept"])
        want = tuple(expected[:2]) if direction == "total" else tuple(reversed(expected[2:]))
        check(assertion == want, "exact objective changed")
        realized = follow(pair.n, cols, h, optimizer.choose, reject_waste=True)
        check(
            assertion == (realized.bit_count(), (realized & priority).bit_count()),
            "plan disagrees with its value",
        )
        options[direction] = {
            "solved": assertion[0],
            "kept": assertion[1],
            "proof_states": len(data["certificate"]["nodes"]),
            "sha256": sha256(raw.encode()).hexdigest(),
        }
        # A valid optimality certificate on the other arrangement cannot
        # substitute for the same named requirement on this instrument.
        other = Table(pair.n, pair.side(1 - j))
        check(
            not check_retention(other, h, protected, data, first=direction),
            "borrowed proof accepted",
        )
        data["solved"] ^= 1
        check(
            not check_retention(board, h, protected, data, first=direction),
            "mutated score accepted",
        )
    model = PreservingRollout(board, pair.incumbent(j))
    original = model.incumbent(h)
    check(original == protected, "incumbent disagrees")
    updated = follow(pair.n, cols, h, model.choose, reject_waste=True)
    check(not priority & ~updated and updated.bit_count() <= expected[-1], "unsafe rollout")
    return {
        "n": pair.n,
        "arm": "AB"[j],
        "budget": h,
        "original": list(bits(priority)),
        "protected_rollout": updated.bit_count(),
        "priorities": options,
    }


def main():
    records = []
    for pair in (symmetric(6, 2), sparse(6)):
        for j in range(2):
            x = public(pair, j)
            print(x["n"], x["arm"], "verified", file=sys.stderr, flush=True)
            records.append(x)
    print(json.dumps(records, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
