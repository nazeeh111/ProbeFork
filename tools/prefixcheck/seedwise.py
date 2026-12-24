"""Build a reproducible study-arm breakdown for every archived policy replicate."""

import csv
from io import StringIO

from .projections import require

HEADER = (
    "cohort",
    "budget",
    "policy",
    "replicate",
    "first",
    "middle",
    "last",
    "success",
    "reference",
)


def encode(names, values):
    """Sum each seed's integer counts over systems before normalizing."""
    output = StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(HEADER)
    groups = {}
    for index, name in enumerate(names):
        groups.setdefault(name.partition(":")[0], []).append(index)
    indices = [i for group in groups.values() for i in group]
    written = 0
    for (cohort, budget, panel), (counts, denom) in values.items():
        if panel != "study":
            continue
        totals = counts.sum(axis=1)
        for i in indices:
            policy, _, replicate = names[i].partition(":")
            first, middle, last, success, reference = map(int, totals[i])
            require(first + middle + last + success == reference, "seed totals")
            rates = [int(x) / (denom * counts.shape[1]) for x in totals[i]]
            # Keep the control's replicate index even when it is zero.
            writer.writerow([cohort, budget, policy, replicate, *rates])
            written += 1
    require(written == 5214, "incomplete seed table")
    return output.getvalue().encode("ascii")


def verify(path, data, create=False):
    """By default compare bytes. Explicit export only creates an absent file."""
    if create and not path.exists():
        with path.open("xb") as out:
            out.write(data)
    require(path.read_bytes() == data, "different seedwise breakdown")
