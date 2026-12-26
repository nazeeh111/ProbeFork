"""Post hoc sufficient scales for full search, using weights only and no transfer cases."""

from fractions import Fraction
from math import ceil

from . import ARCHIVE, FITS, SEEDS, require
from .inputs import inventory


def scale(weights):
    """For W <= 32, require 8 * multiplier * minimum signed margin >= 4."""
    a, b, c = [Fraction(float(v)) for v in weights]
    margin = min(a + c, a / 2 + b + c, -a / 2 - c, -a / 4 - b - c)
    if margin <= 0:
        return None
    exhaustive = min(
        (a + 2 * b * r + c * (n + r)) * (1 if n == 1 else -1) / (n + r)
        for n in range(1, 17)
        for r in range(n + 1)
    )
    require(margin == exhaustive, "margin differs from legal cells")
    return ceil(1 / (2 * margin))


def main():
    bank, _, _, signs = inventory(ARCHIVE, False)
    certified = {(x["policy"], x["seed"]) for x in signs if x["certified"]}
    eligible = strict = count = 0
    print("Policy  | Strict at two settings | Sufficient integer multipliers | Full search")
    for mode in FITS:
        if mode in ("masked", "net"):
            continue
        values = []
        for seed in SEEDS:
            k = scale(bank[f"{mode}-{seed}"])
            eligible += 1
            if k is not None:
                require((mode, seed) in certified, "incorrect sign")
                values.append(k)
        strict += len(values)
        full = mode not in ("near", "next")
        count += len(values) if full else 0
        spread = f"{min(values)} to {max(values)}" if values else "none"
        print(mode, len(values), spread, "yes" if full else "no", sep=" | ")
    require((eligible, strict, count) == (240, 195, 171), "changed weight inventory")
    print(f"{strict} strict margins among {eligible} fits, including {count} with full search.")


if __name__ == "__main__":
    main()
