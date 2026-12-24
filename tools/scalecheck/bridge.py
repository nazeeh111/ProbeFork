"""Compare the implicit instrument's public handoff to the independent menus."""

from probefork.mixture import Mixture

from . import PREFIX, require
from .tables import GLOBAL, menus


def verify_handoff():
    total = 0
    for menu in menus():
        m = Mixture(order=34, arm=menu.arm, threshold=16, compact=menu.boundary == "union")
        require(m.n == GLOBAL[menu.boundary][0], "full mixture size")
        # Multiplication by 7 permutes indices modulo 29. The chosen prefix has
        # exactly q ones, including a representative for each of the two tails.
        q = 16 - menu.threshold
        history = tuple((5 + j, int((7 * j + 3) % PREFIX < q)) for j in range(PREFIX))
        conditional = m.residual(history)
        require(conditional.tests == (0, 1, 2, 3, 4, 34, 35, 36, 37), "residual measurement order")
        require(conditional.flips == (0,) * 8 + (q & 1,), "known tag parity")
        table = conditional.table
        require(table.n == len(set(conditional.names)) == menu.n, "residual name count")

        words = []
        for name, row in zip(conditional.names, table.rows(), strict=True):
            source = m.word(name)
            require(all((source >> j) & 1 == bit for j, bit in history), "inconsistent prefix")
            packed = sum(bit << j for j, bit in enumerate(row))
            # Extract the first five tests, last three tags and parity-corrected e.
            expected = ((source & 31) | (((source >> 34) & 15) << 5)) ^ ((q & 1) << 8)
            require(packed == expected, "residual name or measurement mapping")
            words.append(packed)
        require(sorted(words) == sorted(menu.words), f"residual support at {menu.key}")
        for j, test in enumerate(conditional.tests):
            for bit in (0, 1):
                actual = conditional.live(((test, bit),))
                expected = sum(
                    1 << i
                    for i, w in enumerate(words)
                    if (w >> j) & 1 == bit ^ conditional.flips[j]
                )
                require(actual == expected, f"residual survivor mask at {menu.key}")
        total += len(words)
    return total


if __name__ == "__main__":
    print(f"Verified 24 residual tables and {verify_handoff():,} original name mappings.")
