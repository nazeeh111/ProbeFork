"""Exercise the scalar controls with five corruptions in this process only."""

from unittest.mock import patch

from tools.batchproof import controls


def rejected(obj, name, wrong, expected):
    with patch.object(obj, name, wrong):
        try:
            controls.scalar()
        except ValueError as error:
            if error.args[0] != expected:
                raise
            print(f"Rejected mutation to {name} on check '{expected}'")
            return
        raise ValueError(f"Undetected mutation to {name}")


def run():
    ref = controls.reference_scalar
    rejected(ref, "SEEDS", (ref.SEEDS[0] ^ 1, *ref.SEEDS[1:]), "scalar support masks")
    rejected(ref, "ROOTS", (ref.ROOTS[0], (3, 3, 3, 2, 2), ref.ROOTS[2]), "scalar openings")
    rejected(ref, "WINNERS", ((1, 0), *ref.WINNERS[1:]), "group parities")
    expand = controls.extend

    def break_alignment(seed, extra, roots):
        rows, values = expand(seed, extra, roots)
        if seed == ref.SEEDS[1]:
            rows = tuple(reversed(rows))
        return rows, values

    def change_share(seed, extra, roots):
        return expand(seed, tuple(not q for q in extra), roots)

    rejected(controls, "extend", break_alignment, "only u changes")
    rejected(controls, "extend", change_share, "split or direct support")


if __name__ == "__main__":
    run()
