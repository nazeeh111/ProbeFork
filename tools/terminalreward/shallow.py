"""One-test instruments realizing all cell types reachable before matching expires."""

from __future__ import annotations

from probefork import Table, UnknownOracle

from . import split


def witness(settings: int, per_setting: int, names: int) -> tuple[Table, ...]:
    """Build a matched test. Its positive child has the requested population."""
    if any(type(x) is not int or x < 1 for x in (settings, per_setting, names)):
        raise ValueError("positive integer sizes required")
    if not per_setting <= names <= settings * per_setting:
        raise ValueError("infeasible name count")
    if names <= 2 * per_setting:
        # Each side has its own permanent names and half of the switchers.
        permanent = 2 * per_setting - names
        half = names - per_setting
        fixed = (1 << permanent) - 1
        moving = (1 << half) - 1
        return tuple(
            Table(2 * per_setting, (fixed | (moving << (2 * permanent + (t % 2) * half)),))
            for t in range(settings)
        )

    # Walk the name cycle once per slot, assigning adjacent blocks to settings.
    return tuple(
        Table(names, (sum(1 << ((t * per_setting + i) % names) for i in range(per_setting)),))
        for t in range(settings)
    )


def require(condition, *details):
    if not condition:
        raise ValueError(details)


def check_case(m, ell, n):
    tables = witness(m, ell, n)
    total = tables[0].n
    yes, no = set(), set()
    for table in tables:
        selected = {i for i in range(total) if table.read(i, 0)}
        require(table.n == total and table.m == 1 and len(selected) == ell, "batch law")
        yes.update(selected)
        no.update(set(range(total)) - selected)
    require(len(yes) == len(no) == n and total == max(2 * ell, n), "cell shape", m, ell, n)
    require(n <= 2 * (total - ell), "other child needs the second case", m, ell, n)
    # Compare only wins. The oracle also breaks ties by cost, so forcing
    # the purchase and comparing its score with stopping is important.
    oracle = UnknownOracle(tables, target="specimen")
    require(oracle.now(oracle.table.full) == 0, "stopping at the root")
    expected = 2 * m if n == 1 else 0
    require(oracle.q(1)[0].solved == oracle.value(1).solved == expected, "public comparison")


def check_scale(m, k):
    """The score s² on successes breaks a perfect tie just beyond k purchases."""
    tables = split(k, m, 1)
    # The construction orders names by their common k-bit tag.
    for name in range(1 << k):
        for t in tables:
            require(all(t.read(name, j) == (name >> j & 1) for j in range(k)), "tag")
        yes = sum(t.read(name, k) for t in tables)
        no = m - yes
        require(sorted((yes, no)) == [1, m - 1], "last split")
        require(yes * yes + no * no < m * m, "extra purchase should break the tie")


def verify():
    symmetric = cyclic = perfect = scales = 0
    for m in range(1, 13):
        for ell in range(1, 9):
            for n in range(ell, m * ell + 1):
                check_case(m, ell, n)
                if n == 1:
                    perfect += 1
                elif n <= 2 * ell:
                    symmetric += 1
                else:
                    cyclic += 1
        if m >= 2:
            for k in range(1, 5):
                check_scale(m, k)
                scales += 1
    return {"perfect": perfect, "symmetric": symmetric, "cyclic": cyclic, "scale_ties": scales}


if __name__ == "__main__":
    print(verify())
