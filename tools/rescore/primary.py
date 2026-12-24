"""Independent candidate-set replay and crossed intervals on all 320 optical systems."""

import hashlib
from collections import Counter

from .base import (
    RESULTS,
    REVIEW,
    T,
    arrays,
    assert_close,
    bootstrap,
    check,
    check_against_table,
    group,
    np,
    order,
    pairing,
    pin,
    read,
    records,
    replay,
    table,
)


def main(paths):
    names = order()
    by = group(
        ("smol", "smol_standard", "smol_init", "smol_summary", "rollout", "oracle", "entropy"),
        names,
    )
    assert len(by["smol"]) == 12
    source = records("optics")
    ids = [r["id"] for r in source]
    assert len(ids) == len(set(ids)) == 320
    references = table(RESULTS / "tables/contrasts.csv")
    primary = [r for r in references if int(r["primary"]) == 1]
    assert len(primary) == 2 and all(
        r["a"] == "smol" and r["budget"] == "avg" and r["cohort"] == "optics" for r in primary
    )
    hashes = {}
    scores = []
    counts = Counter()
    margins = []
    for b in (3, 4):
        budget = []
        qa = []
        picked = []
        switched = []
        for a in T:
            file = paths / f"optics-{b}-{a}.npz"
            hashes[file.name] = pin(file)
            d = arrays(file)
            assert list(d["names"]) == names and list(d["ids"]) == ids
            assert len(set(d["names"])) == len(names)
            cols = np.asarray([r["columns"][a] for r in source], np.uint32)
            np.testing.assert_array_equal(cols, d["columns"])
            status, live, cell, _, _ = replay(cols, d["traces"], early=(4, 5))
            np.testing.assert_array_equal(live, d["live"])
            np.testing.assert_array_equal(cell, d["cell"])
            proven = read(REVIEW / "complete_replay.json")
            which = [
                names.index(f"{k}:{s}")
                for s in proven["all_seeds"]
                for k in ("smol", "smol_init", "smol_standard")
            ]
            assert (
                hashlib.sha256(d["traces"][which].tobytes()).hexdigest()
                == proven["hashes"][file.name]
            )
            qa.append(d["q"][:, 1:])
            root = d["traces"][:, :, 0, 0]
            assert (root >= 0).all()
            picked.append(qa[-1][np.arange(len(ids)), root])
            switched.append(root)
            assert ((status > 0).sum(-1) <= picked[-1]).all()
            budget.append((status > 0).mean(-1))
            counts["replayed"] += status.size
        same = switched[0] == switched[1]
        assert same[by["smol_summary"]].all()
        common = sum(qa).max(1)
        margin = (sum(picked) - common) / 32
        assert (margin[same] <= 0).all()
        margins.append(margin)
        scores.append((budget[0] + budget[1]) / 2)
    avg = (scores[0] + scores[1]) / 2
    contrasts = {}
    for k in ("smol_standard", "smol_init"):
        estimate = pairing(avg[by["smol"]], avg[by[k]], 0.975)
        row = [r for r in primary if r["b"] == k]
        assert len(row) == 1
        check_against_table(row[0], estimate)
        contrasts[k] = estimate
    pairrows = table(RESULTS / "tables/pairs.csv")
    for k, ix in by.items():
        margin = np.mean(margins, axis=0)[ix]
        reference = [
            r
            for r in pairrows
            if r["cohort"] == "optics" and r["budget"] == "avg" and r["policy"] == k
        ]
        assert len(reference) == 1
        assert_close(float(reference[0]["margin"]), margin.mean())
        if reference[0]["lo"]:
            assert_close(
                np.quantile(bootstrap(margin), [0.025, 0.975]),
                [float(reference[0]["lo"]), float(reference[0]["hi"])],
            )
    check("main_complete", dict(all_seeds=True, counts=counts, hashes=hashes, primary=contrasts))


if __name__ == "__main__":
    main(RESULTS / "paths")
