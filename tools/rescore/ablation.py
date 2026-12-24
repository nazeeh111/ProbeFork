"""Independent checks of selected descriptive control differences and seed leverage."""

from experiments.native import inputs

from .base import (
    RESULTS,
    T,
    arrays,
    check,
    check_against_table,
    np,
    order,
    pairing,
    spec,
    state,
    table,
)


def scores(model, x):
    z = x.astype(float)
    for i in (0, 2, 4):
        z = z @ model[f"net.{i}.weight"].T + model[f"net.{i}.bias"]
        if i != 4:
            z = z / (1 + np.exp(-z))
    return z[..., 0]


def direct(model, cols, actions, b):
    ids = np.arange(len(cols))
    live = np.full(len(cols), 65535, np.uint32)
    counts = 0
    differences = 0
    for t in range(b):
        x, mask = inputs(16, cols[ids], b - t, live)
        active = mask.any(-1)
        if not active.any():
            break
        a = np.where(mask[active], scores(model, x[active]), -np.inf).argmax(1)
        ids, live = ids[active], live[active]
        representative = np.bitwise_count((live & -live) - 1)
        actual = actions[ids, representative, t]
        counts += len(a)
        differences += int((actual != a).sum())
        yes = cols[ids, actual] & live
        ids = np.tile(ids, 2)
        live = np.concatenate([yes, live ^ yes])
    return counts, differences


def main():
    names = order()
    seeds = spec("experiments/run.json")["seeds"]
    references = table(RESULTS / "tables/contrasts.csv")
    modes = [
        "paired",
        "standard",
        "smol",
        "smol_standard",
        "smol_ordinary",
        "smol_frozen",
        "smol_summary",
        "random_bank",
        "grid",
    ]
    index = {name: [names.index(f"{name}:{seed}") for seed in seeds] for name in modes}
    data = []
    models = {
        name: state(RESULTS / f"weights/{name}-127.safetensors") for name in ["paired", "standard"]
    }
    total = 0
    changed = 0
    for b in (3, 4):
        for arm in T:
            d = arrays(RESULTS / f"paths/optics-{b}-{arm}.npz")
            assert list(d["names"]) == names
            data.append((d["live"] == d["cell"]).mean(-1))
            for method, model in models.items():
                n, diff = direct(model, d["columns"], d["traces"][names.index(f"{method}:127")], b)
                total += n
                changed += diff
    performance = np.mean(data, axis=0)
    checks = {}
    for a, c in [
        ("paired", "standard"),
        ("smol", "smol_standard"),
        ("smol", "smol_summary"),
        ("smol", "grid"),
        ("smol", "random_bank"),
        ("smol", "smol_frozen"),
        ("smol_standard", "smol_ordinary"),
    ]:
        A, B = performance[index[a]], performance[index[c]]
        d = A - B
        rows = [
            r
            for r in references
            if (r["cohort"], r["budget"], r["a"], r["b"]) == ("optics", "avg", a, c)
        ]
        assert len(rows) == 1
        v = pairing(A, B, 0.975 if (a, c) == ("smol", "smol_standard") else 0.95)
        check_against_table(rows[0], v)
        by = d.mean(1)
        jack = (by.sum() - by) / (len(by) - 1)
        checks[a + " minus " + c] = dict(
            full_mean_pp=100 * by.mean(),
            median_pp=100 * np.median(by),
            seed_pp=100 * by,
            interval_pp=[100 * v["lo"], 100 * v["hi"]],
            level=v["level"],
            leave_one_seed_out_pp=100 * jack,
            seed127_policy_rates=[A[2].mean(), B[2].mean()],
        )
        print(a, c, round(100 * by.mean(), 4), round(100 * np.median(by), 4), flush=True)
    check(
        "ablation",
        dict(
            seeds=seeds,
            checks=checks,
            independent_direct_seed127_states=total,
            different_argmax=changed,
        ),
    )


if __name__ == "__main__":
    main()
