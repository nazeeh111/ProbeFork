"""Independent validation-set reconstruction and temperature checks in double precision."""

from collections import Counter

from .base import DATA, RESULTS, binary, check, np, pin, read, records, spec, state


def data():
    rows = records("validation")
    source = {k: binary([r["columns"][k] for r in rows], 16) for k in rows[0]["columns"]}
    rng = np.random.default_rng(39697)
    keys = []
    labels = []
    universe = Counter()
    for t in range(80):
        arm = ["base", "left", "right", "control"][t % 4]
        task = source[arm][rng.integers(len(rows), size=64)]
        m = task.shape[-1]
        length = np.full(64, m) if t % 5 == 0 else rng.integers(0, 5, size=64)
        order = rng.random((64, m)).argsort(1)
        used = order < length[:, None]
        trial = rng.integers(16, size=64, dtype=np.uint32)
        response = task[np.arange(64), trial]
        err = np.sum((task != response[:, None, :]) & used[:, None, :], axis=-1)
        dist = (task[:, :, None, :] != task[:, None, :, :]).sum(-1)
        equal = dist == 0
        live = err == 0
        unique = live.sum(-1) == 1
        same = ((~live) | equal[np.arange(64), trial]).all(-1)
        label = np.where(unique, 0, np.where(same, 1, 2))
        # Integer keys for all possible pair inputs. Network inputs are reconstructed below.
        code = (
            err[:, :, None]
            + 8 * err[:, None, :]
            + 64 * dist
            + 512 * np.eye(16, dtype=int)[None]
            + 1024 * (m - 6)
        )
        assert code.max() < 2048 and code.min() >= 0
        keys.append(code.astype(np.uint16))
        labels.append(label)
        universe.update(label.tolist())
    ids = np.arange(2048)
    width = 6 + ids // 1024
    lookup = np.column_stack(
        [(ids % 8) / width, ((ids // 8) % 8) / width, ((ids // 64) % 8) / width, (ids // 512) % 2]
    )
    return np.concatenate(keys), lookup, np.concatenate(labels), universe


def scores(model, keys, lookup):
    def linear(x, p, activate=True):
        y = x @ model[p + ".weight"].astype(float).T + model[p + ".bias"].astype(float)
        return y / (1 + np.exp(-y)) if activate else y

    if "weights" in model:
        a, b, c, d = map(float, model["weights"])
        pair = 6 * (a - 8 * b * np.maximum(lookup[:, 0], lookup[:, 1]))
        pair[lookup[:, 3] == 1] = -np.inf
        distinct = np.minimum(pair, 6 * (8 * c * lookup[:, 2] - d))
        M = np.max(pair[keys], axis=(1, 2))
        D = np.max(distinct[keys], axis=(1, 2))
        return np.column_stack([-M, np.minimum(M, -D), D])
    edge = linear(linear(lookup, "edge.0"), "edge.2")
    rows = []
    for start in range(0, len(keys), 256):
        z = edge[keys[start : start + 256]]
        v = linear(np.concatenate([z.max(2), z.mean(2)], axis=-1), "vertex.0")
        hidden = linear(np.concatenate([v.max(1), v.mean(1)], axis=-1), "verdict.0")
        rows.append(linear(hidden, "verdict.2", False))
    return np.concatenate(rows)


def main():
    keys, lookup, label, prevalence = data()
    grid = np.geomspace(0.25, 4.0, 81)
    assert len(label) == 5120
    result = {}
    for family in ["readers", "witness"]:
        entries = {}
        for seed in spec("experiments/run.json")["seeds"]:
            path = RESULTS / family / f"reader-{seed}.safetensors"
            training = read(path.with_suffix(".json"))
            assert training["seed"] == seed and training["steps"] == 480 and training["batch"] == 64
            z = scores(state(path), keys, lookup)
            residual = z - z[np.arange(len(z)), label][:, None]
            nll = np.array([np.logaddexp.reduce(residual / t, axis=1).mean() for t in grid])
            saved = np.flatnonzero(grid == training["temperature"]).item()
            gap = nll[saved] - nll.min()
            assert gap <= 1e-6 and abs(nll[saved] - training["validation_nll"]) <= 1e-5
            entries[seed] = dict(
                archived_temperature=grid[saved],
                grid_minimum=grid[nll.argmin()],
                excess_nll=gap,
                saved_nll=training["validation_nll"],
                double_nll=nll[saved],
                raw_nll=nll[40],
            )
        result[family] = entries
        print(family, "validation scores checked", flush=True)
    check(
        "validation",
        dict(
            validation_counts=prevalence,
            calibration=result,
            table_digest=pin(DATA / "validation.jsonl.gz"),
        ),
    )


if __name__ == "__main__":
    main()
