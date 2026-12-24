"""Double-precision audit of reporting on complete 12-seed selector trajectories.

Reconstruct observable histories and candidate discrepancies without model inputs
derived from hidden row identity. All hidden rows in a leaf get the same report.
"""

import hashlib

from .base import (
    RESULTS,
    REVIEW,
    T,
    arrays,
    binary,
    bits,
    check,
    np,
    order,
    pin,
    read,
    records,
    spec,
    state,
)

SEEDS = spec("experiments/run.json")["seeds"]
assert len(set(SEEDS)) == 12


def features(d, idx):
    p, n, b = d["traces"][idx].shape
    m = d["columns"].shape[1]
    radix = m + 1
    t = d["traces"][idx].astype(int)
    words = (binary(d["columns"], n) @ (1 << np.arange(m))).astype(np.uint32)
    mask = np.where(t < 0, 0, 1 << np.maximum(t, 0)).sum(-1, dtype=np.uint32)
    evidence = np.column_stack((np.repeat(np.arange(p), n), mask.ravel(), (words & mask).ravel()))
    distinct, inv = np.unique(evidence, axis=0, return_inverse=True)
    own, used, reading = distinct.T
    y = words[own]
    conflict = np.bitwise_count(
        (y ^ reading[:, None].astype("uint32")) & used[:, None].astype("uint32")
    ).astype("uint16")
    distance = np.bitwise_count(y[:, :, None] ^ y[:, None, :]).astype("uint16")
    expected = conflict == 0
    np.testing.assert_array_equal(bits(expected)[inv].reshape(p, n), d["live"][idx])
    first = expected.argmax(-1)
    different = (expected & (y != y[np.arange(len(y)), first][:, None])).any(1)
    truth = np.where(different, 2, np.where(expected.sum(-1) > 1, 1, 0))
    verified_label = np.where(
        d["live"][idx] != d["cell"], 2, np.where(np.bitwise_count(d["cell"]) == 1, 0, 1)
    )
    np.testing.assert_array_equal(truth[inv].reshape(p, n), verified_label)
    key = (
        conflict[:, :, None]
        + radix * conflict[:, None, :]
        + radix**2 * distance
        + radix**3 * np.eye(n, dtype="uint16")
    )
    assert key.max() < 2 * radix**3
    return key, expected, truth, inv


def reader(width, seed, family):
    path = RESULTS / family / f"reader-{seed}.safetensors"
    temperature = read(path.with_suffix(".json"))["temperature"]
    weights = state(path)
    m = width
    r = m + 1
    ix = np.arange(2 * r**3)
    lookup = np.column_stack(
        [(ix % r) / m, ((ix // r) % r) / m, ((ix // r**2) % r) / m, ix // r**3]
    )

    def dense(x, name, nonlinear=True):
        v = x @ weights[name + ".weight"].astype(float).T + weights[name + ".bias"].astype(float)
        return v / (1 + np.exp(-v)) if nonlinear else v

    if family == "witness":
        a, b, c, d = map(float, weights["weights"])
        u = 6 * (a - 8 * b * lookup[:, 0])
        pairs = 6 * (a - 8 * b * np.maximum(lookup[:, 0], lookup[:, 1]))
        pairs[lookup[:, 3] == 1] = -np.inf
        split = np.minimum(pairs, 6 * (8 * c * lookup[:, 2] - d))

        def model(key):
            M = pairs[key].max((1, 2))
            D = split[key].max((1, 2))
            return u[key[:, :, 0]] >= 0, np.column_stack([-M, np.minimum(M, -D), D])
    else:
        edge = dense(dense(lookup, "edge.0"), "edge.2")

        def model(key):
            memberships = []
            scores = []
            for lo in range(0, len(key), 256):
                x = edge[key[lo : lo + 256]]
                y = dense(np.concatenate([x.max(2), x.mean(2)], -1), "vertex.0")
                memberships.append(dense(y, "members", False)[:, :, 0] >= 0)
                v = dense(np.concatenate([y.max(1), y.mean(1)], -1), "verdict.0")
                scores.append(dense(v, "verdict.2", False))
            return np.concatenate(memberships), np.concatenate(scores)

    return model, temperature


def metrics(data):
    allrows = np.concatenate(data)
    raw = allrows[:, :3]
    truth = allrows[:, 3].astype(int)
    correct_set = allrows[:, 4].astype(bool)
    label = raw.argmax(-1)
    ok = (label == truth) & correct_set
    rx = label != 2
    out = dict(
        rows=len(label),
        accepted=ok.mean(),
        exact_set=correct_set.mean(),
        accuracy=(label == truth).mean(),
        verified_resolution=(rx & ok).mean(),
        overclaim=(rx & ~ok).mean(),
        false_id=((label == 0) & ~ok).mean(),
        unjustified_ambiguity=((label == 1) & ~ok).mean(),
        premature=(rx & (truth == 2)).mean(),
        incorrect_claim_correct_label=(rx & (label == truth) & ~correct_set).sum(),
        underclaim=((label == 2) & (truth != 2)).mean(),
        exact_selector=(truth != 2).mean(),
    )
    for name, z in [("raw", raw), ("fitted", raw / allrows[:, 5:6])]:
        logs = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
        p = np.exp(logs)
        top = p.max(1)
        assert np.all(p.argmax(1) == label)
        chosen = top >= 0.95
        bins = np.searchsorted(np.arange(0.1, 1, 0.1), top, side="right")
        errors = np.bincount(bins, weights=top - (label == truth), minlength=10)
        out[name] = dict(
            ece10=np.abs(errors).sum() / len(top),
            nll=-logs[np.arange(len(top)), truth].mean(),
            brier=np.mean(np.sum((p - np.eye(3)[truth]) ** 2, axis=1)),
            confidence=top.mean(),
            high_confidence=chosen.mean(),
            wrong_high=(chosen & (label != truth)).mean(),
            error_given_high=(label[chosen] != truth[chosen]).mean(),
        )
    return out


def main(name):
    panels = []
    hashes = {}
    for b in (3, 4):
        for arm in T:
            path = RESULTS / f"paths/{name}-{b}-{arm}.npz"
            assert path.is_file()
            hashes[path.name] = pin(path)
            d = arrays(path)
            assert list(d["names"]) == order()
            assert (d["ids"] == np.asarray([r["id"] for r in records(name)])).all()
            if name == "optics":
                proven = read(REVIEW / "complete_replay.json")
                key = [
                    list(d["names"]).index(f"{k}:{s}")
                    for s in SEEDS
                    for k in ("smol", "smol_init", "smol_standard")
                ]
                assert (
                    hashlib.sha256(d["traces"][key].tobytes()).hexdigest()
                    == proven["hashes"][path.name]
                )
            panels.append(d)
    accepted = {}
    accumulated = {"witness": [], "readers": []}
    width = panels[0]["columns"].shape[1]
    for seed in SEEDS:
        models = {family: reader(width, seed, family) for family in accumulated}
        for panel in panels:
            k = list(panel["names"]).index(f"smol:{seed}")
            key, live, labels, inv = features(panel, k)
            for family, (model, temp) in models.items():
                predicted, z = model(key)
                match = (predicted == live).all(1)
                if family == "witness":
                    assert match.all() and (z.argmax(-1) == labels).all()
                entries = np.column_stack([z, labels, match, np.full(len(match), temp)])
                accumulated[family].append(entries[inv])
        print(name, seed, "checked", flush=True)
    for family, data in accumulated.items():
        result = metrics(data)
        assert result["rows"] == len(SEEDS) * 4 * len(panels[0]["ids"]) * panels[0]["cell"].shape[1]
        accepted[family] = result
    check("reporting_" + name, dict(panel_hashes=hashes, cohort=name, estimates=accepted))


if __name__ == "__main__":
    for arg in ("optics", "wide"):
        main(arg)
