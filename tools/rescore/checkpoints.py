"""Recompute greedy action choices for every trained and initial replication checkpoint.

Use NumPy in double precision for the complete scalar projection, interpolation and
action scorer. Input features are provided by the native public feature kernel.
"""

from collections import Counter

from experiments.native import inputs

from .base import DATA, REPL, RESULTS, T, arrays, check, np, pin, read, records, state


class Policy:
    def __init__(self, state):
        self.d = d = {k: v.astype(np.float64) for k, v in state.items()}
        z = d["base"] + (d["gate"] @ d["lora_a.weight"].T) @ d["lora_b.weight"].T
        v = (z / np.sqrt(np.mean(z * z, axis=1, keepdims=True) + 1e-5)) * d["norm"]
        raw = v @ d["readout.weight"].T
        self.g = (raw - raw.mean(0)) / np.sqrt(raw.var(0) + 1e-6)

    def predict(self, x, mask):
        d = self.d
        p = x.astype(float) * 16
        ix = p.astype(int).clip(max=15)
        frac = (p - ix)[..., None]
        z = self.g[ix] + frac * (self.g[ix + 1] - self.g[ix])
        v = z.reshape(-1, 136) @ d["scorer.0.weight"].T + d["scorer.0.bias"]
        hidden = v / (1 + np.exp(-v))
        y = hidden @ d["scorer.2.weight"].T + d["scorer.2.bias"]
        return np.where(mask, y.reshape(mask.shape), -np.inf)


def paths(model, columns, b, stored):
    checked = Counter()
    worst_delta = 0
    max_failure = None
    todo = np.arange(len(columns))
    live = np.full(len(columns), 65535, np.uint32)
    for t in range(b):
        x, mask = inputs(16, columns[todo], b - t, live)
        active = mask.any(-1)
        if not active.any():
            break
        todo = todo[active]
        live = live[active]
        logit = model.predict(x[active], mask[active])
        choice = logit.argmax(1)
        representative = np.bitwise_count((live & -live) - 1)
        action = stored[todo, representative, t].astype(int)
        assert (action >= 0).all() and mask[active][np.arange(len(action)), action].all()
        delta = logit.max(1) - logit[np.arange(len(action)), action]
        mismatches = choice != action
        if delta.max() > worst_delta:
            j = int(delta.argmax())
            worst_delta = delta[j]
            max_failure = dict(
                panel=todo[j],
                live=live[j],
                stage=t,
                observed=action[j],
                independent=choice[j],
                gap=delta[j],
            )
        checked.update(
            decision_states=len(todo),
            disagreements=int(mismatches.sum()),
            affected_episodes=int(np.bitwise_count(live[mismatches]).sum()),
        )
        new = columns[todo, action] & live
        todo = np.tile(todo, 2)
        live = np.concatenate([new, live ^ new])
    return dict(**checked, largest_margin=worst_delta, worst=max_failure)


def main():
    hashes = read(REPL / "inputs.json")["sha256"]
    bank = arrays(RESULTS / "models/smol-bank.npz")
    assert hashes["bank"] == pin(RESULTS / "models/smol-bank.npz")
    for k in ["repoptics", "reptrain"]:
        assert hashes[k] == pin(DATA / (k + ".jsonl.gz"))
    rows = records("repoptics")
    columns = np.asarray([r["columns"][arm] for r in rows for arm in T], np.uint32)
    total = Counter()
    per = {}
    for seed in [401, 409, 419, 431, 443, 457]:
        directory = REPL / str(seed)
        raw = arrays(directory / "greedy.npz")
        initial = state(directory / "initial.safetensors")
        assert np.all(initial["lora_b.weight"] == 0)
        for i, name in enumerate(["initial", "standard", "paired"]):
            d = initial if i == 0 else state(directory / name / "final.safetensors")
            for k in ("gate", "base", "norm"):
                np.testing.assert_array_equal(d[k], bank[k])
            if i:
                assert all(
                    np.any(d[k] != initial[k])
                    for k in (
                        "lora_a.weight",
                        "lora_b.weight",
                        "readout.weight",
                        "scorer.0.weight",
                        "scorer.2.weight",
                    )
                )
            actor = Policy(d)
            for j, b in enumerate((3, 4)):
                record = paths(actor, columns, b, raw["actions"][i, j].reshape(-1, 16, 4))
                per[f"{seed}-{name}-{b}"] = record
                total.update(
                    {
                        k: record[k]
                        for k in ("decision_states", "disagreements", "affected_episodes")
                    }
                )
                total.update(evaluated_episodes=len(columns) * 16)
        print(seed, total, flush=True)
    check(
        "checkpoints",
        {
            "counts": total,
            "cases": per,
            "shared_bank_verified": True,
            "updated_selector_and_both_low_rank_factors": True,
        },
    )


if __name__ == "__main__":
    main()
