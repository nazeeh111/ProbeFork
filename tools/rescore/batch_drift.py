"""Sensitivity diagnostic only. Compare the saved layout with one observation per model call."""

from functools import lru_cache

from .base import RESULTS, REVIEW, arrays, check, np, read, replay


def test(mode, b):
    import torch

    from experiments.native import inputs
    from experiments.train import restore, tip

    path = RESULTS / "paths" / f"optics-{b}-left.npz"
    d = arrays(path)
    actor, _ = restore(RESULTS / f"weights/{mode}-101.safetensors")
    original = d["traces"][list(d["names"]).index(mode + ":101")]
    cols = d["columns"]
    choices = np.full((2, *original.shape), -1, np.int8)
    for p, menu in enumerate(cols):

        @lru_cache(None)
        def decide(live, h, menu=menu):
            x, mask = inputs(16, menu[None, :], h, [live])
            if not mask.any():
                return -1, -1
            with torch.no_grad():
                tx = tip(x, mode)
                y = actor(tx, torch.from_numpy(mask))
                chosen = int(y[0].argmax())
            matches = (x[0] == x[0, chosen]).all(-1) & mask[0]
            canonical = int(np.flatnonzero(matches)[0])
            return chosen, canonical

        for variant in (0, 1):
            pending = [(65535, b)]
            while pending:
                live, h = pending.pop()
                if h <= 0:
                    continue
                a = decide(live, h)[variant]
                if a < 0:
                    continue
                ix = np.flatnonzero((live >> np.arange(16)) & 1)
                choices[variant, p, ix, b - h] = a
                yes = int(menu[a]) & live
                pending.extend([(yes, h - 1), (live ^ yes, h - 1)])
    paths = np.concatenate([original[None], choices], axis=0)
    kind, live, _, _, _ = replay(cols, paths)
    out = {}
    for k, key in [(1, "single"), (2, "canonicalize_identical_features")]:
        diff = (kind[k] != 0).astype(int) - (kind[0] != 0).astype(int)
        steps = (paths[k] >= 0).sum(-1) - (paths[0] >= 0).sum(-1)
        out[key] = dict(
            changed_measurement_sequences=(paths[k] != paths[0]).any(-1).sum(),
            changed_survivors=(live[k] != live[0]).sum(),
            different_outcomes=(kind[k] != kind[0]).sum(),
            different_success=(diff != 0).sum(),
            net_certificates=diff.sum(),
            gained=(diff > 0).sum(),
            lost=(diff < 0).sum(),
            changed_group_scores=np.count_nonzero(diff.sum(-1)),
            changed_costs=np.count_nonzero(steps),
            net_measurements=steps.sum(),
        )
        if key == "single":
            old = read(REVIEW / "singleton_sensitivity.json")[f"{mode}-{b}"]["counts"]
            assert old["different_trace"] == out[key]["changed_measurement_sequences"]
            assert old["different_success"] == out[key]["different_success"]
            if np.any(diff):
                i, j = map(int, np.argwhere(diff != 0)[0])
                out[key]["example"] = dict(
                    case=str(d["ids"][i]),
                    hidden=j,
                    columns=cols[i],
                    batch_actions=paths[0, i, j],
                    single_actions=paths[k, i, j],
                    batch_certified=bool(kind[0, i, j]),
                    solo_certified=bool(kind[k, i, j]),
                    batch_set_mask=live[0, i, j],
                    solo_set_mask=live[k, i, j],
                )
    return out


def main():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = {}
    for mode in ("smol", "smol_summary"):
        for b in (3, 4):
            key = f"{mode}-{b}"
            out[key] = test(mode, b)
            print(
                key,
                out[key]["single"]["net_certificates"],
                out[key]["canonicalize_identical_features"]["changed_measurement_sequences"],
                flush=True,
            )
    check("batch_drift", out)


if __name__ == "__main__":
    main()
