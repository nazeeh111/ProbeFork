"""Independent learner and analysis for the two replication populations.

Only the scalar encoder and the public feature kernel are shared with the
original learner. See docs/learning-replication.md for the archive layout.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import safetensors
import torch
from safetensors.torch import load_file, save_file

from experiments.native import FEATURES, inputs
from experiments.smol import Bank, SmolPolicy

SEEDS = (401, 409, 419, 431, 443, 457)
POLICIES = ("initial", "standard", "paired")
ARMS = ("left", "right")
BUDGETS = (3, 4)
ROWS = 16
WIDTH = 7
FULL = (1 << ROWS) - 1
BITS = 1 << np.arange(ROWS, dtype=np.uint32)
STEPS = 384
PAIRS = 48
DRAWS = 10_000
BOOT_SEED = 81281


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def classes(menus):
    """Bit set of all rows agreeing with each truth across the whole menu."""
    rows = (menus[:, None, :] & BITS[None, :, None]) != 0
    keep = np.where(rows, menus[:, None, :], menus[:, None, :] ^ FULL)
    return np.bitwise_and.reduce(keep, axis=-1)


def population(path, spec, seen):
    with gzip.open(path, "rt") as source:
        records = [json.loads(line) for line in source]
    name = path.name.split(".")[0]
    if len(records) != spec["count"]:
        raise ValueError(f"Wrong population size for {name}")
    for i, item in enumerate(records):
        if (
            any(item[k] != spec[k] for k in ("domain", "kind", "mode", "n", "m", "budget"))
            or item["id"] != f"{name}-{i:05d}"
            or item["seed"] < spec["start"]
            or item["seed"] >= spec["start"] + 100_000
            or len(item["family"]["base"]["hypotheses"]) != ROWS
        ):
            raise ValueError(f"Incorrect split metadata for {item['id']}")
        keys = {item["system"], *item["invariants"].values()}
        if keys & seen:
            raise ValueError(f"Repeated system or table invariant at {item['id']}")
        seen.update(keys)
    menus = np.array([[r["columns"][a] for a in ARMS] for r in records])
    if (
        menus.shape != (len(records), 2, WIDTH)
        or menus.dtype.kind not in "iu"
        or menus.min() < 0
        or menus.max() > FULL
        or not ((menus[:, 0] != menus[:, 1]).sum(axis=1) == 1).all()
    ):
        raise ValueError(f"Invalid tables in {name}")
    menus = menus.astype(np.uint32)
    if not np.array_equal(classes(menus[:, 0]), classes(menus[:, 1])):
        raise ValueError(f"Different refined partitions in {name}")
    return menus, np.array([r["id"] for r in records])


def load_bank(path):
    with np.load(path) as data:
        bank = Bank(*(torch.from_numpy(data[k]) for k in Bank._fields))
        check = SmolPolicy(FEATURES, bank)
        torch.testing.assert_close(check.hidden_grid(), torch.from_numpy(data["hidden"]))
        return bank


def streams(seed, size, steps=STEPS):
    """Common random numbers across estimators, fresh action noise across arms."""
    ids, rows, action, shift = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    return {
        "index": ids.integers(size, size=(steps, PAIRS)),
        "truth": rows.integers(ROWS, size=(steps, PAIRS)),
        "gumbel": action.gumbel(size=(steps, max(BUDGETS), PAIRS, 2, WIDTH)).astype(np.float32),
        "shift": shift.integers(1, PAIRS, size=steps),
    }


def sample(model, menus, truths, budget, noise):
    """Each pair occupies two adjacent batch positions, left followed by right."""
    columns = menus.reshape(-1, WIDTH)
    truth_bits = np.repeat(BITS[truths], 2)
    live = np.full(len(columns), FULL, np.uint32)
    trace = np.full((len(columns), max(BUDGETS)), -1, np.int8)
    log_prob = entropy = 0
    for t in range(budget):
        features, legal = inputs(ROWS, columns, budget - t, live)
        active = legal.any(axis=1)
        # One legal dummy action has log probability and entropy exactly zero.
        legal[~active, 0] = True
        logits = model(torch.from_numpy(features), torch.from_numpy(legal))
        eps = torch.from_numpy(noise[t].reshape(-1, WIDTH))
        choice = (logits.detach() + eps).argmax(dim=1)
        logp = logits.log_softmax(dim=1)
        log_prob = log_prob + logp.gather(1, choice[:, None]).squeeze(1)
        entropy = entropy - (logp.exp() * logp).sum(dim=1)
        actions = choice.numpy()
        trace[active, t] = actions[active]
        query = columns[np.arange(len(columns)), actions]
        response = (query & truth_bits) != 0
        live[active] &= np.where(response, query, FULL ^ query)[active]
    # A leaf earns credit exactly when every remaining column is constant there.
    overlap = columns & live[:, None]
    solved = ((overlap == 0) | (overlap == live[:, None])).all(axis=1)
    return trace, torch.from_numpy(solved).float().reshape(-1, 2), log_prob, entropy


def advantage(reward, mean, coefficient):
    centered = reward - mean
    return centered - coefficient * centered.flip(1)


def train(model, data, draws, coefficient, directory):
    """Fit once with a separate past-only baseline for each horizon."""
    tic, cpu = time.perf_counter(), time.process_time()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    means = dict.fromkeys(BUDGETS, 0.5)
    steps = len(draws["index"])
    traces = np.empty((steps, PAIRS, 2, max(BUDGETS)), np.int8)
    rewards = np.empty((steps, PAIRS, 2), np.uint8)
    with (directory / "steps.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(
            (
                "update",
                "budget",
                "baseline",
                "solved",
                "queries",
                "entropy_per_episode",
                "loss",
                "gradient_norm",
            )
        )
        for u in range(steps):
            b = BUDGETS[u % len(BUDGETS)]
            optimizer.zero_grad(set_to_none=True)
            trajectory, reward, logp, entropy = sample(
                model, data[draws["index"][u]], draws["truth"][u], b, draws["gumbel"][u]
            )
            weight = advantage(reward, means[b], coefficient).reshape(-1)
            loss = -(weight * logp + 0.005 * entropy).mean()
            loss.backward()
            if u == 0:
                grad = torch.cat([p.grad.flatten() for p in model.parameters()])
                initial_grad = digest(grad.numpy().tobytes())
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            traces[u] = trajectory.reshape(PAIRS, 2, -1)
            rewards[u] = reward.numpy()
            log.writerow(
                (
                    u + 1,
                    b,
                    means[b],
                    int(reward.sum()),
                    int((trajectory >= 0).sum()),
                    entropy.mean().item(),
                    loss.item(),
                    norm.item(),
                )
            )
            means[b] = 0.95 * means[b] + 0.05 * reward.mean().item()
    metadata = {
        "seconds": time.perf_counter() - tic,
        "cpu_seconds": time.process_time() - cpu,
        "coefficient": coefficient,
        "first_gradient": initial_grad,
        "first_trace": digest(traces[0].tobytes()),
        "queries": int((traces >= 0).sum()),
        "episodes": rewards.size,
        "solved": int(rewards.sum()),
    }
    np.savez_compressed(directory / "episodes.npz", actions=traces, solved=rewards)
    save_file(model.state_dict(), directory / "final.safetensors")
    dump(directory / "train.json", metadata)
    return metadata


@torch.no_grad()
def greedy(model, columns, budget):
    """Expand each policy tree once. No truth is an input to the policy."""
    panel = np.arange(len(columns))
    live = np.full(len(panel), FULL, np.uint32)
    actions = np.full((len(panel), ROWS, max(BUDGETS)), -1, np.int8)
    for t in range(budget):
        x, mask = inputs(ROWS, columns[panel], budget - t, live)
        split = mask.any(axis=1)
        if not split.any():
            break
        panel, live = panel[split], live[split]
        logits = model(torch.from_numpy(x[split]), torch.from_numpy(mask[split]))
        choices = logits.argmax(dim=1).numpy()
        state, truth = np.nonzero(live[:, None] & BITS)
        actions[panel[state], truth, t] = choices[state]
        column = columns[panel, choices]
        live = np.concatenate([live & ~column, live & column])
        panel = np.tile(panel, 2)
    return actions


def replay(columns, budget, actions, truth=None):
    """Audit by filtering explicit row predictions, independently of the kernel.

    For greedy evaluation all truths must agree on the next query whenever
    they have identical evidence. Stochastic training uses one truth per panel.
    """
    all_rows = truth is None
    if all_rows:
        truth = np.tile(np.arange(ROWS), (len(columns), 1))
    else:
        truth = truth[:, None]
    pred = (columns[:, :, None] & BITS) != 0
    panels = np.arange(len(columns))[:, None]
    keep = np.ones((*truth.shape, ROWS), bool)
    replies = np.full_like(actions, -1)
    for t in range(actions.shape[-1]):
        choice = actions[..., t]
        if (choice < -1).any() or (choice >= WIDTH).any():
            raise ValueError("Invalid action")
        if all_rows and ((choice[:, None, :] != choice[:, :, None]) & keep).any():
            raise ValueError("Inconsistent greedy history")
        answer = pred[panels, choice, truth]
        agrees = pred[panels, choice] == answer[..., None]
        informative = (keep & ~agrees).any(axis=-1)
        chosen = choice >= 0
        if (chosen & (~informative | (t >= budget))).any():
            raise ValueError("Uninformative or over-budget query")
        replies[..., t] = np.where(chosen, answer, -1)
        keep &= agrees | ~chosen[..., None]
    survivor = np.sum(keep * BITS, axis=-1, dtype=np.uint32)
    equivalent = classes(columns)[panels, truth]
    certified = survivor == equivalent
    count = (actions >= 0).sum(axis=-1)
    if ((count < budget) & ~certified).any() or (
        np.diff((actions >= 0).astype(int), axis=-1) > 0
    ).any():
        raise ValueError("Premature stopping or internal padding")
    diagnosis = np.where(certified, np.where(keep.sum(-1) == 1, 1, 2), 0)
    return replies, survivor.astype(np.uint16), diagnosis.astype(np.uint8)


def evaluate(models, tables, ids):
    if len(models) != len(POLICIES):
        raise ValueError("Expected initialized, standard and paired policies")
    columns = tables.reshape(-1, WIDTH)
    stats = {k: [] for k in ("actions", "responses", "survivors", "diagnosis")}
    for model in models:
        for b in BUDGETS:
            trace = greedy(model, columns, b)
            for key, values in zip(stats, (trace, *replay(columns, b, trace)), strict=True):
                stats[key].append(values.reshape(len(ids), 2, *values.shape[1:]))
    return dict(
        system=ids,
        arm=ARMS,
        budget=BUDGETS,
        policy=POLICIES,
        **{
            key: np.stack(seq).reshape(len(models), len(BUDGETS), *seq[0].shape)
            for key, seq in stats.items()
        },
    )


def verify_training(directory, train_tables, draws):
    """Reconstruct each response and reward and check the past-only baselines."""
    stats = json.loads((directory / "train.json").read_text())
    with np.load(directory / "episodes.npz") as raw:
        actions, solved = raw["actions"], raw["solved"]
    if digest(actions[0].tobytes()) != stats["first_trace"]:
        raise ValueError("First trace changed")
    if ((actions >= 0).sum(), solved.size, solved.sum()) != (
        stats["queries"],
        stats["episodes"],
        stats["solved"],
    ):
        raise ValueError("Incorrect exposure totals")
    for offset, budget in enumerate(BUDGETS):
        subset = slice(offset, None, len(BUDGETS))
        menus = train_tables[draws["index"][subset]].reshape(-1, WIDTH)
        truths = np.repeat(draws["truth"][subset], 2)
        traces = actions[subset].reshape(-1, 1, max(BUDGETS))
        _, _, diagnosis = replay(menus, budget, traces, truths)
        np.testing.assert_array_equal(diagnosis.reshape(-1) > 0, solved[subset].reshape(-1))
    means = dict.fromkeys(BUDGETS, 0.5)
    with (directory / "steps.csv").open() as f:
        for u, row in zip(range(len(actions)), csv.DictReader(f), strict=True):
            b = BUDGETS[u % len(BUDGETS)]
            if (
                (int(row["update"]), int(row["budget"])) != (u + 1, b)
                or int(row["solved"]) != solved[u].sum()
                or int(row["queries"]) != (actions[u] >= 0).sum()
                or abs(float(row["baseline"]) - means[b]) > 1e-7
                or not all(np.isfinite(float(v)) for v in row.values())
            ):
                raise ValueError(f"Bad log at {directory}, update {u + 1}")
            means[b] = 0.95 * means[b] + 0.05 * solved[u].mean()
    return stats


def verify_first_update(model, train_tables, draws, metrics):
    """Recompute both raw gradients before the optimizers diverge."""
    trace, rewards, logp, entropy = sample(
        model, train_tables[draws["index"][0]], draws["truth"][0], BUDGETS[0], draws["gumbel"][0]
    )
    for policy, stats in metrics.items():
        if digest(trace.tobytes()) != stats["first_trace"]:
            raise ValueError(f"First sampled actions changed for {policy}")
        weights = rewards - 0.5
        if policy == "paired":
            weights = weights - 0.5 * weights[:, [1, 0]]
        loss = -(weights.ravel() * logp + 0.005 * entropy).mean()
        gradients = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
        raw = torch.cat([g.flatten() for g in gradients])
        if digest(raw.numpy().tobytes()) != stats["first_gradient"]:
            raise ValueError(f"First gradient changed for {policy}")


def run_seed(seed, bank, train_tables, test_tables, ids, directory, verify):
    draws = streams(seed, len(train_tables))
    hashes = {k: digest(v.tobytes()) for k, v in draws.items()}
    torch.manual_seed(seed)
    initial = SmolPolicy(FEATURES, bank)
    initial_file = directory / "initial.safetensors"
    stream_file = directory / "streams.json"
    if verify:
        torch.testing.assert_close(initial.state_dict(), load_file(initial_file), rtol=0, atol=0)
        if json.loads(stream_file.read_text()) != hashes:
            raise ValueError(f"Random streams changed for seed {seed}")
    else:
        directory.mkdir()
        save_file(initial.state_dict(), initial_file)
        dump(stream_file, hashes)
        np.savez_compressed(directory / "schedule.npz", index=draws["index"], truth=draws["truth"])
    with np.load(directory / "schedule.npz") as schedule:
        for k in ("index", "truth"):
            np.testing.assert_array_equal(schedule[k], draws[k])
    models = [initial]
    metrics = {}
    for policy, coefficient in (("standard", 0.0), ("paired", 0.5)):
        dest = directory / policy
        model = SmolPolicy(FEATURES, bank)
        model.load_state_dict(load_file(initial_file))
        if not verify:
            dest.mkdir()
            train(model, train_tables, draws, coefficient, dest)
        metrics[policy] = verify_training(dest, train_tables, draws)
        if metrics[policy]["coefficient"] != coefficient:
            raise ValueError(f"Incorrect training condition for {policy}")
        final = load_file(dest / "final.safetensors")
        if not verify:
            torch.testing.assert_close(model.state_dict(), final, rtol=0, atol=0)
        model.load_state_dict(final)
        models.append(model)
        print(seed, policy, "training episodes verified", flush=True)
    if metrics["standard"]["first_trace"] != metrics["paired"]["first_trace"]:
        raise ValueError("Training conditions disagree before the first update")
    if verify:
        verify_first_update(initial, train_tables, draws, metrics)
    values = evaluate(models, test_tables, ids)
    greedy_file = directory / "greedy.npz"
    if verify:
        with np.load(greedy_file) as saved:
            for key, value in values.items():
                np.testing.assert_array_equal(value, saved[key])
    else:
        np.savez_compressed(greedy_file, **values)
    print(seed, "all optical traces verified", flush=True)
    return values, metrics


def crossed(delta, draws=DRAWS, seed=BOOT_SEED):
    """Two-way nonparametric bootstrap of whole training seeds and systems."""
    m, n = delta.shape
    rng = np.random.default_rng(seed)
    i = rng.integers(m, size=(draws, m))
    j = rng.integers(n, size=(draws, n))
    replicates = np.empty(draws)
    for start in range(0, draws, 256):
        s = slice(start, start + 256)
        replicates[s] = delta[i[s, :, None], j[s, None, :]].mean(axis=(1, 2))
    return {
        "difference": float(delta.mean()),
        "by_seed": delta.mean(axis=1).tolist(),
        "interval_97.5": np.quantile(replicates, [0.0125, 0.9875]).tolist(),
    }


def summarize(results, timings):
    # Axes are seed, policy, budget, system, arm and truth.
    status = np.stack([entry["diagnosis"] for entry in results])
    queries = np.stack([(entry["actions"] >= 0).sum(axis=-1) for entry in results])
    rates = (status > 0).mean(axis=(2, 4, 5))
    stats = {}
    for p, policy in enumerate(POLICIES):
        stats[policy] = {
            "success": float(rates[:, p].mean()),
            "by_seed": rates[:, p].mean(axis=1).tolist(),
            "by_budget": (status[:, p] > 0).mean(axis=(0, 2, 3, 4)).tolist(),
            "singleton": float((status[:, p] == 1).mean()),
            "class": float((status[:, p] == 2).mean()),
            "queries": float(queries[:, p].mean()),
            "certificates_per_query": float((status[:, p] > 0).sum() / queries[:, p].sum()),
        }
        if p:
            stats[policy]["training"] = {
                key: sum(record[policy][key] for record in timings)
                for key in ("episodes", "queries", "solved", "seconds", "cpu_seconds")
            }
    contrasts = {
        f"paired_minus_{policy}": crossed(rates[:, 2] - rates[:, p])
        for p, policy in enumerate(POLICIES[:2])
    }
    return {
        "seeds": list(SEEDS),
        "budgets": list(BUDGETS),
        "systems": status.shape[3],
        "bootstrap": {"draws": DRAWS, "seed": BOOT_SEED},
        "policies": stats,
        "contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("work/repdata"))
    parser.add_argument("--out", type=Path, default=Path("work/retrain/run"))
    parser.add_argument("--bank", type=Path, default=Path("results/models/smol-bank.npz"))
    parser.add_argument(
        "--verify", action="store_true", help="Audit an existing archive and replay saved policies"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = json.loads(Path("experiments/replication.json").read_text())
    paths = {name: args.data / f"{name}.jsonl.gz" for name in ("reptrain", "repoptics")}
    seen = set()
    train_tables, _ = population(paths["reptrain"], spec["reptrain"], seen)
    test_tables, ids = population(paths["repoptics"], spec["repoptics"], seen)
    bank = load_bank(args.bank)
    hashes = {k: digest(v.read_bytes()) for k, v in {**paths, "bank": args.bank}.items()}
    meta = args.out / "inputs.json"
    if args.verify:
        if json.loads(meta.read_text())["sha256"] != hashes:
            raise ValueError("The archive and the supplied inputs differ")
    else:
        args.out.mkdir(parents=True)
        dump(
            meta,
            {
                "sha256": hashes,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "safetensors": safetensors.__version__,
                "platform": platform.platform(),
            },
        )
    print(
        "Validated populations:", len(train_tables), "train,", len(test_tables), "test", flush=True
    )
    results, timings = [], []
    for seed in SEEDS:
        scores, metrics = run_seed(
            seed, bank, train_tables, test_tables, ids, args.out / str(seed), args.verify
        )
        results.append(scores)
        timings.append(metrics)
    summary = summarize(results, timings)
    target = args.out / "summary.json"
    if args.verify:
        if summary != json.loads(target.read_text()):
            raise ValueError("Saved summary differs from replay")
    else:
        dump(target, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
