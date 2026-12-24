"""CPU reconstruction of all pointwise scorers from original tensors and seeds.

No study model class or deployment code is used. Loading PyTorch is optional
when replaying decisions from previously archived logits.
"""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np

from . import NAMES, PINS, RESULTS, digest, require

BANK = "469d218512d107b035edf6ffacb9fc3701c54556eb5f1001ea52068c2025c71b"
LEDGER = "f24dd37a6900e62f353432fd9efee7f83e80e71ef5cc9d4889f8c67b88db549a"
PROMPTS = ("gate", "base", "norm")


def scores(path, bank):
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == ["bank", "logits", "names"], "score archive fields")
        require(tuple(archive["names"].tolist()) == NAMES[2:], "score roster")
        observed, y = archive["bank"], archive["logits"]
    require(
        observed.dtype == y.dtype == np.dtype("<f4")
        and observed.shape == bank.shape
        and observed.tobytes() == bank.tobytes(),
        "feature bank or byte ordering mismatch",
    )
    require(y.shape == (len(NAMES) - 2, len(bank)) and np.isfinite(y).all(), "score matrix")
    return y


def initial(torch, seed, prompts, *, direct=False):
    """Reproduce the order in which parameter initialization consumes the RNG."""
    torch.manual_seed(seed)
    layers = (
        (("net.0", 34, 48), ("net.2", 48, 48), ("net.4", 48, 1))
        if direct
        else (
            ("lora_a", 1536, 8),
            ("lora_b", 8, 576),
            ("readout", 576, 4),
            ("scorer.0", 136, 64),
            ("scorer.2", 64, 1),
        )
    )
    state = {} if direct else dict(prompts)
    for name, source, target in layers:
        layer = torch.nn.Linear(source, target, bias="." in name)
        for k, v in layer.state_dict().items():
            state[f"{name}.{k}"] = v
    if not direct:
        state["lora_b.weight"].zero_()
    return state


def fitted(torch, mode, seed, directory, ledger, prompts):
    from safetensors import safe_open

    strict = mode.startswith("strict_")
    name = mode.removeprefix("strict_")
    path = (directory if strict else RESULTS) / "weights" / f"{name}-{seed}.safetensors"
    pin = digest(path)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        cfg = json.loads(source.metadata()["config"])
        tensors = source.keys()
        state = {key: source.get_tensor(key) for key in tensors}
    own_return = name in {
        "standard",
        "smol_standard",
        "smol_ordinary",
        "together",
        "apart",
        "replaced",
    }
    require(
        cfg["seed"] == seed
        and cfg["mode"] == name
        and cfg["steps"] == 384
        and cfg["batch"] == (96 if strict else 48)
        and cfg["n"] == 16
        and cfg["m"] == (5 if strict else 7)
        and cfg["alpha"] == (0 if own_return else 0.5)
        and cfg["lr"] == cfg["entropy"] == 0.005
        and all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in state.values()),
        f"wrong training record in {path}",
    )
    if strict:
        log = path.with_suffix(".jsonl").read_text().splitlines()
        end = json.loads(log[-1])
        require(
            json.loads(log[0]) == {"config": cfg}
            and cfg["protocol"] == PINS["experiments/strict/PROTOCOL.md"]
            and cfg["bank"] == BANK
            and cfg["budget"] == 3
            and cfg["stream"] == 83_000_000
            and cfg["cap"] == 1.0
            and cfg["study"] == "strict"
            and end["step"] == 384
            and end["weights"] == pin,
            f"weight/log disagreement at {path}",
        )
    else:
        require(pin == ledger[f"weights/{path.name}"], f"changed primary weights at {path}")
    if strict or name.startswith("smol"):
        require(all(torch.equal(state[k], prompts[k]) for k in PROMPTS), "wrong frozen vectors")
    return state, pin


def predict(torch, state, bank):
    """Linear projections, optional scalar interpolation, then an SiLU network."""
    functional = torch.nn.functional

    def affine(inputs, prefix):
        return functional.linear(inputs, state[prefix + ".weight"], state.get(prefix + ".bias"))

    grid = None
    if "net.0.weight" not in state:
        if "grid" in state:
            values = state["grid"]
        else:
            diff = affine(affine(state["gate"], "lora_a"), "lora_b")
            v = state["base"] + diff
            rms = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-5)
            values = affine(rms * state["norm"], "readout")
        centered = values - values.mean(0)
        grid = centered * torch.rsqrt(centered.square().mean(0) + 1e-6)

    pieces = []
    for start in range(0, len(bank), 2048):
        x = bank[start : start + 2048, None, :]
        if grid is None:
            hidden = functional.silu(affine(x, "net.0"))
            result = affine(functional.silu(affine(hidden, "net.2")), "net.4")
        else:
            t = x * 16
            left = t.floor().long().clamp_max(15)
            embedded = torch.lerp(grid[left], grid[left + 1], (t - left).unsqueeze(-1))
            hidden = functional.silu(affine(embedded.flatten(-2), "scorer.0"))
            result = affine(hidden, "scorer.2")
        pieces.append(result[:, 0, 0])
    return torch.cat(pieces).numpy()


def verify(studies, directory):
    """Check every bit of every CPU logit for both independently sorted banks."""
    import safetensors
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    path = RESULTS / "audit/provenance/ledger.json"
    require(digest(path) == LEDGER, "original checkpoint ledger changed")
    ledger = json.loads(path.read_bytes())["inputs"]
    source = RESULTS / "models/smol-bank.npz"
    require(digest(source) == BANK, "original scalar activations changed")
    with np.load(source, allow_pickle=False) as arrays:
        prompts = {k: torch.from_numpy(arrays[k]) for k in PROMPTS}
    buffers = [(torch.from_numpy(x), y) for x, y in studies]
    pins = {}
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        for i, label in enumerate(NAMES[2:]):
            mode, raw = label.split(":")
            if mode in {"init", "smol_init", "strict_initial"}:
                state = initial(torch, int(raw), prompts, direct=mode == "init")
            else:
                state, pins[label] = fitted(torch, mode, int(raw), directory, ledger, prompts)
            for x, y in buffers:
                prediction = predict(torch, state, x)
                require(
                    prediction.tobytes() == y[i].tobytes(),
                    f"CPU logits differ for {label} on bank with {len(x)} entries",
                )
    require(len(pins) == 180, "missing trained models")
    return {
        "checkpoints": len(pins),
        "initializations": len(NAMES) - 2 - len(pins),
        "weight_list_sha256": sha256(json.dumps(sorted(pins.items())).encode()).hexdigest(),
        "torch": torch.__version__,
        "safetensors": safetensors.__version__,
        "logits": sum(y.size for _, y in buffers),
    }
