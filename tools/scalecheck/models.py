"""Direct CPU evaluation from tensor archives, without importing the trainer."""

import json
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F

from . import TRAINING, WEIGHTS, require

BLOCK = 2048


def _checkpoint(mode, seed, pins):
    path = WEIGHTS / f"{mode}-{seed}.safetensors"
    data = path.read_bytes()
    pins[path.name] = sha256(data).hexdigest()
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])
    meta = header.pop("__metadata__")
    config = json.loads(meta["config"])
    require((mode, seed) == (meta["mode"], int(meta["seed"])), "checkpoint identity")
    require((mode, seed) == (config["mode"], config["seed"]), "training identity")
    state = {}
    for name, item in header.items():
        require(item["dtype"] == "F32", "expected float32 weights")
        a, b = item["data_offsets"]
        tensor = np.frombuffer(data[start + a : start + b], dtype="<f4").reshape(item["shape"])
        require(np.isfinite(tensor).all(), f"nonfinite tensor in {path.name}")
        state[name] = torch.from_numpy(tensor.copy())
    return state


def _init(seed, bank=None):
    # Preserve the original random draw order, including the projection that
    # is reset to zero after construction. Use identical default Linear draws.
    state = {}

    def layer(name, n, m, bias=True):
        linear = torch.nn.Linear(n, m, bias=bias, dtype=torch.float32, device="cpu")
        state[name + ".weight"] = linear.weight.detach()
        if bias:
            state[name + ".bias"] = linear.bias.detach()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if bank is None:
            layer("net.0", 34, 48)
            layer("net.2", 48, 48)
            layer("net.4", 48, 1)
        else:
            for key in ("base", "gate", "norm"):
                state[key] = bank[key]
            layer("lora_a", 1536, 8, False)
            layer("lora_b", 8, 576, False)
            state["lora_b.weight"].zero_()
            layer("readout", 576, 4, False)
            layer("scorer.0", 136, 64)
            layer("scorer.2", 64, 1)
    return state


def _agents(run, pins):
    for seed in run["seeds"]:
        yield f"init:{seed}", _init(seed)
        for mode in run["modes"]:
            state = _checkpoint(mode, seed, pins)
            yield f"{mode}:{seed}", state
            if mode == "smol":
                yield f"smol_init:{seed}", _init(seed, state)


def _linear(s, layer, x):
    return F.linear(x, s[layer + ".weight"], s.get(layer + ".bias"))


def _grid(s):
    if "net.0.weight" in s:
        return None
    if "grid" in s:
        raw = s["grid"]
    else:
        low = _linear(s, "lora_a", s["gate"])
        hidden = s["base"] + _linear(s, "lora_b", low)
        hidden = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + 1e-5)
        raw = _linear(s, "readout", hidden * s["norm"])
    centered = raw - raw.mean(0)
    return centered * torch.rsqrt(centered.square().mean(0) + 1e-6)


def _score(s, x):
    grid = _grid(s)
    scores = []
    for batch in x.split(BLOCK):
        if grid is None:
            a = F.silu(_linear(s, "net.0", batch))
            b = F.silu(_linear(s, "net.2", a))
            y = _linear(s, "net.4", b)
        else:
            pos = batch * 16
            j = pos.long().clamp_max(15)
            values = torch.lerp(grid[j], grid[j + 1], (pos - j).unsqueeze(-1))
            h = F.silu(_linear(s, "scorer.0", values.flatten(-2)))
            y = _linear(s, "scorer.2", h)
        scores.append(y.reshape(-1))
    return torch.cat(scores).numpy()


@torch.no_grad()
def inference(features):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run = json.loads(TRAINING.read_text())
    x = torch.from_numpy(features).unsqueeze(1)
    restricted = x.clone()
    restricted[:, :, 20:32] = 0
    names, pins, scores = [], {}, []
    for name, state in _agents(run, pins):
        names.append(name)
        scores.append(_score(state, restricted if name.startswith("smol_summary:") else x))
    require(len(pins) == 120 and len(set(names)) == len(names) == 144, "policy inventory")
    logits = np.stack(scores)
    require(logits.dtype == np.float32 and np.isfinite(logits).all(), "invalid logits")
    return names, pins, logits


def rounded(logits):
    scaled = np.rint(logits.astype(np.float64) * 100000)
    require(np.max(np.abs(scaled)) < 2**31, "logit range")
    return scaled.astype(np.int32)
