"""Action-specific next-token scoring for a post-protocol, 16-candidate study.

Only the final FFN down projection has a trainable update. The complete
transformer prefix is shared across repeated prompts. See docs/text-policy.md.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from experiments.smol import GGUF_SHA256, _rotate

CONTEXTS = tuple((h, a, b) for h in range(1, 5) for a in range(1, 9) for b in range(a, 17 - a))
RICH_CONTEXTS = tuple((*c, d) for c in CONTEXTS for d in range(4))
PROMPT = (
    "Will this binary probe help identify a single class before the budget runs out? "
    "Answer Yes or No.\nProbes left including this one: {}\n"
    "Remaining classes by outcome: {} or {}\nAnswer:"
)
ANSWERS = (" Yes", " No")


def prompt(context: tuple[int, ...]) -> str:
    """Unwrapped completion prompt. The extended variant adds one public count."""
    literal = PROMPT.format(*context[:3])
    if len(context) == 4:
        extra = f"Redundant informative follow-ups summed across outcomes (capped at three): {context[3]}\n"
        return literal.replace("Probes left", extra + "Probes left")
    return literal


class Model(NamedTuple):
    sha256: str
    layers: int
    width: int
    ffn: int
    heads: int
    kv_heads: int
    head_dim: int
    theta: float
    eps: float
    answers: tuple[int, int]


MODELS = {
    "smol": Model(GGUF_SHA256, 30, 576, 1536, 9, 3, 64, 100_000.0, 1e-5, (9230, 2838)),
    "qwen": Model(
        "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa",
        28,
        1024,
        3072,
        16,
        8,
        128,
        1_000_000.0,
        1e-6,
        (7414, 2308),
    ),
}


def token_ids(model: str, context: tuple[int, ...]) -> list[int]:
    """Fixed BPE spelling, checked on the complete prompt grid by llama_tokenize."""
    h, a, b = context[:3]
    # fmt: off
    if model == "smol":
        start = [20314, 451, 11087, 14540, 724, 2669, 253, 2244, 1128, 1092, 260, 6050,
                 7313, 578, 47, 19842, 9230, 355, 2838, 30, 198]
        budget = [2954, 15454, 2049, 1285, 451, 582, 42, 216]
        middle = [198, 7224, 7978, 4547, 411, 7616, 42, 216]
        either, end, zero = [355, 216], [198, 21350, 42], 32
        extra = [12869, 46083, 17628, 1066, 29, 5835, 36809, 1699,
                 4530, 365, 83, 9441, 418, 1296, 727, 216]
    elif model == "qwen":
        start = [9945, 419, 7868, 21730, 1492, 10542, 264, 3175, 536, 1573, 279, 8039,
                 8473, 700, 30, 21806, 7414, 476, 2308, 624]
        budget = [1336, 9433, 2115, 2670, 419, 825, 25, 220]
        middle = [198, 54745, 6846, 553, 15274, 25, 220]
        either, end, zero = [476, 220], [198, 16141, 25], 15
        extra = [6033, 1241, 517, 38219, 1795, 26761, 65666, 3941,
                 19554, 320, 66, 5677, 518, 2326, 1648, 220]
    else:
        raise ValueError("unknown text model")
    # fmt: on
    if len(context) == 4:
        start.extend([*extra, zero + context[3], 198])
    digits = [zero + int(d) for d in str(b)]
    return [*start, *budget, zero + h, *middle, zero + a, *either, *digits, *end]


def _metadata(model: str, rich=False) -> dict:
    spec = MODELS[model]
    contexts = RICH_CONTEXTS if rich else CONTEXTS
    prompts = [prompt(c) for c in contexts]
    tokens = [token_ids(model, c) for c in contexts]
    return {
        "model": model,
        "gguf_sha256": spec.sha256,
        "contexts": np.asarray(contexts, dtype=np.int32),
        "prompt_sha256": hashlib.sha256("\0".join(prompts).encode()).hexdigest(),
        "tokens_sha256": hashlib.sha256(
            b"".join(np.asarray([-1, *row], dtype="<i4").tobytes() for row in tokens)
        ).hexdigest(),
        "answer_ids": np.asarray(spec.answers, dtype=np.int32),
    }


def _rms(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def _prefixes(model: str, rich=False):
    """One hidden row per distinct token prefix. Paths expand rows for causal attention."""
    sequences = [token_ids(model, c) for c in (RICH_CONTEXTS if rich else CONTEXTS)]
    paths = torch.zeros(len(sequences), max(map(len, sequences)), dtype=torch.long)
    first = torch.zeros_like(paths, dtype=torch.bool)
    nodes = {}
    tokens, positions, last = [], [], []
    for i, sequence in enumerate(sequences):
        parent = -1
        for j, token in enumerate(sequence):
            key = (parent, token)
            if key not in nodes:
                nodes[key] = len(tokens)
                tokens.append(token)
                positions.append(j)
                first[i, j] = True
            parent = nodes[key]
            paths[i, j] = parent
        last.append(parent)
    return np.asarray(tokens), torch.tensor(positions), paths, first, torch.tensor(last)


def _attention(q, k, v, paths, first):
    # Restrict temporary memory on CPU. Padded positions are after real tokens and
    # have no outgoing path to them. Keep only the first occurrence of each node.
    repeat = q.shape[1] // k.shape[1]
    pieces = []
    for rows, keep in zip(paths.split(32), first.split(32), strict=True):
        a = F.scaled_dot_product_attention(
            q[rows].transpose(1, 2),
            k[rows].transpose(1, 2).repeat_interleave(repeat, dim=1),
            v[rows].transpose(1, 2).repeat_interleave(repeat, dim=1),
            is_causal=True,
        )
        pieces.append(a.transpose(1, 2)[keep].flatten(1))
    return torch.cat(pieces)


@torch.no_grad()
def build_bank(model: str, gguf_path: str | Path, *, rich=False, progress=False) -> dict:
    """Run all blocks using float32 projections of one pinned GGUF, layer by layer."""
    spec = MODELS[model]
    start = time.perf_counter()
    path = Path(gguf_path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec.sha256:
        raise ValueError(f"{model} GGUF SHA-256 mismatch: {digest}")

    import gguf

    tensors = {t.name: t for t in gguf.GGUFReader(str(path)).tensors}

    def weight(name, rows=None):
        t = tensors[name + ".weight"]
        raw = t.data if rows is None else t.data[rows]
        value = gguf.dequantize(raw, t.tensor_type)
        return torch.from_numpy(value if value.flags.writeable else value.copy())

    ids, pos, paths, first, last = _prefixes(model, rich)
    h = weight("token_embd", ids)
    d = spec.head_dim
    freq = spec.theta ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    phase = torch.outer(pos.float(), freq).unsqueeze(1)
    cos, sin = phase.cos(), phase.sin()
    if progress:
        print(f"{model} {len(ids)} distinct prefixes, {len(last)} prompts", flush=True)

    def project(x, prefix, name):
        heads = spec.heads if name == "q" else spec.kv_heads
        y = F.linear(x, weight(prefix + "attn_" + name)).view(len(ids), heads, d)
        if name == "v":
            return y
        if model == "smol":
            return _rotate(y, cos, sin)
        # Qwen3 normalizes each Q/K head before half-width rotary pairing.
        y = _rms(y, weight(prefix + "attn_" + name + "_norm"), spec.eps)
        left, right = y.chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, left * sin + right * cos), -1)

    for layer in range(spec.layers):
        prefix = f"blk.{layer}."
        x = _rms(h, weight(prefix + "attn_norm"), spec.eps)
        a = _attention(*(project(x, prefix, name) for name in "qkv"), paths, first)
        h = h + F.linear(a, weight(prefix + "attn_output"))
        x = _rms(h, weight(prefix + "ffn_norm"), spec.eps)
        z = F.silu(F.linear(x, weight(prefix + "ffn_gate"))) * F.linear(
            x, weight(prefix + "ffn_up")
        )
        h = h + F.linear(z, weight(prefix + "ffn_down"))
        if progress and (layer == 0 or (layer + 1) % 5 == 0 or layer + 1 == spec.layers):
            print(
                f"{model} block {layer + 1}/{spec.layers}, {time.perf_counter() - start:.1f}s",
                flush=True,
            )

    head = "output" if "output.weight" in tensors else "token_embd"
    return dict(
        **_metadata(model, rich),
        gate=z[last].numpy(),
        base=h[last].numpy(),
        norm=weight("output_norm").numpy(),
        head=weight(head, list(spec.answers)).numpy(),
    )


class TextPolicy(nn.Module):
    """The frozen bank is external to checkpoints. Only A and B enter the state dict."""

    def __init__(self, bank):
        super().__init__()
        self.model = str(bank["model"])
        if self.model not in MODELS:
            raise ValueError("unknown text model")
        spec = MODELS[self.model]
        self.rich = bank["contexts"].shape == (len(RICH_CONTEXTS), 4)
        self.contexts = RICH_CONTEXTS if self.rich else CONTEXTS
        for key, value in _metadata(self.model, self.rich).items():
            if not np.array_equal(bank[key], value):
                raise ValueError(f"mismatched {key} in text bank")
        self.eps = spec.eps
        for name, shape in (
            ("gate", (len(self.contexts), spec.ffn)),
            ("base", (len(self.contexts), spec.width)),
            ("norm", (spec.width,)),
            ("head", (2, spec.width)),
        ):
            array = bank[name]
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"invalid {name} in text bank")
            self.register_buffer(name, torch.tensor(array), persistent=False)
        index = torch.full((5, 17, 17), -1, dtype=torch.long)
        for i, (h, a, b) in enumerate(CONTEXTS):
            index[h, a, b] = index[h, b, a] = i
        self.register_buffer("index", index, persistent=False)
        self.lora_a = nn.Linear(spec.ffn, 8, bias=False)
        self.lora_b = nn.Linear(8, spec.width, bias=False)
        nn.init.zeros_(self.lora_b.weight)

    def answer_logits(self, rows=slice(None)) -> Tensor:
        """In self.contexts order by default. Columns are the next tokens ' Yes' and ' No'."""
        adapted = self.base[rows] + self.lora_b(self.lora_a(self.gate[rows]))
        return F.linear(_rms(adapted, self.norm, self.eps), self.head)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """Read two signature counts, remaining budget and optionally redundancy."""
        if x.ndim != 3 or x.shape[-1] != 34 or mask.shape != x.shape[:2]:
            raise ValueError("expected [batch, actions, 34] and [batch, actions]")
        if mask.dtype != torch.bool or not mask.any(1).all():
            raise ValueError("expected a boolean mask with at least one choice per row")

        h, a, b = x[..., 32] * 8, x[..., 2] * 16, x[..., 3] * 16
        # journey() pads a solved state with a dummy action. A single signature
        # remains, no test splits it, and log softmax of its sole entry is zero.
        terminal = ((a == 0) & (b == 1)).all(1, keepdim=True) & (mask.sum(1, keepdim=True) == 1)
        pad = ~mask | terminal
        keys = torch.stack((h, a, b), -1).masked_fill(pad.unsqueeze(-1), 1)
        valid = (keys == keys.round()) & (keys >= 1) & (keys <= 16)
        if not valid.all() or (keys[..., 0] > 4).any() or (keys[..., 1:].sum(-1) > 16).any():
            raise ValueError("expected exact 16-row split counts and a budget in 1..4")
        indices = self.index[keys.long().unbind(-1)]
        if self.rich:
            # Per-branch informative tests minus distinct cuts up to polarity.
            # Native divides these counts by menu width m and stores m / 25.
            redundant = (x[..., 18:20] - x[..., 20:22]) * (x[..., 33:34] * 25)
            redundant = redundant.masked_fill(pad.unsqueeze(-1), 0)
            counts = redundant.round()
            if not ((counts >= 0) & ((counts - redundant).abs() < 1e-4)).all():
                raise ValueError("expected native counts for redundant follow-up tests")
            indices = 4 * indices + counts.sum(-1).clamp_max(3).long()
        rows, inverse = indices.unique(return_inverse=True)
        yes, no = self.answer_logits(rows).unbind(-1)
        return (yes - no)[inverse].masked_fill(~mask, -1e9)


def agent(path: str | Path, seed: int | None = None) -> TextPolicy:
    """Initialize the rank-eight adapter around a frozen .npz activation bank."""
    with np.load(path, allow_pickle=False) as bank:
        if seed is None:
            return TextPolicy(bank)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return TextPolicy(bank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rich", action="store_true", help="include redundant follow-up cuts")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output exists: {args.output}")
    torch.set_num_threads(1)
    start, cpu = time.perf_counter(), time.process_time()
    bank = build_bank(args.model, args.gguf, rich=args.rich, progress=True)
    TextPolicy(bank)  # validate the complete bank before writing
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, **bank)
    policy = agent(args.output, seed=0)
    print(
        f"{args.output} {len(policy.contexts)} rows, {sum(p.numel() for p in policy.parameters())} trainable"
    )
    print(f"wall {time.perf_counter() - start:.2f}s, CPU {time.process_time() - cpu:.2f}s")


if __name__ == "__main__":
    main()
