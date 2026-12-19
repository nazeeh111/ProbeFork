"""A scalar encoder from SmolLM2, with LoRA on the last FFN down projection.

The expensive part is fixed for 17 numeric strings. Training differentiates
through the final projection update, RMS norm, interpolation and action scorer.
See docs/smol.md for provenance, tests and the limits of this representation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

GGUF_SHA256 = "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53"
GRID = 17
DIM = 576
FFN = 1536
EPS = 1e-5


class Bank(NamedTuple):
    """The final token of each scalar prompt, ordered from zero to one."""

    gate: Tensor  # input to blk.29.ffn_down
    base: Tensor  # residual after the unmodified down projection
    norm: Tensor  # final RMSNorm weight


def _token_ids() -> np.ndarray:
    # Exact llama.cpp tokenization of "Value: {i / 16:.4f}\n", no BOS or EOS.
    # The digest check pins the vocabulary. There is no general text tokenizer.
    rows = []
    for i in range(GRID):
        whole, fraction = f"{i / 16:.4f}".split(".")
        rows.append(
            [9763, 42, 216, 32 + int(whole), 30, *(32 + int(d) for d in fraction), 198]
        )
    return np.asarray(rows, dtype=np.int64)


def _rms(x: Tensor, weight: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS) * weight


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # GGUF stores adjacent rotary pairs. Hugging Face uses half-width pairs.
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


@torch.no_grad()
def build_bank(gguf_path: str | Path) -> Bank:
    """Evaluate the pinned Q4_1 file, one layer at a time, entirely on CPU."""
    path = Path(gguf_path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != GGUF_SHA256:
        raise ValueError(f"SmolLM2 GGUF SHA-256 mismatch: {digest.hexdigest()}")

    import gguf

    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}

    def load(name: str, rows: np.ndarray | None = None) -> Tensor:
        tensor = tensors[name + ".weight"]
        raw = tensor.data if rows is None else tensor.data[rows]
        decoded = gguf.dequantize(raw, tensor.tensor_type)
        # Own the few unquantized vectors backed directly by the read-only map.
        return torch.from_numpy(decoded if decoded.flags.writeable else decoded.copy())

    h = load("token_embd", _token_ids())
    batch, length, _ = h.shape
    freq = 100_000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    phase = torch.outer(torch.arange(length, dtype=torch.float32), freq)
    cos, sin = phase.cos(), phase.sin()
    for layer in range(30):
        prefix = f"blk.{layer}."
        x = _rms(h, load(prefix + "attn_norm"))
        q = (
            F.linear(x, load(prefix + "attn_q"))
            .view(batch, length, 9, 64)
            .transpose(1, 2)
        )
        k = (
            F.linear(x, load(prefix + "attn_k"))
            .view(batch, length, 3, 64)
            .transpose(1, 2)
        )
        v = (
            F.linear(x, load(prefix + "attn_v"))
            .view(batch, length, 3, 64)
            .transpose(1, 2)
        )
        a = F.scaled_dot_product_attention(
            _rotate(q, cos, sin),
            _rotate(k, cos, sin).repeat_interleave(3, dim=1),
            v.repeat_interleave(3, dim=1),
            is_causal=True,
        )
        h = h + F.linear(a.transpose(1, 2).flatten(-2), load(prefix + "attn_output"))
        x = _rms(h, load(prefix + "ffn_norm"))
        z = F.silu(F.linear(x, load(prefix + "ffn_gate"))) * F.linear(
            x, load(prefix + "ffn_up")
        )
        h = h + F.linear(z, load(prefix + "ffn_down"))
    return Bank(z[:, -1].clone(), h[:, -1].clone(), load("output_norm").clone())


def random_bank(seed: int = 0, *, like: Bank | None = None) -> Bank:
    """Independent Gaussian activations, optionally matching three aggregate RMS scales."""
    rng = torch.Generator().manual_seed(seed)
    values = Bank(
        torch.randn(GRID, FFN, generator=rng),
        torch.randn(GRID, DIM, generator=rng),
        torch.ones(DIM),
    )
    if like is None:
        return values
    return Bank(
        *(
            x * (y.square().mean() / x.square().mean()).sqrt()
            for x, y in zip(values, like, strict=True)
        )
    )


class SmolPolicy(nn.Module):
    """Shared per-action scorer. Each input coordinate is in [0, 1]."""

    def __init__(self, n_features: int, bank: Bank, rank: int = 8, width: int = 64):
        super().__init__()
        if min(n_features, rank, width) <= 0:
            raise ValueError("n_features, rank and width must be positive")
        self.n_features = n_features
        for name, t, shape in zip(
            Bank._fields, bank, [(GRID, FFN), (GRID, DIM), (DIM,)], strict=True
        ):
            if (
                t.shape != shape
                or t.dtype != torch.float32
                or not torch.isfinite(t).all()
            ):
                raise ValueError(f"invalid {name} in scalar bank")
            self.register_buffer(name, t.detach().clone())
        self.lora_a = nn.Linear(FFN, rank, bias=False)
        self.lora_b = nn.Linear(rank, DIM, bias=False)
        nn.init.zeros_(self.lora_b.weight)
        self.readout = nn.Linear(DIM, 4, bias=False)
        self.scorer = nn.Sequential(
            nn.Linear(4 * n_features, width), nn.SiLU(), nn.Linear(width, 1)
        )

    def hidden_grid(self) -> Tensor:
        """Equivalent to replacing W_down by W_down + B @ A, then normalizing."""
        return _rms(self.base + self.lora_b(self.lora_a(self.gate)), self.norm)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """Return masked logits of shape [batch, actions] with True for allowed actions."""
        if x.ndim != 3 or x.shape[-1] != self.n_features or mask.shape != x.shape[:2]:
            raise ValueError("expected [batch, actions, features] and [batch, actions]")
        if not torch.all((x >= 0) & (x <= 1)):
            raise ValueError("features must be finite in [0, 1]")
        if mask.dtype != torch.bool or not mask.any(dim=1).all():
            raise ValueError(
                "expected a boolean mask with at least one legal action per state"
            )
        code = self.readout(self.hidden_grid())
        # Normalize over the fixed 17-point grid, never over the current batch.
        centered = code - code.mean(dim=0)
        code = centered * torch.rsqrt(centered.square().mean(dim=0) + 1e-6)
        pos = x.to(code.dtype) * (GRID - 1)
        lo = pos.long().clamp_max(GRID - 2)
        values = torch.lerp(code[lo], code[lo + 1], (pos - lo).unsqueeze(-1))
        logits = self.scorer(values.flatten(-2)).squeeze(-1)
        return logits.masked_fill(~mask, -1e9)
