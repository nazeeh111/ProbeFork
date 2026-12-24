"""Joint selection and reporting from public history and one scalar return."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn


class Noise(NamedTuple):
    """Gumbel draws for tests and verdicts, logistic draws for inclusion."""

    tests: Tensor
    inclusion: Tensor
    verdict: Tensor


class Play(NamedTuple):
    tests: Tensor
    readings: Tensor
    members: Tensor
    choice: Tensor
    log_probability: Tensor


def representative_keys(keys: Tensor) -> tuple[Tensor, Tensor]:
    """Return a shared noise index and a single score term per nonempty group."""
    same = keys.unsqueeze(1) == keys.unsqueeze(2)
    first = same.long().argmax(2)
    return first, first == torch.arange(keys.shape[1])


def categorical(logits: Tensor, noise: Tensor | None) -> tuple[Tensor, Tensor]:
    if noise is None:
        return logits.argmax(1), logits.new_zeros(logits.shape[0])
    choice = (logits.detach() + noise).argmax(1)
    score = logits.log_softmax(1).gather(1, choice[:, None]).squeeze(1)
    return choice, score


class Agent(nn.Module):
    """22 trainable numbers, shared across candidate rows and tests."""

    def __init__(self, seed: int):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)

        def normal(*shape):
            return nn.Parameter(0.2 * torch.randn(*shape, dtype=torch.float64, generator=generator))

        self.temperatures = normal(2)
        self.scales = normal(4, 2)
        self.membership = nn.Parameter(torch.zeros(5, dtype=torch.float64))
        self.verdict = nn.Parameter(torch.zeros(7, dtype=torch.float64))

    def weights(self) -> dict:
        return {name: p.detach().tolist() for name, p in self.named_parameters()}

    @classmethod
    def from_weights(cls, weights: dict) -> Agent:
        model = cls(0)
        model.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k, v in weights.items()})
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("nonfinite parameter")
        return model.eval()

    def selector(self, predictions: Tensor, mismatch: Tensor, remaining: int) -> Tensor:
        # Soft attention over rows. A temperature is free to have either sign.
        log_w = self.temperatures[:, None] * mismatch[:, None, :]
        probability = torch.bmm(log_w.softmax(2), predictions)
        balance = 4 * probability * (1 - probability)
        return (self.scales[remaining - 1, :, None] * balance).sum(1)

    def reporter(self, predictions: Tensor, proposal: Tensor) -> Tensor:
        # Statistics use *the agent's own proposal*, including when it is wrong.
        size = proposal.sum(1).to(predictions)
        u = torch.reciprocal(size.clamp_min(1))
        positives = torch.bmm(proposal.to(predictions)[:, None, :], predictions).squeeze(1)
        minority = torch.minimum(positives, size[:, None] - positives)
        a, b, c, d, e, f, g = self.verdict
        labels = torch.stack([a + b * u, c + d * u], dim=1)
        cuts = (e + f * u)[:, None] + g * minority
        return torch.cat((labels, cuts), dim=1)

    def proposal(
        self, mismatch: Tensor, patterns: Tensor, mode: str, noise: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        logits = self.membership[mismatch]
        if noise is None:
            return logits >= 0, logits.new_zeros(logits.shape[0])
        if mode == "row":
            groups = torch.arange(logits.shape[1]).expand_as(mismatch)
        elif mode == "pattern":
            groups = patterns
        elif mode in ("count", "frozen"):
            groups = mismatch
        else:
            raise ValueError(f"unknown exploration {mode}")
        first, score_once = representative_keys(groups)
        selected = logits.detach() + noise.gather(1, first) >= 0
        sign = torch.where(selected, logits, -logits)
        return selected, (nn.functional.logsigmoid(sign) * score_once).sum(1)


def interact(
    agent: Agent,
    predictions: Tensor,
    truth: Tensor,
    horizon: int,
    mode: str,
    noise: Noise | None = None,
    *,
    blind: bool = False,
) -> Play:
    """Batched simulator. The hidden answers are looked up only after each choice."""
    batch, rows, width = predictions.shape
    if not 1 <= horizon <= min(4, width):
        raise ValueError("use one through four distinct measurements")
    if blind and noise is not None:
        raise ValueError("the no-feedback ablation is for greedy deployment")
    idx = torch.arange(batch)
    mismatch = torch.zeros((batch, rows), dtype=torch.long)
    patterns = torch.zeros_like(mismatch)
    used = torch.zeros((batch, width), dtype=torch.bool)
    tests, readings = [], []
    log_p = predictions.new_zeros(batch)
    for step in range(horizon):
        inputs = torch.zeros_like(mismatch) if blind else mismatch
        logits = agent.selector(predictions, inputs, horizon - step)
        if mode == "frozen":
            logits = logits.detach()
        choice, lp = categorical(
            logits.masked_fill(used, -torch.inf), None if noise is None else noise.tests[step]
        )
        log_p = log_p + lp
        # A fresh mask avoids modifying the saved backward-pass input.
        used = used.scatter(1, choice[:, None], True)
        column = predictions[idx, :, choice]
        answer = column[idx, truth]
        missed = column != answer[:, None]
        mismatch = mismatch + missed
        patterns = 2 * patterns + missed
        tests.append(choice)
        readings.append(answer)
    proposal, lp = agent.proposal(
        mismatch, patterns, mode, None if noise is None else noise.inclusion
    )
    answer, lv = categorical(
        agent.reporter(predictions, proposal), None if noise is None else noise.verdict
    )
    return Play(torch.stack(tests, 1), torch.stack(readings, 1), proposal, answer, log_p + lp + lv)
