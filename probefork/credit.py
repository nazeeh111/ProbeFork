"""Optional terminal training credit for joint acquisition and reporting.

Keep the ordinary signed reward as the performance measure. The additional
bit and utility are computed only from a trusted noiseless transcript.
"""

from __future__ import annotations

from dataclasses import dataclass

from .core import History, Report, Table, verify


@dataclass(frozen=True)
class Credit:
    conclusive: bool
    reward: int
    utility: int


def priority_reward(n: int, conclusive: bool, reward: int) -> int:
    """Prioritize ability to certify on a finite uniform panel.

    Every maximizer of expected undiscounted utility among deterministic
    trees on a fixed panel maximizes the number of conclusive rows, breaking
    ties by the original signed reward. No such claim holds for arbitrary
    model sharing, inexact optimization or another hypothesis prior.
    """
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive candidate count")
    if type(conclusive) is not bool or type(reward) is not int or reward not in (-1, 0, 1):
        raise ValueError("expected a Boolean evidence bit and integer reward")
    if reward >= 0 and conclusive != bool(reward):
        raise ValueError("inconsistent signed grade and evidence bit")
    return reward if conclusive else reward - 2 * n


def training_credit(table: Table, history: History, report: Report, *, budget: int) -> Credit:
    """Score a completed submission. This does not authenticate the input record."""
    if (
        type(history) not in (list, tuple)
        or type(budget) is not int
        or budget < len(history)
        or any(type(row) not in (list, tuple) or len(row) != 2 for row in history)
    ):
        raise ValueError("invalid transcript or budget")
    conclusive = not table.splitters(table.survivors(history))
    reward = int(conclusive) if verify(table, history, report, budget=budget) else -1
    return Credit(conclusive, reward, priority_reward(table.n, conclusive, reward))
