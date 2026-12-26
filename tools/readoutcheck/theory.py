"""Closed forms for score, cost, and the complete explanation's class sizes."""

from __future__ import annotations

from fractions import Fraction as Q

from .literal import SETTINGS, members, require

F1, HALF, QUARTER = Q(1), Q(1, 2), Q(1, 4)


def constants(h):
    """Cost of a two-label search, a variable then fixed label, and one label."""
    return Q(2 * h + 3, 4), Q(h + 2, 2), Q(h + 3, 4)


def data(mask):
    g = mask.bit_count()
    histogram = [sum((SETTINGS[i] >> j) & 1 for i in members(mask)) for j in range(4)]
    fixed = [j for j, v in enumerate(histogram) if v in (0, g)]
    return g, histogram, fixed


def rates(h, mask):
    """Return three (success, mean purchases) pairs and the third score's decomposition."""
    require(type(h) is int and h >= 3, "invalid budget", h)
    require(type(mask) is int and 1 <= mask < 64, "empty or invalid group", mask)
    g, f, fixed = data(mask)
    a, b, c = constants(h)
    if g == 1:
        return ((F1, h),) * 3, (F1, 0, 0)

    delta = max(f) - min(f)
    assisted = (HALF + Q(delta, 2 * g), h if delta else a)
    specimen = (HALF, a)
    if fixed:
        if len(fixed) == 1:
            complete = (HALF, b)
            mixture = (Q(1, 12), Q(1, 6), QUARTER)
        else:
            complete = (HALF, a)
            mixture = (0, HALF, 0)
    else:
        complete = (QUARTER + Q(delta, 4 * g), h if delta else c)
        # Context first maximizes the frequency on each parity. In the
        # regular case an early positive has this same class size.
        mixture = [0] * 3
        for k in (max(f), g - min(f)):
            mixture[k - 1] += Q(k, 4 * g)
        mixture = tuple(mixture)
    return (assisted, specimen, complete), mixture


def frontier(h, local, bits):
    """Optimize the code as well as the policy under a uniform setting."""
    require(type(h) is int and h >= 3, "invalid budget", h)
    require(type(local) is bool, "invalid locality")
    require(type(bits) is int and 0 <= bits <= 3, "invalid bit count")
    a, b, c = constants(h)
    perfect = F1, h
    assisted = ((HALF, a), (Q(5, 6), h), perfect, perfect)[bits]
    if local:
        specimen = ((HALF, a), (HALF, a), (Q(2, 3), (h + 2 * a) / 3), perfect)[bits]
        complete = ((QUARTER, c), (HALF, b), (Q(2, 3), (h + 2 * a) / 3), perfect)[bits]
        split = (Q(1, 3), Q(1, 3), 0)
    else:
        specimen = ((HALF, a), (Q(7, 12), (h + 5 * a) / 6), (Q(3, 4), (h + a) / 2), perfect)[bits]
        complete = ((QUARTER, c), (HALF, b), (Q(3, 4), (h + b) / 2), perfect)[bits]
        split = (Q(13, 24), Q(1, 12), Q(1, 8))
    mixture = ((0, 0, QUARTER), (Q(1, 12), Q(1, 6), QUARTER), split, (F1, 0, 0))[bits]
    return (assisted, specimen, complete), mixture


def mode(h, mask, target):
    """One attaining policy. The controller knows a group, not the true setting.

    Return a mapping from measurement histories to purchases of individual
    context and label bits. The final tree never relies on any interim verdict.
    """
    require(target in range(3), "unknown objective", target)
    g, f, fixed = data(mask)
    indicators = list(range(h - 1, h + 3))
    contexts = list(range(h - 1))
    ordinary = contexts[:-1]
    plan = {}

    def append(history, tests):
        if tests:
            plan[history] = tests[0]
            for b in range(2):
                append((*history, (tests[0], b)), tests[1:])

    def early(first, finish, other=None):
        plan[()] = indicators[first]
        append(((indicators[first], 1),), finish)
        if other is not None:
            no = ((indicators[first], 0),)
            plan[no] = indicators[other]
            append((*no, (indicators[other], 1)), ordinary)

    if (
        g == 1
        or (target == 0 and max(f) > min(f))
        or (target == 2 and not fixed and max(f) > min(f))
    ):
        append((), contexts)
        for x in range(1 << len(contexts)):
            history = tuple((j, (x >> j) & 1) for j in contexts)
            label = f.index(max(f) if x.bit_count() % 2 == 0 else min(f))
            plan[history] = indicators[label]
    elif target != 2:
        early(0, ordinary, 1)
    elif len(fixed) == 2:
        early(fixed[0], ordinary, fixed[1])
    elif fixed:
        early((fixed[0] + 1) % 4, contexts, fixed[0])
    else:
        early(0, contexts)
    return plan
