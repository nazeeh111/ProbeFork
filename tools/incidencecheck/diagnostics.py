"""Local negative controls against the real records. No archive is modified."""

from __future__ import annotations

from collections import Counter
from unittest.mock import patch

from . import fit, require
from .core import initial
from .deployment import archive, learned


def reject(fn, token):
    try:
        fn()
    except ValueError as exc:
        require(token in str(exc), f"unexpected rejection: {exc}")
        return
    raise ValueError("undetected corruption " + token)


def faults(folder, *, smoke=False):
    """Replay a corrupted first update and score a corrupted decision panel."""
    seed = 408 if smoke else fit.SEEDS[0]
    pairs = fit.inputs()
    logs, arrays, weights = fit.read(folder, "paired", seed)
    checked = []
    for key, reason in (
        ("exposure", "draws"),
        ("tests", "tests"),
        ("reward", "reward"),
        ("multiplier", "multiplier"),
        ("gradient", "clipped gradient"),
    ):
        metadata = logs
        modified = arrays.copy()
        if key == "exposure":
            metadata = [{**logs[0], "exposure": "wrong"}, *logs[1:]]
        else:
            modified[key] = arrays[key].copy()
            modified[key].flat[0] += 1
        with patch.object(fit, "read", return_value=(metadata, modified, weights)):
            reject(lambda: fit.verify_one(folder, pairs, "paired", seed), reason)
        checked.append(key)
    file = "training-3.npz" if smoke else "aperture-3.npz"
    panel = archive(folder / "deploy" / file)
    original = panel["original"][:3, 0]
    perm = panel["perm"][:3]
    w = initial(seed)
    networks = {f"initial:{seed}": {k: v.detach().double() for k, v in w.items()}}
    tests = panel["tests"][0, :1, :3]
    roots = panel["root"][0, :1, :3]

    def run(tests, roots):
        return learned(original, perm, 3, networks, tests, roots, Counter())

    run(tests, roots)
    wrong = roots.copy()
    wrong[0, 0, 0] += 1
    reject(lambda: run(tests, wrong), "root scores")
    checked.append("opening logit")
    for i, label in enumerate(("opening on just one truth", "interior action", "last action")):
        wrong = tests.copy()
        wrong[0, 0, 1, i] = (int(wrong[0, 0, 1, i]) + 1) % 7
        reject(lambda an_edit=wrong: run(an_edit, roots), f"learned decision {i + 1}")
        checked.append(label)
    return checked
