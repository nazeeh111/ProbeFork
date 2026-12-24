"""Reject plausible but incorrect correspondence records in memory."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from tools import check_contexts as ref
from tools.gradcheck import verify_partners as prior
from tools.gradcheck.probes import rejects

from . import cohorts, fit


def verify(folder):
    pairs, bank = fit.load_inputs()
    features = fit.shared.feature_lookup(pairs)
    _, log, base, weights = fit.read_run(folder, "shuffled", 101, pairs, bank)
    _, _, aligned, _ = fit.read_run(folder, "aligned", 101, pairs, bank)
    result = {}

    def test(changed):
        fit.replay("shuffled", 101, pairs, bank, features, log, base | changed, weights)

    # Change the first order to another valid permutation, preserving
    # its fixed points, inverse pairing and number of sampled cases.
    reversed_order = base["permutation"].copy()
    reversed_order[0] = np.argsort(reversed_order[0], axis=1)
    result["inverse_permutation"] = rejects(
        lambda: test({"permutation": reversed_order}), "step 1 permutations"
    )
    result["registered_credit"] = rejects(
        lambda: test({"multiplier": aligned["multiplier"]}), "step 1 credit"
    )
    result["registered_gradient"] = rejects(
        lambda: test({"gradient": aligned["gradient"]}), "step 1 first gradient"
    )

    # Substitute a complete legal tree for the wrong checkpoint. It
    # passes public-history consistency and still fails policy recovery.
    d = ref.archive(folder / "paths/aperture-3-left.npz")
    a = list(d["names"]).index("aligned:101")
    cols = d["columns"]
    path = d["traces"][a]
    ref.replay(cols, path[None])

    def matrix(i, live, h):
        return ref.features(tuple(map(int, cols[i])), live, h)

    result["wrong_fitted_policy"] = rejects(
        lambda: prior.decision_check(cols, path, weights, matrix), "wrong policy move"
    )
    fabricated = path.copy()
    fabricated[0, 1, 0] = (fabricated[0, 0, 0] + 1) % 7
    result["hidden_row_action"] = rejects(
        lambda: ref.replay(cols, fabricated[None]), "choice depends on unobserved truth"
    )

    # An unnamed permutation is invisible to a multiset fingerprint.
    # A physical reconstruction must catch the registration error.
    row = cohorts.read_cohort(folder, "aperture")[0]
    altered = copy.deepcopy(row)

    def swap(c):
        return (c & ~3) | ((c & 1) << 1) | ((c & 2) >> 1)

    altered["columns"]["right"] = [swap(x) for x in row["columns"]["right"]]
    cohorts.fingerprints(altered)
    result["wrong_truth_registration"] = rejects(
        lambda: cohorts.optics(altered, False), "physical predictions"
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=fit.FOLDER)
    print(json.dumps(verify(p.parse_args().folder), indent=2))
