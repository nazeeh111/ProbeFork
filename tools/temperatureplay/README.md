# Replaying the temperature study

The [replay receipt](evidence.json) covers all 992 systems in the six
[catalogs](../../results/temperature/data). Across 3,047,424 histories and 10,107,969
measurement purchases, every action, stopping point, charge, surviving set, proposal,
winning verdict, refusal witness and acceptance decision matched. The largest absolute
difference between the float64 replay and archived float32 verdict logits was
0.000018021 on the homometric systems, below the 0.00005 limit.

## Reproduce the comparison

Run from a source checkout with the train dependencies (NumPy 2, CPU PyTorch and
safetensors) and a C++17 compiler available as `c++`. The audit builds a small shared
library in a temporary directory. Use one CPU thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m tools.temperatureplay.selftest
python3 -B -m tools.temperatureplay
```

The reference run used arm64 macOS, Python 3.12.13, NumPy 2.5.5, PyTorch 2.15.0,
safetensors 0.8.0 and Apple Clang 21.0.0.

The self-test needs only the older study. It compares public summaries with the earlier
Python implementation, compares message aggregation with NumPy and replays both
budgets and arms on eight earlier circuit systems for all twelve model pairs. The random
control uses the complete 160-system cohort to preserve its generator order. Deliberate
errors cover the source hashes, skipped seeds, polarity of a probe, a path, a repeated
purchase, charge, surviving and proposed sets, truth, a refusal witness, acceptance and
one raw logit.

The second command checks the reconstructed receipt against `evidence.json`. Use
`--print` to emit a new receipt to standard output while retaining every semantic check.
`--root` selects a local alternative to `results/temperature` with the same file layout.

## What is checked

The replay loads the original weights. It reconstructs the archived actions and
reports without importing the production simulator, policy, reader or experiment kernel.

* [Designs](designs.py) pins the [protocol](../../experiments/temperature/PROTOCOL.md),
  stream order and seed roster. It checks the protocol, cohort and all 47 `older`
  file hashes in the [data receipt](../../results/temperature/data/receipt.json).
  The `source_receipt` digest covers the canonical JSON, including the full skipped
  seed map. The only gap was optical seed `137000208`, recorded as a collision.
  The [placement checks](../placementcheck/data.py) reconstruct the first 41 exclusion
  files. We add all five menu signatures and the physical identities from each of the
  six placement files. This yields 15,824 distinct systems and 56,601 distinct menu
  signatures. Identity uses the apparatus and the unordered list of candidates.
  A menu signature uses its width and the sorted multiset of sorted Hamming distances
  from each row. This is the protocol's collision screen. Equality can also group
  nonisomorphic menus.
* The [independent simulator](../unknowncheck/physical.py) computes the six common
  readings and three possible additions on all sixteen names. It evaluates the circuit
  gates under each fault and checks optical power both by complex field addition and
  by the pair-displacement formula. Signed apertures must include their planted
  inversion pairs. The [mask checker](../creditcheck/population.py) groups positive
  masks by full displacement counts and checks that homometric twins remain different
  after translation and inversion. The [context audit](../check_contexts.py) also
  evaluates the circuit output across all 256 stimuli. Each of the four menus must
  reproduce the expected base readings, polarity, word classes and matching constraints.
  The replay checked 142,848 readings at distinct probe positions and
  428,544 positions in the four archived menus.
* [Policy replay](actions.py) constructs one decision per nonempty set of names still
  consistent with past observations. A decision is broadcast to all those names before
  the next observation. The independently generated tree must match every archived
  purchase and stopping position, including padding. Random choices consume one
  cohort-wide stream per arm and budget, with positive branches before negative
  branches. Entropy maximizes the smaller side of a split. Rollout counts the names
  resolved by following entropy after the first split, breaks ties by balance and replans
  after observing each answer. Both prefer earlier columns on remaining ties.
* [Frozen models](models.py) verifies an ordered digest of all 24 original checkpoint
  files. It rebuilds the 34 inputs for each legal action [in C++](aggregate.cpp) and
  uses the independent context audit's CPU PyTorch implementation to score actions.
  The reader uses separate float64 inference in NumPy with C++ message aggregation.
  Its inputs are the candidate mismatches on paid coordinates, the full-word distances
  and a self-edge flag. The reader shares computations only across identical inputs
  within one menu and seed. It receives no policy label.
* [Reports](evidence.py) reconstructs each surviving set and correct verdict by projecting
  full words onto the purchased coordinates. A refusal must give the first measurement
  separating the proposed set if one exists. Acceptance requires the correct verdict,
  the exact surviving set and the required witness. The history count includes
  repeated baseline paths evaluated under different readers. Each raw score
  must agree to absolute error at most 0.00005. Predicted sets and winning classes must
  agree exactly. The receipt permits 1e-10 variation in the reported maximum error for
  float64 arithmetic.

## Scope

The receipt accounts for skipped and retained seeds in order and independently checks
the retained designs. It does not regenerate seed banks or establish the stated reason
for each skipped seed. A matching decision tree establishes compatibility with the
specified nonanticipating policy. Runtime information flow, model training, calibration
optimization and statistical intervals are outside this check. The historical files,
saved checkpoints, public numerical libraries and the earlier independent checks above
are shared dependencies.
