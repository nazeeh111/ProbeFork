# Check the proof reports and deliberately false inputs

The [core Lean script](../../formal/check.sh) checks proofs directly with Lean 4.36.0. This additional audit verifies that each expected dependency declaration is present in order, unique, and uses only the three allowed axioms. It also tests the rejection paths.

~~~sh
python -BS -m tools.leancheck
~~~

Run in the full repository with the pinned Lean version available. This copies the source tree to a new folder under `work`, invokes the core check without a previous build and compares against the [source hashes and counts](lean.json) and [200 dependency reports](declarations.txt). The evidence here was captured from a clean copy. To inspect existing outputs after `sh formal/check.sh`, use `python -BS -m tools.leancheck --compiled .` from the root. This shortcut trusts the provenance of local compiled files.

The test creates four damaged reports in memory. One omits an entry, one repeats a declaration, one inserts an unsupported axiom and one alters a declaration name. Every variant must fail. The files [Negative.lean.in](Negative.lean.in) and [Counterchecks.lean.in](Counterchecks.lean.in) contain deliberately incorrect checks. Lean must refute eleven propositions by reduction and reject two attempted applications with incompatible types. These inputs are outside the formal source tree. They test the validator. They do not constitute new positive results.

The [replacement and ratio](../namedbound/README.md) and [first-budget bounds](../firstdeadline/README.md) have separate checked extensions. The asymptotic examples and exhaustive population searches in the paper include steps outside Lean.
