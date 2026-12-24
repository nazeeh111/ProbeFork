# Contributing to ProbeFork

An especially useful contribution is a small example where an apparently reasonable experiment fails. Send the public candidate library, legal tests, budget, transcript and the claim at issue. Include a hidden row only in a **separate** replay fixture. Explain how to distinguish a bug, an impossible diagnosis and a missing candidate.

## Start locally

Use Python 3.11 or newer. From a source checkout, run the following before making changes.

~~~sh
make smoke
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[gym,test]'
python -m pytest -q
~~~

The portable checks run without site packages. The tests report which optional dependencies were absent. Install the matching extras from [pyproject.toml](pyproject.toml) for the area you change. If you change training, run `python -m experiments.native` and `python -m examples.train_transfer work/my-run` with `.[train]` installed. Use a new directory under `work/` for each study. The [reproduction guide](docs/reproduce.md) separates the small training example, full fits, replay and independent checks.

## Keep the task falsifiable

- **New mechanisms** need an executable forward model, candidate generator, held-out family and at least one independent way to check the observations. A table replay should identify the source, transformation, units and license. Keep the simulator's private row, random state and generation metadata out of policy messages.
- **New matches** should state what is held fixed. Check every named row and fixed subset whenever the claim requires it. Retain the population of failed searches and the sampling rule for a prevalence estimate. Keep hand-selected counterexamples separate.
- **New planners** should agree with exhaustive search on small inputs. Include an impossible task, insufficient budget, a genuine tie, redundant readings and a forged certificate. For a claim of optimality, verify all competing actions independently. A witness of success is only a lower bound.
- **New training results** should declare the comparison and evaluation population before fitting. Report training exposure, priors, compute, tie rules, exact or classical baselines, uncertainty units and all seeds. Separate the information available during training, design and deployment. A paired comparison must keep both arms of the same system in the same split. Include failures and unsupported conclusions.
- **New release inputs** need redistributable terms, attribution and enough provenance to reconstruct them. Exclude credentials, private inputs, compiled local libraries and absolute machine paths.

## Before opening a change

Explain what a user can now do, provide a command that exercises it, and report which checks ran or were skipped. Use small regression fixtures in `tests/`. If a change affects the meaning of a saved result, keep the original protocol and evidence intact and give the new study its own name. Several replay checks bind input and source bytes. Avoid formatting changes to those files in an unrelated patch.

| Area | Additional check |
|---|---|
| Package | Test a wheel outside the checkout with no optional dependencies |
| Browser labs | Run `make demo` with Node 18+ and check mouse, keyboard and narrow layouts in a browser |
| Documentation | Run `python -BS -m tools.check_documentation --working` |
| Manuscript | Run `make paper` then `make check-paper` with the [build dependencies](docs/reproduce.md#demo-and-manuscript) |
| Formal proofs | Follow the [Lean guide](formal/README.md) and run `make proof` |

## Cutting a release

The [manifest](SHA256SUMS) describes a complete distribution. Ordinary development changes can differ from it. Use `make verify` on an original release. For a new release, inspect staged names and licensing, rebuild the examples and publication files that changed, and update the version in [CITATION.cff](CITATION.cff) and [pyproject.toml](pyproject.toml) together. Stage the intended public files first. The release builder refuses unstaged changes and untracked public files.

~~~sh
git diff --cached --stat
python -BS -m tools.evidence --write
git add SHA256SUMS
python -BS -m tools.evidence --index
python -BS -m tools.check_documentation
python -BS -m tools.evidence --index --zip work/ProbeFork-release.zip
~~~

Use an unused archive name. Extract the ZIP outside the checkout, run `make verify`, `make smoke` and `make demo` there, and inspect the paper. These steps prepare local files. They do not publish a release.
