# Commands run from a source checkout. Use PYTHON=/path/to/python as needed.
PYTHON ?= python3
OUT ?= work/reproduction
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export VECLIB_MAXIMUM_THREADS = 1

.PHONY: help verify smoke example test native demo paper check-paper proof proof-all plan regenerate fit compare replay

help:
	@echo "make smoke        Exercise four domains, the packaged policy and proof checking"
	@echo "make verify       Verify the complete source release and local documentation"
	@echo "make example      Run a short two-policy CPU training and transfer experiment"
	@echo "make test         Run the test suite with installed optional dependencies"
	@echo "make demo         Check all five standalone demos with Python and Node"
	@echo "make replay       Verify all primary trajectories by policy re-execution"
	@echo "make plan         Print the full main-study commands without executing"
	@echo "make regenerate   Rebuild the original data and reference archives"
	@echo "make fit          Train and evaluate the main study in OUT"
	@echo "make compare      Compare an existing full fit to the release"
	@echo "make proof        Verify the core Lean development and axiom reports"
	@echo "make proof-all    Also verify the replacement bounds and validator controls"
	@echo "make paper        Rebuild the paper, figures and arXiv source"
	@echo "make check-paper  Check tables, citations and both PDF builds"
	@echo "See docs/reproduce.md for requirements and secondary studies."

verify:
	$(PYTHON) -BS -m tools.evidence
	$(PYTHON) -BS -m tools.check_documentation

smoke:
	$(PYTHON) -BS -m tools.check_portable
	$(PYTHON) -IBS tools/replicate.py --examples --summary-only
	$(PYTHON) -BS -m tools.check_priority_case
	$(PYTHON) -BS -m tools.poolcheck.initial
	$(PYTHON) -BS -m tools.check_correspondence

test:
	$(PYTHON) -B -m pytest -q

native:
	$(PYTHON) -B -m experiments.native

example: native
	$(PYTHON) -B -m examples.train_transfer "$(OUT)/example"

demo:
	$(PYTHON) -B -m demo.check
	$(PYTHON) -BS -m demo.deadline
	$(PYTHON) -BS -m demo.starts
	$(PYTHON) -BS -m demo.calibration
	$(PYTHON) -BS -m demo.feedback

proof:
	sh formal/check.sh

proof-all: proof
	$(PYTHON) -BS -m tools.leancheck --compiled .
	sh tools/namedbound/check.sh
	sh tools/firstdeadline/check.sh
	sh tools/refinement/check.sh
	sh tools/feedbackbound/check.sh

replay: native
	$(PYTHON) -B -m experiments.provenance --replay --progress "$(OUT)/replay"

plan:
	$(PYTHON) -BS -m tools.study --show generate "$(OUT)/study"
	$(PYTHON) -BS -m tools.study --show all "$(OUT)/study"

regenerate:
	$(PYTHON) -B -m tools.study generate "$(OUT)/study"

fit:
	$(PYTHON) -B -m tools.study all "$(OUT)/study"

compare:
	$(PYTHON) -B -m tools.compare_replay all "$(OUT)/study"

check-paper:
	$(PYTHON) -BS -m paper.metadata --check
	$(PYTHON) -BS -m paper.references --check
	$(PYTHON) -BS -m paper.tabulate --check
	$(PYTHON) -BS -m paper.bundle --check

paper:
	$(PYTHON) -BS -m paper.metadata
	$(PYTHON) -BS -m paper.references
	$(PYTHON) -BS -m paper.tabulate
	$(PYTHON) -B -m paper.plots
	$(PYTHON) -BS -m paper.bundle
