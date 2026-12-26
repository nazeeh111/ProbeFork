# Commands run from a source checkout. Use PYTHON=/path/to/python as needed.
PYTHON ?= python3
OUT ?= work/reproduction
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export VECLIB_MAXIMUM_THREADS = 1

.PHONY: help verify check-reset smoke example test native demo paper check-paper companion check-companion proof proof-all plan regenerate fit compare replay example-public replay-public fit-public

help:
	@echo "make smoke        Exercise four domains, the packaged policy and proof checking"
	@echo "make verify       Verify the complete source release and local documentation"
	@echo "make check-reset  Verify the exact reset optima and compact constructions"
	@echo "make example      Run a short two-policy CPU training and transfer experiment"
	@echo "make example-public  Fit the short hidden-setting pilot in OUT"
	@echo "make replay-public   Recompute both hidden-setting studies from saved weights"
	@echo "make fit-public      Refit all 456 hidden-setting policies and evaluate in OUT"
	@echo "make test         Run the test suite with installed optional dependencies"
	@echo "make demo         Check all nine standalone demos with Python and Node"
	@echo "make replay       Replay the known-setting study from saved weights"
	@echo "make plan         Show the full known-setting commands without executing"
	@echo "make regenerate   Rebuild the original data and reference archives"
	@echo "make fit          Train and evaluate the known-setting study in OUT"
	@echo "make compare      Compare an existing full fit to the release"
	@echo "make proof        Verify the core Lean development and axiom reports"
	@echo "make proof-all    Also verify the replacement bounds and validator controls"
	@echo "make paper        Rebuild the paper, figures and arXiv source"
	@echo "make check-paper  Check the article, tables and submission archive"
	@echo "make companion    Rebuild the full technical companion"
	@echo "make check-companion  Check the companion and its separate archive"
	@echo "See docs/reproduce.md for requirements and secondary studies."

verify:
	$(PYTHON) -BS -m tools.evidence
	$(PYTHON) -BS -m tools.check_documentation

check-reset:
	$(PYTHON) -BS -m tools.resetlp
	$(PYTHON) -BS -m tools.retestbound
	$(PYTHON) -BS -m tools.compactreset
	$(PYTHON) -BS -m tools.compactreset.linear
	$(PYTHON) -BS -m tools.compactreset.translation
	$(PYTHON) -BS -m tools.compactreset.finite
	$(PYTHON) -BS -m tools.compactreset.population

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

example-public:
	$(PYTHON) -B -m experiments.placement.train "$(OUT)/pilot" --pilot
	$(PYTHON) -B -m experiments.placement.evaluate "$(OUT)/pilot" --pilot
	$(PYTHON) -B -m experiments.placement.analyze "$(OUT)/pilot" --pilot

replay-public:
	$(PYTHON) -B -m experiments.unknown.evaluate results/unknown --check
	$(PYTHON) -B -m experiments.unknown.analyze results/unknown --check
	$(PYTHON) -B -m experiments.placement.evaluate results/placement --check
	$(PYTHON) -B -m experiments.placement.analyze results/placement --check
	$(PYTHON) -B -m experiments.placement.export --check

fit-public:
	$(PYTHON) -B -m experiments.unknown.train "$(OUT)/unknown"
	$(PYTHON) -B -m experiments.unknown.evaluate "$(OUT)/unknown"
	$(PYTHON) -B -m experiments.unknown.analyze "$(OUT)/unknown"
	$(PYTHON) -B -m experiments.placement.train "$(OUT)/placement"
	$(PYTHON) -B -m experiments.placement.evaluate "$(OUT)/placement"
	$(PYTHON) -B -m experiments.placement.analyze "$(OUT)/placement"

demo:
	$(PYTHON) -B -m demo.check
	$(PYTHON) -BS -m demo.deadline
	$(PYTHON) -BS -m demo.starts
	$(PYTHON) -BS -m demo.calibration
	$(PYTHON) -BS -m demo.feedback
	$(PYTHON) -BS -m demo.clarify
	$(PYTHON) -BS -m demo.evidence
	$(PYTHON) -BS -m demo.copies
	$(PYTHON) -BS -m demo.retest

proof:
	sh formal/check.sh

proof-all: proof
	$(PYTHON) -BS -m tools.leancheck --compiled .
	sh tools/namedbound/check.sh
	sh tools/firstdeadline/check.sh
	sh tools/refinement/check.sh
	sh tools/feedbackbound/check.sh
	sh tools/batchproof/check.sh
	sh tools/leafproof/check.sh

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

paper:
	$(PYTHON) -B -m article.plots
	$(PYTHON) -BS -m article.build

check-paper:
	$(PYTHON) -BS -m article.build --check

check-companion:
	$(PYTHON) -BS -m paper.metadata --check
	$(PYTHON) -BS -m paper.references --check
	$(PYTHON) -BS -m paper.tabulate --check
	$(PYTHON) -BS -m paper.bundle --check

companion:
	$(PYTHON) -BS -m paper.metadata
	$(PYTHON) -BS -m paper.references
	$(PYTHON) -BS -m paper.tabulate
	$(PYTHON) -B -m paper.plots
	$(PYTHON) -BS -m paper.bundle
