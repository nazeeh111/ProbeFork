# Two finite checks for threshold mixtures

From the repository root with Python 3.11 or newer, use

~~~sh
python -BS -m tools.mixture
PYTHONPATH=. python -BS tools/mixture/crosscheck.py --compare tools/mixture/checked.json
python -BS -m tools.mixture.replay --check
~~~

All three commands need only the standard library.

1. [The direct solver](__init__.py) enumerates the ordinary sites of the two seeds and keeps the numbers of free tags and known ones. It adds multiplicities for all unobserved tag words. The Bellman recursion chooses between a new tag, an unused ordinary test or the optional reading. The count objective allows skipping a useless split or stopping as soon as the absolute leaf bound is attained. [The saved output](checked.json) includes 13 cases. At up to four tags the primary calculation also checks all fixed matches and compares both counts against direct expansion.
2. [An independent calculation](crosscheck.md) expands small tables with three remaining tags and sums over the possible weights of the first tags. It also checks negative controls for the boundary and the ordered tapes used in the [interpolation proof](../../paper/mixture.tex). Use a Python interpreter with assertions enabled for this command.
3. [The command-line replay](replay.py) regenerates the [seven transcripts](../../results/mixture/) from optical readings in the simulator. It includes all four charge-optimal runs on the 32-tag libraries, even when their chosen specimens remain unresolved. Use `--quick` in place of `--check` to check reports and count bounds without recomputing minimum costs. Pass a new directory name without either flag to create fresh records.

For a different size, try `python -BS -m tools.mixture --shares 7 --compact`. This sets the threshold to half the number of tags rounded down. [Use the simulator](../../docs/mixture.md) to choose a different threshold, a hidden name or a deployment policy. [The information audit](../mixturecheck/README.md) compares full knowledge of the instrument with raw readings and conditional counts. It also independently verifies minimum costs and forced first moves.
