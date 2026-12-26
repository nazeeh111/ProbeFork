# Price the missing information

[Live example](../../demo/clarify.html) · [Python solver](../../probefork/coding.py) · [Compatible supports](../../probefork/completions.py) · [Independent replay](../codereplay/README.md) · [All records](results/)

An instrument can supply the number of diagnoses made by each fixed batch. Can a controller infer the best sequence of measurements from those counts? To answer for one specific public report, this tool considers **every** instrument consistent with it. The published benchmark pairs determine which reports to study. They do not restrict which instruments the solver allows as explanations.

All full response words are distinct. Tests have fixed labels and polarities. Up to renaming the candidates, an instrument is a set of binary words. The prior within that set is uniform. At budget $h$ the public report gives every labeled $(h-1)$-test count and the number of winners of each $h$-batch grouped by their readings on all $r$-subsets. A winner is the sole name giving its answer pattern when that batch is measured. A separate reader names any final diagnosis.

Each additional question is a bit computed at one $h$-batch from its own full count table and the public report. Choose all questions and their order **before** seeing the answers. A shortest code minimizes the sum of the lengths across all batches. The initial report and computation time are outside that cost. This restriction is material. A sender with all the tables could just transmit the optimal count.

## Try a small instance

~~~sh
python -BS -m probefork clarify --compact --device grating --panel 1 > panel.json
python -BS -m probefork bits panel.json --supports
python -BS -m probefork play panel.json --policy coded --row 10
~~~

The report gives three possible optimal counts, 2, 3 and 4. Four local bits suffice for the optimum, its cost, every first-move value and an executable optimal tree. Even the count alone needs all four. The [offline bench](../../demo/clarify.html) tries every possible informative yes-or-no question modulo reversing its answers.

## Why the search is exact

1. **Extend projections.** For a subset of $s$ tests, its $s$ faces fix the sum of counts along every edge of the $s$-cube. Set the count at the all-zero word. Alternating subtraction fixes every other count. Two paths around any square agree exactly when those faces agree on their overlap. Squares generate the cycles of the cube. Join face tables on those overlaps and try all integer starting counts consistent with entries in $[0,2^{m-s}]$. At $s=h$ also check the winner reports. For larger $s$ every shorter constraint is enforced on a face. A face with no extension in a neighboring table is safe to delete. At $s=m$ every count is zero or one. The occupied words give exactly the possible supports.
2. **List local questions.** List every nonconstant binary function on the possible all-zero counts for each batch, keeping one of each complementary pair. Merge instruments only when their vectors of $h$-tables coincide. Then every permitted local question, every tree's count and every tree's cost agree.
3. **Separate different outputs.** For a numerical task every pair with different required answers must be split by some question. Each such pair gives a constraint containing all the questions that distinguish it. Drop supersets of already required constraints. To find a shortest hitting set, branch on each question in a smallest unsatisfied constraint and solve the remainder recursively, caching equivalent subproblems. The empty problem costs zero.
4. **Test common actions.** For policies, a message needs one decision tree optimal on its entire class. Intersect the sets of optimal next moves, including stopping. A shared purchase is usable only if both answer branches admit shared continuations. All earlier branch counts are known and an informed reader handles the final outcomes. If no tree works, shrink the class by deleting members while it remains impossible. Add the constraint that at least one question must split the remaining group. Reoptimize and repeat.

A new constraint rules out at least the current code, and all successful codes must satisfy it. When the search terminates, the table of questions and trees gives an upper bound that meets this lower bound. The search is finite but may be exponential. The default API limit counts attempted joins and candidate tables in assembly, limits the list of candidate questions and caps the pricing search separately. A resource error is inconclusive. The [batch-by-batch decoder](../batchcheck/README.md) is much cheaper and can be longer.

Two examples give different warnings. A [report on four tests](../../tests/test_coding.py) with five apparent winners on every triple passes the local counts but has no global support. In the [six-setting family](../codereplay/POLICY.md), a code that separates incompatible pairs can still leave an entire group with no common optimal policy. [Larger examples](../productcheck/README.md) make that group arbitrarily large.

## Reproduction and schema

~~~sh
python -BS -m tools.codecheck examples
python -BS -m tools.codecheck five --progress
python -BS -m tools.codecheck six
python -BS -m tools.codecheck seven
python -BS -m tools.codereplay
~~~

The first four commands are standard-library programs. Use `--resolution 1` to check only the one-reading reports. Use `--save work/my-codes` to write to a new location. The [second implementation](../codereplay/README.md) uses C++17 for support search and Python for the prices.

Each [JSON summary](results/) uses the original arm weights. The JSON Lines file beside it has one row per representative and arm. `supports` is a sorted list of hexadecimal integers with bit $w$ set for each present full word $w$, test zero least significant. `tables` counts distinct vectors of maximal batch counts. `signatures` counts the original decoder's messages. `counts` lists the possible adaptive optima and `openings` counts distinct vectors of forced counts and costs. `bits` gives the optima for five different message tasks. `joint` lists questions for all outputs together. `obstructions` indexes the supports in each group used to prove a lower bound. The example archives also contain all returned answers and trees.
