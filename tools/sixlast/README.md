# What six tests can hide

The smallest possible menu that can separate the optimal counts while preserving every named fixed diagnosis at order two has **six tests**. With three purchases on that menu, how large can the effect be? Here is the result for **every** possible population size under the specified matches.

| Question | Largest effect | First attained with |
|---|---:|---:|
| How much can one prescribed opening's optimal completion rate change? | 1/11 | 22 cases |
| How much can optimal certification change? | 1/22 | 22 cases |
| How much does the best common start cost, averaging both arms equally? | 1/52 | 26 cases |
| How large can the ratio of two positive optimal counts be? | 2 | 30 cases |

The first three rates have different denominators. The first maximizes $|Q_A(j)-Q_B(j)|/N$ over tests. The second uses $|V_A-V_B|/N$ with $V_T=\max_j Q_T(j)$. The third is $(V_A+V_B-\max_j(Q_A(j)+Q_B(j)))/(2N)$. A common opening still permits separate optimal continuations. Across the entire search, optimal counts differ by **at most a single case**.

The tables have uniform weights, distinct full binary words, one replaced test, equal labeled counts through order two, equal cell-size profiles for all 64 batches and the same named singleton cells for every batch. Costs are one per reading. All six positions are eligible for the change, so permute the changed test to the end.

## Run the sharp ratio example

~~~sh
python -m probefork construct ratio > ratio.json
python -m probefork solve ratio.json --budget 3
python -m probefork solve ratio.json --budget 3 --arm right
python -BS -m tools.check_rows --ratio --through 4 --verilog
~~~

The last check needs Icarus Verilog. The [device records](../../results/audit/ratio.json) cover 30, 60 and 120 cases, with all 64, 128 and 256 fixed batches respectively. The first pair has prescribed counts `[1,1,1,2,1,2]` and `[1,1,1,1,1,1]`. The best fixed triple identifies one case in each version. Only A can identify both 10 and 22 in a single tree. A twofold relative difference is only **one additional case in thirty**.

The [parity lift](../../paper/first-horizon.tex) gives ratio two at every order $k\ge2$, width $k+4$ and budget $k+1$. This width and budget are minimal for a nonzero named gap. We make no claim that the lifted populations are minimal. The [Lean development](../namedbound/README.md) checks the example and lift. Its [companion proof](../firstdeadline/README.md) bounds the additive gap at the first possible horizon. The full six-test search below is a separate computer-assisted result.

## Reproduce

Run from the full checkout. The first command uses only Python 3.11 or later. The second adds a C++17 compiler with population-count and trailing-zero builtins, such as GCC or Clang.

~~~sh
python -BS -m tools.sixlast
python -BS -m tools.sixlast --rebuild
~~~

The default rechecks the [summary](summary.json), all **472** distinct saved witnesses and the [prior counts](../rowcheck/evidence/decision.json) through 25 rows. Use `--rebuild` to regenerate the full [record stream](records.txt). It must match in full before a result is accepted. Replaying a witness alone gives a lower bound.

## Counting argument

1. A word on the five ordinary tests occurs once or twice. Doubletons split evenly on the changed test in both tables. Color an old word by whether its final bit is exchanged. In a doubleton its two rows have the same color. If the singleton words have only one color the two full supports are identical up to polarity, preserving all three additive quantities at zero.
2. Use the [signed-support reduction](../rowcheck/bounds.md) from the minimum-size check. There are 21 surviving normalized pairs of signed singleton supports. Their sizes are six, eight or ten. We reuse this reduction and the original Python generator. The [C++ search](exhaust.cpp) visits every subset of the unused old sites, including the empty subset. Assign one doubleton per selected site. This covers 767,557,632 placements.
3. Check each indexed profile. For two ordinary bits the four old cells give at most eight words after adding the last bit. Each count is at most eight. Histograms are encoded as sums of powers of 16 indexed by these counts, so carries cannot occur. A doubleton increments both counts for its old cell. Tests of order at most two already match. Fixing three or more ordinary bits separates the singleton colors by their minimum distance of three, so every split then agrees up to exchange.
4. Join two occupied sites if their coordinate interval contains no third occupied site. A singleton endpoint requires matching colors. Thus reject opposite singleton neighbors and any doubleton forced to both colors. These checks suffice by the [mixed-cell criterion](../../paper/named-proof.tex). The program compiles incompatible requirements into bit-mask tests on the chosen sites.
5. Condition on a first ordinary test and its answer. Only sixteen sites can remain. Precompute the optimal count with two purchases left for each placement on these sites. Separately retain the last-purchase values conditional on either answer to the changed test. These suffice even for starting with that test, since conditioning on two given readings commutes. A state of at most two distinct words can be finished with one purchase. A larger state contributes one exactly when a test isolates a row. An uninformative purchase can be wasted or omitted without improving a maximum.
6. Reconstruct each attaining example with a fresh assignment of doubleton colors. The [Python checker](__main__.py) compares paired labeled counts, profiles and **names** directly on the rows, then solves the two trees by recursion without the C++ lookup tables.

Among 9,080,183 retained records, 220,456 have different prescribed vectors, 32,696 have unequal maxima and 1,608 have disjoint optimal openings. These are **normalized assignments**, not counts of inequivalent devices or estimates of prevalence. There can be residual symmetries, several feasible doubleton colorings and different normalizations of equivalent tables.

## Read the evidence

Each ordinary line in `records.txt` starts with the one-based signed-pair index, row count and number of retained placements. For each of the four questions in table order it records the number of nonzero effects, largest integer numerator, multiplicity of that maximum and one attaining doubleton mask. For the first three questions the denominators are $N,N,2N$. For the fourth, store 840 times the ratio minus one, since all positive counts are at most eight and 840 is divisible by 1 through 8. Equal counts, including two zeros, have zero stored excess. A ratio is defined only for a positive smaller count. A terminal line with zero in the row-count field records all placements tried and total matches for that signed pair.
