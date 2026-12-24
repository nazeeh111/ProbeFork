# Six tests, three purchases

This census assumes binary tests, a uniform prior on distinct complete words and one replaced test. Labeled counts match through order two. **All 64 fixed batches** match in cell-size profile and isolate exactly the same named rows.

Let $Q_i(j)$ be the most rows arm $i$ can certify with opening $j$ and two further adaptive purchases. Write $V_i=\max_j Q_i(j)$ and $N$ for the population size.

| Quantity | First discrepancy | Maximum | First maximum | Records at maximum |
|---|---:|---:|---:|---:|
| Largest prescribed difference divided by $N$ | 18 | 1/11 | 22 | 48 |
| Absolute difference of optima divided by $N$ | 22 | 1/22 | 22 | 72 |
| Mean loss from one common opening | 26 | 1/52 | 26 | 152 |
| Larger optimum divided by smaller positive optimum | 22 | 2 | 30 | 15,244 |

The common-opening loss is $\min_j\sum_i(V_i-Q_i(j))/(2N)$. Only the opening is shared. **All 32,696 unequal-value records admit a jointly optimal opening**, counting ties. All 1,608 disjoint cases have equal values. In those cases an optimal opening in either arm costs one diagnosis in the other. Mixing the two openings equally attains the same loss for the worse arm.

## Reproduce

From the repository root with Python 3.11+, regenerate singleton assignments and check one witness in each of 122 [bins](spectrum.txt). The second command also repeats the full search in one C++17 process, verifies the receipt byte for byte and compares all population counts, maxima, ties and overall maximizing witnesses with [sixlast](../sixlast/summary.json).

~~~sh
python -BS -m tools.sixcheck --table
python -BS -m tools.sixcheck --recount --reference tools/sixlast/summary.json
~~~

Ratios exclude 1,985,002 records with two zero optima. The reference stores zero excess for all ties, including these. The table shows a dash where no positive denominator exists.

## Why the search covers every possible discrepancy

1. Removing the replacement leaves at most two rows per ordinary word. Doubletons take both readings in each arm. Color words by whether the reading changes. With at most one singleton color, the supports coincide up to complementing the replacement, preserving all scores.
2. Opposite singletons differ in at least three bits. A singleton and an adjacent occupied word of the other color violate the named match on their two-site cell. At distance two, any other occupied corner would be adjacent to both. With both corners empty, just one arm separates the pair.
3. Complement bits to place an unchanged singleton reading one at the origin. [patterns.py](patterns.py) pairs disjoint sets of changed zeros and ones among 16 eligible sites, matching sizes and coordinate sums by the labeled laws. The 5,132 ordered pairs form 37 orbits under ordinary permutations and arm exchange. All unchanged assignments give 123 candidates. Requiring a feasible histogram for each ordinary pair plus the replacement leaves 21 patterns. Fixing more ordinary bits separates opposite singleton colors, so larger profiles match automatically.
4. [enumerate.cpp](enumerate.cpp) groups placements by doubleton counts on the most restrictive projection. Of 767,557,632 placements, 68,837,896 match all profiles. In each of 243 ordinary cells, zero doubletons require comparing isolated singleton names directly. One doubleton constrains only its own alignment. Two or more prevent isolation. Intersecting these constraints leaves **9,080,183** records.
5. For each pair of tests and response, maximize the number of singleton children over third tests. Optimize the second test separately per first response. Extending shorter paths to three distinct tests preserves success. [The replay](__main__.py) tries all 80 continuations per first response using row names.

Each placement counts once per normalized pattern with any feasible alignment. Residual symmetries can repeat equivalent tables. The counts do not estimate prevalence.

## A 30-row doubling witness

The first `S 30 1 2` record gives the following certificate list, with zero-based tests and rows. Each listed triple isolates its row. No other triple isolates anyone. Replies follow the indicated test order.

| Row | Tests | A | B |
|---:|---|---|---|
| 0 | 013 | 000 | 000 |
| 3 | 035 | 000 | 000 |
| 17 | 345 | 010 | 011 |
| 19 | 234 | 101 | 101 |
| 20 | 014 | 001 | 001 |

All A certificates agree with `001010` in test order. A deterministic tree can follow only one such path. In B, test 5 separates rows 3 and 17. Buy 0 and 3 after zero, or 3 and 4 after one. Every certificate except row 17's still agrees with that vector, so two is optimal. There are 1,332 doubling records at this minimum population.

The [general factor-two bound](../../paper/halfgap.tex) follows by replaying the better tree twice in the other arm. Ordinary replay preserves successes whose replacement bit stayed fixed. Flipping that bit for planning preserves the rest by the named match. At equality both replays must attain the smaller optimum.

## Seven tests permit unequal values and disjoint openings together

With at most four ordinary bits, each zero-coordinate slice has at most one site of weight at least three. Labeled balance forbids a changed singleton there, and marginal balance rules out the all-ones site. The six-test census excludes the joint discrepancy at the next width.

Run `python -BS -m tools.sixcheck.seven` for a [38-row witness](seven.json). [The checker](seven.py) compares all 128 batches and tries all 157,500 complete trees with three distinct tests per path. Both fixed optima are one. Each arm has a unique optimal success set.

| Arm | Prescribed counts | Optimal rows | Optimal complete trees |
|---|---|---|---:|
| A | 2, 2, 2, 2, 3, 2, 2 | 0, 14, 36 | 10 |
| B | 2, 2, 2, 2, 3, 2, 4 | 0, 14, 29, 36 | 1 |

Sharing only the opening costs $1/76$ in mean regret. If the entire test tree is shared, the undominated count pairs are $(3,1)$ and $(2,4)$. Every pair satisfies $3a+b\le10$, so three times A's regret plus B's is at least $3/38$. Mixing these two trees with probabilities $1/4$ and $3/4$ attains worst-arm regret $3/152$. The receipt lists tests breadth first, zero branches first.

## Reading the receipt

- `P pattern total visited profiles matched` gives coverage by pattern. Positions 0 through 31 index ordinary words, least significant bit first. Letters `a` and `b` mark changed and unchanged singletons, uppercase for reading one in A. Dots are free.
- `S N low high forced common count pattern doubles swaps QA QB` gives a joint frequency and one witness. The two differences are unnormalized numerators. Decimal masks mark doubleton sites and those whose alignment flips. Order by ordinary word, then A reading. The final strings list the six prescribed counts.
- Each count fits 64 bits. There are at most $21\cdot 2^{32}$ placements here. Triple histograms compare sorted lists of eight integers from zero through eight. Scores never exceed eight. Startup checks exercise bit 63, tied openings, a full cube with no successes and conflicting alignments.
