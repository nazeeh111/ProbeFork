# Finite checks of the three address classes and exact-size padding

From the project root, use Python 3.11 or later with the standard library.

~~~sh
python3 -BS -m tools.tightdeadline.padding
~~~

[The script](padding.py) checks a reduced instance of [the three-class construction](../../paper/dense.tex), then tests the [padding bound](../../paper/density.tex) by independent decision-tree optimization. It prints JSON and raises an error on a failed check.

## Three address classes on one table

Take three address bits and three payload bits. The active address index is zero. Addresses 0 and 1 form a matched edge in $\mathcal L$, 2 and 3 form the reversed edge in $\mathcal W$, and 4 through 7 are in $\mathcal J$. The auxiliary word $y$ has two bits on $\mathcal W$ and one on $\mathcal J$. Use $y$ as the other address and its parity as the two-bit payload prefix, padding high bits with zeros. The low bit of $y$ selects one of the two heavy marker triples. These choices make the finite table easy to reproduce. The asymptotic address map and class proportions do not enter this table.

The prescribed seven-purchase policy on the 224 base rows certifies **104 names on A and 88 on B**. These are policy scores. See [the separate optimization example](README.md#a-larger-population-can-hide-a-larger-count-difference) for a case where different policy scores coexist with equal optimal values.

The payload completions and marker guards give 512 rows. One parity lift gives 1,024. Three full tags and a fourth with only one doubleton bring the total to 1,038. The extra rows share the same seed coordinates with $a=b=4$, $h=1$ and $p=3$. With the tags ignored, two previously successful paths per lift setting are lost on each menu. This attains the four-path upper bound for this strategy.

| Check | Corrected seed | Padded | One R singleton removed |
| --- | ---: | ---: | ---: |
| Names | 512 | 1,038 | 1,037 |
| Opposite-color site pairs | 23,520 | 95,760 | 95,361 |
| Labeled match through order | 6 | 7 | 7 |
| Profiles agree for every batch | Yes | Yes | No |

The fixed-batch checks use structural conditions.

- For each pair of ordinary sites of opposite colors, intersect the coordinates where they agree. The resulting cell must contain a doubleton of each color. This checks the named criterion. Removing the marker guards breaks it.
- The changed singleton sites must be the full address, payload and optional lift cube with the parity reading. All other changes are balanced pairs. Any missing cube position cancels the discrepancy.
- For batches observing every cube position, the script checks a full-word bijection. It toggles the last payload bit on prefixes used by R and swaps the changed reading elsewhere. Every such batch sees the prefix and both toggled positions, so the bijection also pairs projected cells. Direct projection onto $a,p,e$ and the lift bit when present detects both the missing payload completions and the odd deletion.

## Two independent controls

**Signal bits.** Five output bits use five majority blocks of length three. For every triple of outputs and each block the script checks the joint law with that majority and separately with one raw input bit. It counts the eight block words exactly. Symmetry covers every position within that block. All 50 tests pass, and removing the parity coordinate breaks 22 raw-input tests.

**Full and partial tags.** Optimize only on the added rows, leaving all indicator queries, two lift bits and the changed test available in any order. A cached recurrence splits the surviving rows on every informative test. At each state it separately maximizes successes on full tags and total successes. With four or seven full tags the script tries every proper subset of the four lift settings for one partial tag, including the empty subset. It tests budgets $3+k_0$ for $k_0=1,2,3$, giving 90 cases. The bound on full-tag successes is $8(k_0+1)$, with at most the number of partial rows added to the total.

| Full tags | Optima without a partial tag at budgets 4, 5, 6 |
| --- | --- |
| 4 | 8, 16, 32 |
| 7 | 8, 16, 24 |

The 32 successes with four tags require counting the last tag identified by exclusion. These finite checks leave the uniform estimates over adaptive exposures and the asymptotic density bounds to the proofs.
