# A population of pairs with disjoint optimal openings

[population.tsv](../../results/namedsix/population.tsv) represents **1,520,640 distinct ordered support pairs** by 150 orbits. Each arm has six binary tests, three purchases and a uniform prior on distinct complete words. Test 5 is the replacement. Labeled counts match through order two. All 64 fixed batches match in cell-size profile and isolate the same named rows. No first test optimizes both arms.

| Rows | Normalized records | Orbits of size 7,680 | Orbits of size 15,360 | Ordered support pairs |
|---:|---:|---:|---:|---:|
| 26 | 152 | 8 | 7 | 168,960 |
| 28 | 580 | 42 | 17 | 583,680 |
| 30 | 624 | 36 | 19 | 568,320 |
| 32 | 220 | 13 | 5 | 176,640 |
| 34 | 32 | 3 | 0 | 23,040 |
| **Total** | **1,608** | **102** | **48** | **1,520,640** |

Both arms have unique optimal openings in 145 orbits. In the remaining five, one arm has two optimal openings. Within every orbit the two arms have equal optimal counts.

## Read a representative

Each TSV line contains seven fields, sorted by the numeric tuple in header order.

- `n` counts rows and `weight` counts ordered support pairs in the orbit. Alternative admissible name alignments contribute no additional weight.
- `x` and `y` are decimal 64-bit support masks for arms A and B, with $x<y$. Bit $w$ marks a complete word with test $j$ in bit $j$ of $w$. Parse these as integers to retain all bits.
- `columns` lists seven comma-separated decimal masks. Bit $i$ names row $i$. Use the first five columns with the sixth for arm A and the seventh for arm B.
- `qa` and `qb` list the best counts after prescribing test 0 through 5, allowing two more adaptive purchases.

[The writer](catalog.py) orders rows by ordinary word, then A reading. Each word gets a signature of the batches isolating it. Match A and B within ordinary words by identical signatures, breaking ties by increasing B reading. This constructs a feasible alignment using only the supports.

For a statistic invariant under the group below, weight each row of the TSV by `weight` to average over ordered supports. An orientation-sensitive result on representatives requires separate justification before extending it to every support. Randomizing test priorities alone does not guarantee invariance under reading complements or arm exchange.

## Reproduce from the repository root

~~~sh
python -BS -m tools.namedpopulation
python -BS -m unittest tools.namedpopulation.test_population
python -BS -m tools.namedpopulation --rebuild
~~~

The first two commands use Python 3.11+ and the standard library. The [tests](test_population.py) walk every orbit from its representative using adjacent ordinary swaps, a complement of ordinary bit 0, a complement of test 5 and arm exchange. These moves generate the full group. The walk checks the minimum pair, orbit size and exact coverage of normalized records.

The last command also uses C++17, repeats the [six-test census](../sixcheck/README.md) and checks both TSV files byte for byte. Use `--orbits` in place of `--rebuild` to regenerate just the representatives from [records.tsv](records.tsv). The population SHA-256 is `70cbd7ad77b80924a95cc5dfca8415ed1e6872525bf98628b93e211a0a45b4c0`.

## Why each ordered pair counts once

1. [Collect](collect.cpp) every disjoint record before the census groups outcomes. In `records.tsv`, `pattern` numbers the `P` lines of the [spectrum](../sixcheck/spectrum.txt) starting at one. `doubles` marks ordinary sites with two rows. `swaps` marks one feasible choice of reversed doubletons. The pattern and placement alone determine the two supports.
2. [Enumerate](orbits.cpp) all $5!$ ordinary permutations and $2^6$ common bit complements. Sort the two resulting masks within each image. Take the lexicographically smallest pair as representative. Each distinct sorted image gives two ordered pairs because the supports differ. Deduplicate before doubling. The full group, including exchange of arms, has order 15,360.
3. [Verify](verify.py) all 64 projections of every input and representative, recompute scores by recursion and recover the disjoint bins of the census. For each representative, enumerate every group element taking it to a normalized record. The preimage of the unchanged singleton reading one at the origin fixes the translation and reading complement once the permutation is chosen. Try every eligible singleton, permutation and arm order. The sets of reachable records partition all 1,608 inputs. For each reachable record, the number of maps onto it equals the stabilizer size. Its product with the reported weight must be 15,360.
4. Independently undo the original normalization by marking one unchanged singleton. If there are $h$ choices of mark and $t$ distinct signed changed patterns under ordinary permutations and arm exchange, the record contributes $64t/h$ to the orbit mass. Indeed, fix one map from each of those $t$ patterns to its normalized form. Invert that map and restore the marked site's 32 possible positions and two possible readings. This counts every marked ordered pair once. Removing the mark divides by $h$. The verifier checks the sum separately in every orbit.
