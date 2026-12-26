# How much of a diagnosis must be attached to its readings?

Suppose someone gives you the complete list of which fixed sets of measurements would identify each candidate. A key missing fact is **where in the decision tree those candidates occur**. Giving the joint distribution of the entire list and any $h-2$ readings can still leave the optimal value and first measurement undetermined. At $h-1$ readings, a single yes-or-no fact per possible history is enough to compute both the value and the price of each opening.

[Seed masks](./__init__.py) · [Exact values](verified.json) · [Proof for incompatible openings](OPENING.md) · [Six-test count](width.txt)

## Run the checks

From the repository root, use Python 3.11 or later.

~~~sh
python -BS -m tools.bindingcheck
python -BS -m tools.bindingcheck --print
python -BS -m tools.bindingcheck --deep
python -BS -m tools.bindingcheck --recount-width
~~~

The first command compares all finite receipts with the archive. The second emits an independently recomputed JSON document. The third extends the projection checks for the two larger families to order five and checks forced counts through order seven. The last command needs a C++17 compiler. It regenerates the signed patterns and reruns the six-test placement search, including the new tests of the locations of the successful rows. Its temporary build uses `work/bindingcheck` by default. Set `CXX` to a compiler executable or use `--scratch DIRECTORY` to pick a build directory. The options can be combined.

The Python value and signature checks use no simulator, packaged planner, model features, checkpoints or adaptive labels. The optional C++ recount reuses the [six-test filters and score calculation](../sixcheck/enumerate.cpp). Its new projection filters are [here](width.cpp). Counts of normalized placements have a different meaning from the ordered-pair weights used in the learning experiments.

## Statement and hierarchy

Assume deterministic binary tests, $N$ equally likely names, distinct full response words, at most $h$ measurements and at least $h$ available tests. Write $T_i$ for the complete response of name $i$. For a fixed batch $J$ define $D_i(J)=1$ if $T_i$ is the only response with its readings on $J$. The score of an adaptive tree is the number of names it isolates. Coarse reports considered here refer to a uniformly sampled name, before the true name is disclosed.

Take $h=k+1$, $k\ge2$. Both tables in each pair differ in just one indexed test $e$. They give the same fixed diagnoses $D_i(J)$ by name for every $J$, the same multiset of cell sizes for every $J$, and the same labeled reading counts through $k$ tests. In addition consider the following nested reports at resolution $r$.

1. For each $h$-test batch $J$, $S\subseteq J$ of size at most $r$ and reading pattern $z$, give the number of $J$ winners in cell $(S,z)$. This is a count of names, without their identities within the cell.
2. Give the entire joint histogram of $T_{i,S}$ and $(D_i(J))_{J\supseteq S,\ |J|=h}$. This also gives the answers for **all unions, intersections and other Boolean combinations** of those diagnoses.
3. Keep all flags for $|J|\le h$ in that histogram, including batches not containing $S$.
4. Keep all $2^m$ flags in that histogram, even for batches too expensive to purchase, with $m$ the number of tests.

A report is given separately for each $S$ with $|S|\le r$. It does not link row identities between reading cells. Pairing the name itself with its readings for every singleton $S$ would supply the whole response matrix.

**Threshold.** Level 4 with $r=h-2$ need not determine optimal value. A separate level-4 pair has incompatible optimal openings at every order, even excluding all permutations and independent polarity reversals. Giving the true instrument immediately after the first purchase still leaves a mean regret of at least $1/144$ in the latter family for a rule with the same first-action inputs on both sides. The families are distinct examples of the two obstructions. Examples at level 3 already require only $k+4$ tests for unequal values. These results concern an information restriction and do not imply that an agent observing a full response table sees identical inputs.

### Sufficiency after one more reading

After any $h-1$ purchases the known labeled counts give the number $n$ of survivors. Supply just one bit per such history. It states whether some survivor is a winner under some final extension of the purchased set. This bit follows already from level 1 at $r=h-1$ by asking whether any corresponding count is positive.

- With $n=0$ or $1$, stopping earns $n$.
- With $n=2$, some remaining test separates the two distinct words, earning two.
- With $n\ge3$, a binary test can isolate at most one survivor. The bit therefore gives the exact optimal count.

If no win is possible, stop. Otherwise the final purchase, when needed, costs $n$ over the candidates in the cell. Recurse backward by summing children and subtracting one purchase per name at every internal test. Maximize the count first and minimize purchases among ties, allowing early stops. This gives the value, minimum expenditure and every prescribed first-action value. A policy needing to *name* a productive final test can use the individual level-1 counts. The union bit alone makes no promise about that index.

[oracle.py](oracle.py) computes the summary and runs this recursion using only counts through $h-1$ and the union bit. It compares the results, including costs, against a direct live-set recursion. A separate enumeration tries every complete two-step continuation on both answers after each seed opening. [evidence.py](evidence.py) reconstructs the fixed cases on named rows, compares the joint reports and rejects changes to row alignment, distinctness, the number of altered columns, one signature and the terminal bits.

### Small examples at three purchases

Columns are bit masks in [the seed data](./__init__.py). Bit zero corresponds to name zero. The two rightmost masks are alternatives for the same final test. Each row of the table gives optimal counts with every first test prescribed, in index order. The last column gives the largest level in the hierarchy above for which this pair agrees at $r=1$.

| Seed | Names | A | B | Level |
|---|---:|---|---|---:|
| `marginal6` | 24 | 3 3 2 3 3 3 | 3 3 2 3 4 3 | 2 |
| `value6` | 26 | 2 2 2 2 2 2 | 2 2 2 2 3 3 | 3 |
| `opening6` | 26 | 2 3 4 3 2 3 | 2 3 3 4 2 3 | 3 |
| `value7` | 34 | 4 2 2 2 3 2 3 | 3 2 2 2 3 2 3 | 4 |
| `opening7` | 34 | 4 3 2 2 3 0 3 | 3 4 2 2 3 0 3 | 4 |
| `pinned8` | 34 | 4 3 2 3 3 0 3 3 | 3 4 2 3 3 0 3 3 | 4 |

For example, on `value7` the two entries in the first column of forced scores differ. All 128 fixed subsets isolate the same named rows, and the joint histogram with every one-bit reading agrees even when it includes the entire vector of 128 flags simultaneously. The calculation checks these vectors directly, counting the flags of each actual row. There is no assumption of independence between fixed batches.

### Extending the value gap

Apply the [parity lift](../../paper/theory.tex) with $d=k-2$ fresh tag bits. For each seed row take every tag word $z$, and replace $e$ by $e\oplus\operatorname{parity}(z)$. The tags and the masked test are $d+1$ shares. The seed score multiplies by $2^d$ at the new deadline $3+d$. In one direction buy the tags first. In the other, supply the first $d$ requested share answers from a fixed tape, paying for the seed test $e$ on the last share. A successful lifted path needs at least $d$ shares, so no such path can spend more than three seed purchases. Average over the tapes.

The critical additional detail is preservation of the *joint flags*.

- A fixed batch missing two shares isolates no row, since at least two extensions of the seed name give the same readings.
- A batch missing exactly one share gives one compatible extension per compatible seed name. Its success flag equals the seed flag on the ordinary tests bought.
- With all shares the flag equals the seed flag on the ordinary tests and $e$.

Thus every lifted flag is a constant or a copy of one seed flag, independent of the tag word. For affordable batches that seed flag is affordable. The same argument shows that fixed profiles match, using uniformity of every proper subset of shares. For readings on $S$ of size at most $k-1=d+1$, if any share is absent the observed shares are uniform independently of the seed name, while all observed ordinary bits are identical by name. If all shares are present, $S$ has no other test. Its joint histogram with the flags follows from the matched seed histogram at $e$ by the bijection between the shares and $(e,z)$. This also gives level 2 because every completion containing all shares projects to a seed triple containing $e$.

Consequently the `value7` construction has $k+5$ tests and a probability gap of $1/34$ at every order, even under level 4. The `value6` construction has width $k+4$ and gap $1/26$ at level 3. A value gap alone need not cause regret from choosing the same tree. In fact the two values on `value7` are simultaneously attainable. For the opening problem a plain lift would allow the added tags to be bought first on either arm. The [separate construction](OPENING.md) prevents that escape.

### What is minimal at order two?

With six tests, all the differing values and disjoint openings in the normalized [placement census](../sixcheck/README.md) give the following counts. Entries are numbers of placements passing each indicated condition in addition to the original matches.

| Additional filter at resolution one | Unequal optimum | Disjoint openings |
|---|---:|---:|
| None | 32,696 | 1,608 |
| Level 1 for triples | 872 | 24 |
| Level 2 for triples | 212 | 8 |
| Level 3 through triples | 188 | 8 |
| Level 1 on both triples and quadruples | 0 | 0 |
| Level 4 on all batches | 0 | 0 |

Tests other than $e$ have unchanged readings by name. Thus only the joint histogram at $e$ needs checking. The two tables already agree on the global flag vector histogram, so it suffices to compare rows giving $e=1$. At levels 1 and 2 only triples containing $e$ are relevant. In the fourth data row of the table all affordable batches are used. These filters depend only on the two supports once existence of a valid naming has been established.

The C++ program extends the earlier placement check. Among 767,557,632 possible placements the histogram filter permits skipping entire blocks. The program visits 152,081,244, finds 68,837,896 matching profiles and 9,080,183 with a valid alignment. Its [output by singleton pattern](width.txt) starts with the pattern and these four counts. Three blocks of ten numbers describe unequal forced vectors, unequal optima and disjoint openings, respectively. Each gives the unfiltered total, levels 1 and 2, the joint triple vector, level 3, the triple-plus-quadruple filter, level 4, then the level-1 counts below, at and above 24 names. See the [parser](width.py) for the exact field names. Residual symmetries can count the same unordered problem more than once.

The [smaller-width obstruction](../../paper/named-proof.tex) excludes either effect below six tests. Thus at $k=2$ the minimum for **either** level-4 effect separately is seven tests. For level 1, the minimum population permitting a value gap at width six is 24. No assertion of minimum population at larger widths, or of a general height-dependent width lower bound at level 4, follows from this finite census.

## Second calculation

From the project root, keep assertions enabled. The first two commands need only the Python standard library. The last builds an alternative C++17 enumeration under `work/native`.

~~~sh
python -BS -m tools.bindingcheck.independent
python -BS -m tools.bindingcheck.proof_trees
python -BS -m tools.bindingcheck.cross_width_check
~~~

[Independent grouping](independent.py) reconstructs the response words from the literal masks, checks the joint reports by direct projection and prices every first test without the production planner. The [tree check](proof_trees.py) executes 84 explicit policies through matching order nine. The [census](cross_width.cpp) uses the separate [six-test search](../sixlast/README.md) and difference sets between competitors to check all [four rows of counts](cross-width.txt). These are within-project checks on the same public claims.
