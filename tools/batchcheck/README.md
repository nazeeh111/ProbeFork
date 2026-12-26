# Reconstruct a policy from fixed experiments

How much of the link between a successful diagnosis and its readings is needed for exact adaptive testing? The [counterexamples](../bindingcheck/README.md) show that reporting one reading too few can change both the value and the best first test. Here is a converse. A local decoder can find the batches whose singleton patterns still have more than one locally feasible explanation. In the default report it asks **at most one bit per such batch**. This is sufficient even when the number of names is very large.

[Sharp thresholds](THRESHOLD.md) · [Scalar values](NARROW.md) · [Maximum probability difference](RANGE.md) · [Shortest total messages](../codecheck/README.md) · [Lean checks](../batchproof/README.md) · [Width matters](WIDTH.md) · [Planner](../../probefork/batches.py) · [Local enumeration](exhaust.py) · [Comparison on the catalog](catalog.py) · [Population counts](catalog.json)

The general result applies to budgets $h\ge3$. Start with all labeled counts through $h-1$ tests. Group each fixed batch's winners by their answers on $r$ of its tests. With $r=h-1$ no further bits are needed to select measurements. With $r$ from $\lfloor h/2\rfloor$ through $h-2$ at most one additional bit per ambiguous batch suffices. Lower resolutions can require two. The one- and two-bit thresholds and the case of arbitrary sets of disclosed readings have [matching lower bounds](THRESHOLD.md). With only one more test than the budget, all opening values may be known while a controller still needs help deciding **how to finish**.

## What the device transmits by default

Take $h\ge3$ purchases and at least $h$ distinct test indices. The hidden name is uniform and the binary response words are distinct. For every set of $h-1$ tests report the number of names giving each reading pattern. For each batch $J$ of $h$ tests let $n(z)$ count the names giving $z$ on that batch and let $f(z)=1$ if $n(z)=1$, otherwise zero. A **winner** is the unique name in one of these singleton cells.

For that batch report the sums of $f$ grouped by the readings on each $(h-2)$-subset of $J$. A name that wins on several batches contributes to each. Transmit no candidate identities and no action values. These are the [level 1 reports](../bindingcheck/README.md#statement-and-hierarchy) at resolution $h-2$.

The device and the controller separately enumerate the possible singleton patterns for each $J$. Where two remain, the device supplies a bit selecting the smaller or larger value of $n(0)$ in the two completions. Batches appear in lexicographic order. The controller can determine which batches need a bit from the initial reports alone. These are additional data about the instrument available **before** an experiment, independent of the sampled target.

## Why one bit suffices

The following statement is local to a single batch. The counts can be arbitrary nonnegative integers. If a batch has at least one winner, there are at most two count tables consistent with its reported margins. With no winner, any number of completions gives the same zero singleton pattern.

First, any two tables with the reported $(h-1)$-way margins differ by an integer multiple of $\chi(z)=(-1)^{\sum z_i}$. Their difference changes sign across every edge of the cube. This is the binary trade condition. In particular distinct completions have **disjoint singleton patterns**, since no count can agree. The report fixes the total $F=\sum f$.

For two distinct completions with $F>0$ put $g=f_A-f_B$. All sums of $g$ fixing at most $h-2$ coordinates vanish. Equivalently, all such Fourier coefficients vanish, so

$$
g(z)=\chi(z)\left(a_0+\sum_{i\in J} a_i(-1)^{z_i}\right).
$$

Each $2a_i$ is integral by taking edge differences of $\chi g$, and $2a_0$ is integral by substituting the origin. Moreover $|a_0|+\sum|a_i|\le1$ by choosing signs to agree. Since $\chi g$ is nonzero and integer valued there are only two possibilities.

* One coefficient is $\pm1$. The support of $g$ is the entire cube, so $F=2^{h-1}$.
* Two coefficients are $\pm1/2$. The support is half the cube, so $F=2^{h-2}$. The support condition fixes one coordinate or the parity of two coordinates.

Suppose there were three count tables in increasing order of $n(0)$. The first and last offsets differ by at least two. All first-table singletons must lie at even words, as decreasing their count by two is impossible. All last-table singletons lie at odd words. Thus for this comparison $\chi g$ takes values zero and one only. Full support would leave no place for any third singleton. In the other case the constant term is $1/2$ and the support fixes one coordinate. The first and last singleton patterns partition that entire face. The middle table's winners must also have the fixed coordinate, since even the one-coordinate margins agree. This contradicts disjointness. The condition $h\ge3$ is used here.

For an instrument with $m$ tests, each $h$-batch cell also has an upper bound of $2^{m-h}$ because complete names have distinct responses. The implementation intersects the shift interval with these bounds. The numerical search has constant size in the population count. Shift $n(0)$ over the feasible integer interval. Even counts increase with the shift and odd counts decrease. To have a singleton the shift must be within one of an endpoint. Thus at most four shifts need checking, plus one interior shift for the all-zero pattern. In particular, none of this requires expanding the count of each word into that many names.

## When the ambiguity can affect an opening

Fix a potential last test $j\in J$. Sum $g$ over that bit. The difference is $2a_j$ times the parity sign of the other readings. With $F=2^{h-1}$ the only possible nonzero difference has magnitude two. Both outcomes of that test must be singletons in one completion. The preceding cell therefore has size two. Under distinct full responses some unasked test always separates a pair, costing one purchase on each name, regardless of the completion.

More generally the best attainable count in a final cell of size zero, one, two or three is respectively zero, one, two or one. A split on three distinct words always isolates exactly one. For larger cells the best count is the indicator of a possible singleton split. Whenever one exists, taking it costs one purchase per name. If none exists it is cheaper to stop. Thus **a difference in any opening's value or minimum cost requires a batch identifying exactly $2^{h-2}$ names**. On any such batch with alternative completions, only one or two possible last tests can have different conditional yields. For each of them the difference is one in absolute value at every setting of the other readings.

Selecting the indicated completion recovers the actual yield of every possible final action, including the correct split on a cell of two. Backward induction now yields every opening, optimal cost and an executable policy. The count projections also cover all earlier stops. A separate reader with the name-to-response map must issue the final identification. No global feasibility certification of arbitrary reports is implied.

Without the bits, the decoder also returns outer bounds for each opening. At each final decision take the minimum or maximum yield of each action over its possible completions, then maximize over actions. For two or three survivors use the exact value argument above. Propagate these bounds by monotonicity, comparing success first and negative purchase cost second. Different cells can call for inconsistent completions. A gap between the bounds is not a proof of nonidentifiability. A pair of actual compatible instruments can give such a proof.

## A smaller sufficient message when the winners are grouped

Now strengthen the initial reports. Give the joint histogram of all affordable fixed-batch flags with each group of at most $r=h-2$ readings. These [level 3 reports](../bindingcheck/README.md#statement-and-hierarchy) do not identify the name in any reading cell. Partition the names according to their whole vector of affordable fixed wins.

If openings can differ, take a batch $J$ with the discrepancy in a large final cell above. Its $2^r$ winners must all be in **one** flag class, and that class consists of precisely these names. Indeed, for each class winning on $J$, project its members to $J$. In two compatible instruments these projections have disjoint support by the singleton argument, but all their margins through $r$ agree. Each such nonempty class has at least $2^r$ names. To see the bound, take a smallest set of tests on which the two counts differ. Its size $s$ is at least $r+1$. Every edge sum of the difference vanishes, so the difference is an alternating nonzero integer and its positive part has at least $2^{s-1}$ units. This is the classical minimum volume of a trade, see [Ghorbani et al., Lemma 4](https://arxiv.org/pdf/1810.02296#page=6).

There are at most $\lfloor N/2^r\rfloor$ classes of exactly that size. Suppose the named flags themselves are fixed and just one test can change between the two tables. Report the parity of the complete response of the least-index name in each eligible class. Any discrepancy as above reverses **every** winner's reading of the changed test, so at least one such bit differs. This suffices to distinguish all pairs with different values or different opening vectors under the single-change promise. It need not identify which last action to take on an isolated pair of names.

For $r\ge2$ one bit per such class even suffices without the single-change promise or common naming. For each class of size $2^r$ discard constant columns and group columns equal up to complementation. These operations use just the two-coordinate margins within the class. When there are exactly $r+1$ groups, take the least numbered test in each. Send the parity shared by all projected words on these tests, using zero if it is not constant. For other classes no bit is needed.

To verify this rule consider a class with different full response histograms in two compatible tables. By the minimum-volume argument the smallest differing projection has size $r+1$, and its two tables consist of opposite parity halves, once each. Thus its $r+1$ tests are mutually inequivalent and balanced. The following direct argument also recovers the minimum-trade structure. Parameterize both tables by the same $r$ freely varying bits $x$. The last coordinate of this projection flips and is the parity of $x$ up to polarity. For any other column let $u(x),v(x)$ be its zero-one values in the two tables. The $(r-1)$-way sums of $u-v$ vanish by the reported margins. Either $u-v$ is a nonzero integer times the parity sign, so this column copies the last test up to polarity on both sides, or $u=v$. In the latter case the product of $u$ and the parity sign has zero sums on fixing at most $r-2$ free bits, using the last coordinate as well as this column. Thus $u$ has degree at most one in sign coordinates. A zero-one affine function on a binary cube is constant or a literal, by comparing its extrema. The representative parities must therefore be opposite. This result concerns the information needed to determine the values. The shipped decoder implements the local per-batch rule and does not require group flags.

## Reproduce

From the repository root use Python 3.11 or later.

~~~sh
python -BS -m tools.batchcheck.exhaust
python -BS -m tools.batchcheck.catalog
python -BS -m tools.batchcheck.direct
~~~

The first command checks the [local receipt](exhaust.json). Starting with all 390,625 tables of eight counts between zero and four, it visits 325,089 distinct sets of face sums, extending to all nonnegative solutions of those sums. Of 631,412 combinations of face and singleton summaries, 2,971 admit two singleton patterns. It also tests all possible supports and signs of the difference formula at widths four through eight on constructed integer tables.

The second command reproduces the [catalog receipt](catalog.json). On both arms of every five- and six-test representative and three separate examples, the decoder's value, cost, next action and every forced choice agree with the candidate-level oracle at 362,922 nonempty histories of length zero, one or two, counting each set of measured positions once. At six tests **17/18** of weighted arms need no bits for the local rule. The mean is **14/99 bits per arm** after the initial summaries. At five tests these figures are **15/16** and **27/232**. These are costs of this particular decoder. They give no lower bound on message length or savings over simply sending the response table. The bounds already determine optimal count and cost in 17/18 of six-test arms. A positive result for one instrument is a computational check. It cannot prove that all orientations on the other instruments are realizable.

The third command constructs the inputs directly from words, enumerates all feasible integer shifts in the bounded interval and checks every clarification bit. It recomputes the optimal policies by a separate recursion on row subsets. As an implementation check it also evaluates 40 further tables at budgets four through seven.
