# What could an arbitrary rule do with just one opening view?

[Code](projection.py) · [Exact receipt](ceilings.json) · [Frozen comparisons](../../experiments/binding/PROTOCOL.md)

This additional finite calculation was developed during independent replay. It did not choose a model or change a planned comparison. It uses no fitted parameters.

At the first decision a policy sees the specified view of a **single** instrument. After buying a test it may use the complete public table and plan optimally. The prior is the weighted population of paired instruments, with either arm equally likely. Include all polarity reversals and permutations of the ordinary tests. This is the labeled population law, which the [orbit check](population.py) verifies from the support records. We also repeat the calculation with permutations of every test, so no position identifies the replaced test.

| Population | Joint | Marginal | Total |
| --- | ---: | ---: | ---: |
| Six-test named pairs | 10.854185% | 10.795910% | 9.128404% |
| Five-test size holdouts | 22.193788% | 22.117235% | 19.327428% |

All six bounds are attained by finite lookup rules with exact continuation. These are information limits for the stated population. A lookup rule may be constructed from the entire population and its forced values. Its existence gives no guarantee of generalization or of realization by the width-12 network. The comparison between a fitted policy and each limit includes all learning and representation losses.

## Upper bound

Write $Q_i(j)$ for the number certified after opening $j$ on arm $i$ with optimal continuation. Fix a size $N$. Any two arms with the same observation must use the same distribution on opening tests. For a given observation, put all mass on a test maximizing the conditional mean of $Q_i(j)$. Randomization cannot improve this mean.

The checker does this by grouping arms under signed permutations. For each arm take the lexicographically least observation and **all** transformations taking it there. A canonical key begins with the smaller branch sizes, sorted over permutable tests. For each pair a single cell and the two one-test counts reconstruct its entire size grid. Include the total witness count. To refine to Marginal, add one count per margin. To refine to Joint, add one cell of the witness grid. This is lossless at every stage.

Transport $Q_i$ into canonical coordinates by each minimizing transformation and average. This averages uniformly over the symmetries that leave the observation unchanged. The observation orbit has equal conditional probability at each labeled member for each contributing arm. Consequently all such members give the same optimal conditional mean. For each canonical key sum the transported vectors using the source weights, take their maximum coordinate, then add over keys. Divide by $2N$ times total pair weight. The implementation uses rational arithmetic and checks that both choices of permutation group give identical rates.

## Certificate of attainment

A second calculation builds an optimal selector without canonicalizing test permutations. For every opening test, sort the two readings of each possible next test, sort the collection of next tests within each opening answer, then sort the two opening answers. Each leaf stores exactly the input cell descriptors, with imputed entries in integer units of $1/N$. This gives one signature per opening. A whole menu is keyed by the multiset of those signatures.

For each original pair whose two signature vectors agree position by position, explicitly find a polarity mask making the observations identical with test indices fixed. This permits matching each labeled copy of one arm with an equally likely copy of the other by those polarity flips. The two copies must use the same opening distribution and therefore have combined yield at most $\max_j(Q_0(j)+Q_1(j))$. For all remaining pairs use the sum of individual maxima.

For each observed menu key retain only signatures all of whose occurrences give an optimal test for these targets. Intersect the sets across every occurrence of the key, including different pairs. Every intersection is nonempty. A rule can therefore choose any remaining signature from the observed key and use any matching test. A single common priority resolves duplicate signatures. This selector reaches the preceding upper bound at every size. The proof allows a whole-menu lookup, while the experimental network ultimately scores each test using a sum of two learned branch values.

## Where Marginal loses information

At six tests exactly five size-26 representatives, of total weight 46,080, already have identical Marginal observations in their stored orientations. Each such pair loses one certified name across the two arms. Their contribution to the gap between Joint and Marginal is $46080/(2\cdot26\cdot1520640)=1/1716$.

At five tests the discrepancy is easy to miss by checking stored arrays alone. Among size-18 representatives, 24 with weight 4,608 have identical Marginal observations. Another 16 with weight 768 agree after reversing two output polarities. Their zero-based source record indices and masks appear under the size-18 Marginal selector in the receipt. Mask bit $j$ flips test $j$. This gives a total loss of $5376/(2\cdot18\cdot195072)=7/9144$ across all size holdouts. Neither the size-16 training data nor the separate seven-test example enters those two denominators.

## A single additive rule attains every ceiling

The whole-menu construction above leaves open whether individual tests can be scored using just their own two branches. The [integer certificate](branch.json) answers this question on the finite support. The same additive rule works for all three views and all eleven sizes. It uses all forced values in its construction, including those on the holdouts.

The [checker](additive.py) forms the seven rational cell coordinates used at the opening. For a proposed opening and one of its answers, every possible following test gives an unordered pair of those cell vectors. A branch is the empirical distribution of the pairs over the remaining test indices. Divide all multiplicities by their greatest common divisor to represent that distribution without revealing the length of the list. The dictionary identifies identical vectors and distributions across views and sizes. It has no separate view, size or test label as an input to scoring.

There are 7,622 distinct cell vectors and 8,948 branch distributions. Write $s_i$ for the integer associated with branch $i$. One test with branches $a,b$ receives score $s_a+s_b$. Group menus by their multiset of branch pairs, and take the intersection of the admissible sets as above. Within each of the resulting 1,202 menu classes, require every admissible pair $(a,b)$ to dominate every inadmissible pair $(c,d)$ by at least one unit.

$$
s_a+s_b-s_c-s_d\ \geq\ 1.
$$

After removing duplicates there are 5,141 inequalities. The supplied integers range from $-2$ to $3$. The smallest verified margin is one. Hence every maximizing action gives the required individual or pooled optimum. A coupled pair with identical signatures has the same maximizing set and uses the same tie priority. The certificate concerns success with exact continuation. It makes no assertion about the cheapest ordering among successful strategies.

To verify, first run the projection check and then check the inequalities. The optional last command reconstructs the vector from the constraints. It starts at zero and adds the comparison row to the current vector for each failed inequality. The proof uses the final integer inequalities and does not rely on convergence of this search for other instances.

~~~sh
python -B -m tools.bindingreplay.projection
python -B -m tools.bindingreplay.additive
python -B -m tools.bindingreplay.additive --derive
~~~

## Realization with wider SiLU layers

For this finite population, width 5,141 is a sufficient upper bound for the [same network structure](../../experiments/binding/policy.py) in exact real arithmetic. The construction is an existence proof. It provides no lower bound on the width required and no assurance of numerical conditioning or trainability.

**Separating finitely many distributions.** On a finite set of distinct atoms choose a linear projection giving distinct coordinates $t_i$. Such a projection avoids finitely many hyperplanes. For two different histograms the difference of their exponential moments is $\sum_i c_i e^{a t_i}$ with some nonzero $c_i$. For sufficiently large $a$ the largest coordinate having a nonzero coefficient determines the sign. One finite $a$ works for every pair of histograms in a finite family. Since

$$
\frac{\operatorname{SiLU}(a t_i+b)}{b e^b}\ \longrightarrow\ e^{a t_i}
\qquad\text{as }b\to-\infty,
$$

a sufficiently negative finite bias preserves distinct moments. The common nonzero divisor has no effect on equality. Thus a single hidden unit followed by averaging distinguishes the family. Apply this first to unordered pairs of cells, where summing instead of averaging multiplies by two, and then to branch distributions of the resulting pair codes. This gives distinct scalar codes for the 8,948 branches.

**Realizing all required score differences.** Given $r$ distinct inputs, project to distinct numbers $t_1<\cdots<t_r$. Pick $c_1<t_1$ and $t_{i-1}<c_i<t_i$ for $i>1$. The evaluation matrix $H_{ij}=\operatorname{SiLU}(K(t_i-c_j))$ divided by $K$ tends as $K\to\infty$ to a lower triangular matrix with positive diagonal. At some finite $K$, $H$ is invertible. A linear readout can therefore interpolate any values on those inputs.

Apply this to the branch codes. Let $D$ be the matrix of the 5,141 inequalities. The vector $Ds$ lies in the column space of $DH$ by invertibility. Retaining a basis of this column space requires at most 5,141 columns. The corresponding hidden units and a linear readout realize all the required differences simultaneously. Even rounding each resulting test score to the nearest millionth preserves the strict gaps.

**Continuations.** At the second stage the same interpolation argument realizes the cell value $n$ for $n\le2$ and $\mathbf{1}[H>0]$ otherwise. The size is at most 38, there are at most 10 winning incidences in a cell, and the number of available third tests takes three values. This gives at most $39\cdot11\cdot3=1287$ distinct inputs. For the final head at most 39 size inputs suffice to interpolate the singleton indicator. Summing these outputs and masking constant tests implements optimal continuations. Unused hidden coordinates can be zeroed. The resulting one-network statement applies simultaneously to the finite populations and opening views above. The fitted width-12 policies remain a separate empirical question.
