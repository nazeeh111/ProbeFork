# Same measurement histories, incompatible first choices

[Sampling rule](../../experiments/placement/DATA.md) · [Physical inputs](../../results/placement/data/) · [Inclusion ledgers](../../results/placement/ledger/) · [Independent prices](values.json) · [Repeated-use experiment](FEEDBACK.md)

A seven-test instrument can be assembled in two ways, A and B. Each has two equally likely settings and sixteen equally likely specimens. The setting and specimen stay fixed during a visit. Only test $e$ can depend on the setting. The four response tables are $(x,y)$ on A and $(x,z)$ on B. The actor normally knows which pair of tables applies to its experiment. The score counts trials in which the readings prove the specimen name without access to the setting.

**No experiment on readings alone can distinguish A from B.** Among the six ordinary tests, two separate pairs of specimens have identical readings within their pair. Going from $y$ to $z$ exchanges the two readings of $e$ within each of those pairs. Every complete word still occurs equally often, separately on each setting. This implies equal probabilities of all histories under any fixed tree, including trees that stop early. It also gives equal laws for randomized strategies with the same rule. The *assignment of words to names* can still matter to the next decision.

## What can be proved about one fault?

Consider `train-00000` in the [training archive](../../results/placement/data/train.jsonl.gz). Number tests, specimens and settings from zero. The changed test is 2. Write bits in increasing test order.

* In arrangement A, fault 2 on $x$ gives `1100001`. Fault 14 on $y$ gives exactly that word. No measurement strategy can tell these two possibilities apart.
* In arrangement B, fault 2 on $x$ gives the same word. Tests 2, 5 and 6 yield 0, 0 and 1. Only fault 2 fits, although its setting is still unknown.
* Fault 12 on $x$ has a unique complete word in both arrangements. It needs at least four purchases for the name alone. One certificate is tests 0, 1, 3 and 6 with readings 1, 1, 0 and 0.

For each world, a set of tests proves its name if it separates it from **every** world with a different name. The [individual proof check](proofs.py) intersects the qualifying sets among all 128 possible batches for every world. A successful adaptive path must be one of those batches. Conversely any qualifying batch works for its particular world. This also reproduces the separate and common fixed-batch optima.

Across the five transfer sets, [the counts](controls.json) separate three sources of failure at the exact three-reading optimum.

| Outcome or obstacle | Worlds out of 53,248 |
| --- | ---: |
| No identifying evidence even with every measurement | 18,484 |
| Identification possible, but every proof needs more than three measurements | 5,532 |
| Individually affordable proofs that cannot be realized together | 10,129 |
| Identifications attained by optimal policies | 19,103 |

The third row is a difference of counts. Of 29,232 worlds admitting individual proofs within budget, each optimal choice leaves 10,129 unresolved. Which worlds those are can depend on the chosen optimum. The task permits a different policy for each instrument and arrangement, holding it fixed across the unknown settings and specimens.

**How much would it cost to insist on one particular case?** For every path leading to a name proof, optimize the decisions on all the branches off that path. Add their gains to the terminal cell's solved mass. The largest such total over paths for a case gives the best score subject to diagnosing that case. The difference from the unrestricted score is its sacrifice. Equal live sets at equal remaining budgets permit the same continuations, so only the greatest sum outside each such state needs to be retained. The implementation also records the failed cells reached by some optimum.

Across the five transfer sets, 5,490 of the 10,129 missed cases require sacrificing at least one identification. The remaining 4,639 could each be served by a different equally good tree. Altogether 13,812 cases succeed under **every** count-optimal tree. Among the 23,742 that succeed under **some** count optimum, the minimum-expenditure tie break is left open. The checker compares every individual sacrifice and the intersection of the optimal successes to direct tree enumeration.

For example, fault 0 at $x$ in the first training arrangement admits a three-test proof. Serving it reduces the best total from twelve to ten among 32 worlds. The constraint is imposed on the entire strategy before sampling the name. The running controller never receives a target label.

~~~python
from tools.placementcheck.data import DEFAULT, rows
from tools.placementcheck.proofs import opportunity

records, _, _ = rows(DEFAULT, "train")
cols = records[0]["columns"]
score, losses, required = opportunity(cols["x"], cols["y"])
assert score == 12 and losses[0] == 2
assert losses[2] is None and losses[12] is None
assert required.bit_count() == 12
~~~

Here the world order is the sixteen $x$ specimens followed by the sixteen $y$ specimens. A missing loss means no affordable proof can identify the name. The receipt's `minimum` array counts worlds with shortest proofs of lengths zero through seven. `sacrifice` only includes worlds admitting a proof within three purchases.

## What is knowable before the first reading?

Use a budget of three. Give both arrangements equal weight. Let $Q_A(j)$ count the best public diagnoses among 32 worlds on A after committing to test $j$ first, and similarly for B. A policy with the same first-action distribution on both cannot beat

$$
 \max_j [Q_A(j)+Q_B(j)]/64 .
$$

This bound grants optimal continuation with the arrangement disclosed immediately after the first purchase. Choosing different openings permits $(\max_j Q_A(j)+\max_j Q_B(j))/64$. The sampler keeps only pairs with a strict difference. These are evaluations on a deliberately selected population. They cannot estimate the frequency of disagreement among arbitrary instruments.

| Collection | Worlds | Never buy $e$ | Common tree | Same first test | $e$ only available last | Unrestricted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training circuits | 32,768 | 10,052 | 10,418 | 10,612 | 11,518 | 11,603 |
| Apertures | 20,480 | 6,388 | 6,626 | 6,693 | 7,304 | 7,347 |
| Phase plates | 8,192 | 2,496 | 2,600 | 2,637 | 2,882 | 2,898 |
| Homometric masks | 8,192 | 2,540 | 2,650 | 2,667 | 2,904 | 2,930 |
| Rewiring | 8,192 | 2,628 | 2,740 | 2,786 | 3,040 | 3,044 |
| Adders | 8,192 | 2,496 | 2,588 | 2,640 | 2,874 | 2,884 |

The entries count successful worlds. A *common tree* has access to its own readings but must use the same policy on both arrangements. The two columns that restrict $e$ let the planner know the arrangement from the start. Restricting $e$ to the last purchase allows skipping it. **The timing matters.** On the five transfer sets, removing $e$ altogether forfeits 2,555 public diagnoses out of 53,248 trials. Reserving it for the third purchase costs 99. Of 1,664 arrangements, 1,166 require the option to use $e$ to reach optimum, yet only 47 require access before the third purchase. An optimal strategy can start with $e$ on just 18 arrangements. The other 1,646 require an ordinary opening. These are exact plan comparisons, without any learned policy or test-set optimization of network weights.

### An alias in the input

Let $P$ be the ordinary twin pair on which $x$ agrees with $y$, $Q$ the pair on which $x$ agrees with $z$. Let $J$ be the ordinary tests separating $P$ from $Q$. Each observation cell is specified by purchases and readings. A pair *matches* that cell when its ordinary readings agree with the ordinary part of the history.

* Without $e$, the number of distinct surviving names is identical in both arrangements.
* With $e$, the number in B minus the number in A equals the indicator that $P$ matches minus the indicator that $Q$ matches. Indeed an aligned pair contributes one name after either $e$ reading, while a reversed pair contributes two. Names outside these pairs contribute equally.

Thus the two initial outcomes of each proposed test have exactly the same distinct-name counts on both arrangements. The one-step features of the [earlier controller](../../experiments/unknown/PROTOCOL.md) also use world counts, distinct complete words, side sizes and the balance of remaining cuts. All these depend only on setting-specific word multisets. The complete fourteen initial vectors agree, including the distinct-name coordinates. The scalar input based on world count and repeated occurrences of names also agrees at these cells. Either representation considered **only one purchase ahead** has the common-first bound. Simulating longer sequences can make the same features informative.

After one purchase the next-action vectors expose a difference precisely when the opening was $e$ or a test in $J$. Across all two-test cells, $4|J|$ distinct-name counts differ. Each pair $\{e,j\}$ with $j\in J$ has four such outcomes. At three tests, the analogous count is $4[\binom62-\binom{6-|J|}2]$. [The geometry checks](geometry.py) verify both equalities and the complete one-step alias on every device.

There is a shortcut to distinguishing these inputs. Count the worlds in each proposed first-action outcome for which the **complete** response would prove a specimen. On the two outcomes of each test in $J$ the counts in A minus those in B are $+4,-4$ in some order. This follows because both names of the aligned pair would be provable, and neither name of the reversed pair would be. The counts agree everywhere else. Even this one additional scalar per outcome therefore breaks the opening alias within each pair. The bound concerns access to this information. It gives no lower bound on computation.

### What the receipts contain

* [Device checks](devices.json) cover 1,344 instruments and 731,136 archived positions. The six ordinary tests recur across five tables. There are 215,040 specimen and sensor positions before this repetition. The [physical replay](physical.py) checks gates with bit-parallel logic and Icarus Verilog, and optics by direct complex field sums and a separate pair-displacement calculation. It verifies the ordinary cells, control, sensor distance, pairwise counts and counts within strata of refined class size. This is simulation.
* [Generation replay](stream.json) covers all 38,366 bank seeds and 35,643 candidate screens, including rejected draws. It uses the original random stream and native gate and aperture bank constructors. The [independent selection code](sampler.py) rebuilds polarities, compatible columns, swaps, forced opening counts, choices and inclusion ledgers. The [catalog reader](data.py) rebuilds the apparatus identities and sorted row-distance signatures from 41 previous catalogs, finding 14,480 device identities and 51,245 signatures before this study. No qualifying candidate in the new streams was lost to the collision filter.
* [Exact prices](values.json) include all 18,816 forced openings and 85,442,774 shared trees. The latter are decision procedures on these specific instruments, with a stop option at every nonempty cell and purchases restricted to those splitting the cell. Different unreachable branches or predictable purchases do not contribute multiplicity. The [projection recursion](forest.py) retains the highest count, the smallest total expenditure at that count and the number of trees attaining each. A [separate C++ traversal](literal.cpp) expands every tree, checks all forced and unrestricted scores, costs and multiplicities, the common, assisted, joint and disclosure optima, the three partial-information counts and the distribution of both public scores and disclosure together.
* [Negative controls](controls.json) include 24 alterations to existing circuit and optical records. The checks also exchange the two arrangements and apply a joint relabeling, test permutation and polarity reversal to one fixture per cohort. An additional calculation applies each of the ordinary first and second readings, then directly counts the last-test successes with and without the changed test available. It matches every cohort total in both timing conditions. All these checks were made inside the same project.

### Reading the receipts

The price tuple is `[wins, purchases, count-optimal trees, least-cost count-optimal trees]`. The per-device data from `--rows` give both sets of seven forced prices, count and cost extrema for the use of $e$, fixed-batch counts and exposure restrictions. `first` and `second` require common actions for one or two steps before disclosing the arrangement. `features` gives the policy both candidate instruments and discloses the true one as soon as the available one-step vectors differ. `common` never discloses it. `assisted` supplies the setting to the final reader. `joint` asks for a complete class of observationally indistinguishable worlds. `known` additionally reveals the setting to the planner. `full` counts public identifiability with all tests. `reveal` counts the mass on which the public verdict discloses the arrangement. These last five quantities have a denominator of 32 worlds per instrument. Swapping the two pairs preserves their values. The paired public totals have 64. The histograms for `first`, `second`, `features` and `common` show *counts lost* relative to separate optima, while `strict` tallies the indicated properties. The two additional histograms `reveal_possible_from` and `reveal_required_from` give visit horizons in the [repeated-use analysis](FEEDBACK.md).

## Reproduce

Use Python 3.12 for an exact match to the bank sampling stream. The numerical checks require only the standard library. Run from the root of the source tree.

~~~sh
python -BS -m tools.placementcheck
python -BS -m tools.placementcheck.controls
python -BS -m tools.placementcheck.feedback
python -BS -m tools.placementcheck.stream
python -BS -m tools.placementcheck.devices --verilog
python -BS -m tools.placementcheck.literal
~~~

The last two commands require `iverilog` and `vvp`, and a C++17 compiler named `c++`, respectively. Omit `--verilog` for a Python-only device replay. Add `--print` to any of the first five commands to emit the fresh result instead of comparing to the stored receipt. The first command also supports `--rows` for the full, ordered per-instrument records. Each command checks the corresponding source inputs. No model downloads or learned controllers are involved.
