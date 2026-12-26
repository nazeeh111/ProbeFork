# Seven tests can reveal their own roles

[Population](../../probefork/data/seven.tsv.gz) · [Study protocol](../../experiments/pooling/PROTOCOL.md) · [Opening counts and costs](openings.tsv) · [Verification record](evidence.json) · [Structural controls](roles.json)

The 192 pairs were deliberately selected for incompatible optimal first measurements. They are a finite challenge with considerable common structure. **All 384 instruments reveal the location of the replaced test** from their own public predictions. One can also predict the stratum of 190 of the 192 pairs using a check on two-test batches. These are properties of this collection. There is no hidden target information in either statistic.

## Reproduce the checks

From the repository root run

~~~sh
python -BS -m tools.sevenaudit
python -BS -m tools.sevenaudit --all
~~~

The first command uses just Python 3.11 or newer. It checks the decoded input digest, named alignments, projections, adaptive values, minimum costs, controls, injected errors and structural rules. It compares all 384 instrument records and the aggregates to the released files. It leaves the receipts untouched.

The second command adds three tests that can also be run separately.

| Option | Check | Additional dependency |
| --- | --- | --- |
| `--planner` | Compare the official planner's forced counts and costs after the independent reconstruction | None |
| `--draws` | Regenerate the full proposal stream and repeat the selection | A C++17 compiler, default `c++` or set `CXX` |
| `--devices` | Exercise the public sampler, independently evaluate optical fields and simulate stuck wires | Icarus Verilog with `iverilog` and `vvp` on the executable path |

Builds go under `work/sevenaudit`. Choose a different directory with `--scratch`. These checks are separate implementations within the same project. We did not evaluate any learned network in this audit.

## What changes when the first choice is restricted?

Each of the 34 names in each setting of each pair receives the same weight. At most three measurements are available. A complete word is unique on both arms. A successful path must isolate the true name. Entries below count the names certified over 13,056 equally weighted cases. We optimize the continuation after each prescribed first test. Counts in the two middle columns each have denominator 6,528.

| Rule | Equal optima | Unequal optima | Total | Fraction |
| --- | ---: | ---: | ---: | ---: |
| Best fixed batch | 380 | 378 | 758 | 5.81% |
| Never measure the replaced test | 476 | 562 | 1,038 | 7.95% |
| Always start with the replaced test | 483 | 576 | 1,059 | 8.11% |
| Best shared opening | 572 | 576 | 1,148 | 8.79% |
| Best opening except the replaced test | 659 | 576 | 1,235 | 9.46% |
| Best opening among the three roles below | 668 | 662 | 1,330 | 10.19% |
| Unrestricted optimum | 668 | 672 | 1,340 | 10.26% |

For a shared opening we maximize the sum of the two forced counts at the same index separately for each pair. The controller then knows which instrument it faces. Allowing a distribution over first tests cannot raise the maximum of the sum. Even forbidding the replaced test at that first step leaves the best shared score unchanged. In the next row of the table the settings can take **different** ordinary openings.

The second row keeps the original identification goal. On deleting the replaced test there are 14 inseparable pairs and six singleton names. A measurement restriction still requires identifying a unique name. Switching the verdict rule to reward an ambiguity within the reduced menu would change the objective. To reproduce the restricted computation with the package, [planner.py](planner.py) sets the target partition explicitly.

The acquisition cost counts each purchased reading once per actual target. The [ledger](openings.tsv) gives one row per draw and arm. `q0` through `q6` give the maximum counts for each prescribed opening in generator order. `stop` and `continue` columns report minimum total purchases among count maximizers for that opening. The first allows early stopping on hopeless branches. The second continues to a singleton or the deadline, always measuring a test that splits the live set. Each cost is summed over 34 cases. `no_e` and its costs remove the replacement throughout and stop when no available test splits. `odd_choice_mask` records the indices tied by the public heuristic below. At unrestricted optimum the two stopping conventions use 34,212 and 39,151 purchases respectively. A count-maximizing tree need not minimize both costs.

The independent [search](audit.py) uses sets of words on the two branches of every test. It compares every continuation to the remaining depth, combining successful leaves and charges on each branch. On a tie it takes the smaller cost independently for each convention.

## The role of each test

Call the six ordinary bits $x,y_0,y_1,z_0,z_1,z_2$, low bit first. Write $e$ for the replaced test at index six before shuffling. The ordinary sites 0, 1, 6 and 7 each hold one name. Here $z=000$, $y_0=y_1$, and $e_A=x\oplus y_0$ with $e_B=1-e_A$. The singletons at sites 56 and 62 have $x=0$, $z=111$ and $e_A=e_B=0$. Fourteen additional sites each contain two names with opposite $e$ readings. Their assignment to the two answers can change between arms.

On the public response table count how many names each test would leave identifiable if we removed just that test and purchased the entire remaining menu. For $e$ the answer is six. Every other deletion identifies at least ten names throughout this population. This identifies $e$ even without looking at its 16-to-18 marginal. That marginal on its own singles out a unique test in only 74 pairs.

The two tests with an odd count of ones are exactly $y_0,y_1$. Doubletons contribute even counts. The six singleton sites contribute two ones to $x$ and each $z$ bit, but three to each $y$ bit. The $e$ test reads one on 14 members of doubletons and two singletons. Since the population is even, complementing a test preserves the parity. Both this rule and the deletion rule survive permuting the tests and relabeling names.

### Why only three openings can change value

Only $e,y_0,y_1$ can have different forced values in the two settings of this template. This statement concerns optimal three-purchase values. A different decision at a particular history can still have consequences.

* The only possible discrepancies in labeled reading counts on triples are on $\{x,y_i,e\}$. The doubletons contribute equally to all counts, and the four changing singletons cancel whenever the batch omits $x$, omits both $y$ bits or omits $e$. They all have the same $z$ bits. Starting with any $z$ therefore gives the same labeled counts at every possible terminal history.
* After $x=1$ the two conditional response multisets agree up to reversing $e$. The unchanged singletons have $x=0$, and each doubleton supplies both values. Thus either setting can simulate a tree for the other at exactly the same cost.
* After $x=0$ the number of doubleton sites at either value of each $y_i$ is five or six. For every $\{x,y_i,e\}$ cell with $x=0$ this leaves at least five names, with both outcomes possible at the last test. These triples cannot win on this branch. Every other completion has the same labeled counts in both settings. The first two purchases have matching counts everywhere.

It follows that if the optima agree and the optimal openings are disjoint, every optimal opening lies among the three roles. Otherwise any optimal $x$ or $z$ opening would be common. With unequal optima, the higher-scoring side must also open in this group. In the verified sample only ten of 384 arms require going outside it to attain the optimum.

## How much is visible from fixed counts?

These post hoc diagnostics use the same support that suggested them. We inspected marginal sizes, deletion effects and patterns of fixed successes. The diagnostic rates are descriptive and unsuitable as validation on new instruments.

A simple signal predicts a difference of optimal counts if **any pair of tests isolates a name**. It is present on all 96 unequal pairs and two equal pairs. It gives the same prediction in the two settings of a pair. Thus a controller with this signal alone still cannot tell which side has the better opening.

We also computed sharp information bounds under a uniform distribution on the 192 pairs, two settings and common permutations of the tests and their polarities. These bounds give the controller a complete instrument after its first purchase. For its opening give it a list of descriptors, one per test. A **size** is the smaller side of a test, a **deletion** is the number of singleton names after that test is omitted, and the **roles** distinguish the two odd tests as a group, the replacement, and all remaining tests.

| Descriptors | Distinct multisets | Best expected count out of 13,056 | Best stratum classification out of 192 |
| --- | ---: | ---: | ---: |
| Roles | 1 | 1,087 | 96 |
| Sizes | 55 | 1,120.5 | 155 |
| Sizes and replacement index | 55 | 1,129 | 155 |
| Deletions | 162 | $3389/3$ | 187 |
| Roles and the two-test signal | 2 | 1,144.5 | 190 |
| Sizes and deletions | 189 | 1,148 | 192 |

To obtain a row of the table, group pairs by their sorted descriptors. Within each pair, average the two-arm sum of forced counts over positions sharing the same descriptor. Conditional on the displayed list, positions with identical descriptors are uniformly permuted. Each source pair with that multiset has the same probability of producing the list. Sum the means over pairs within the group, take the largest sum over descriptors and add over groups. A group lookup attaining this upper bound can pick any position with a maximizing descriptor. The last column sums the majority stratum counts over groups. With sizes and deletions alone the lookup reaches the shared-opening ceiling and identifies the stratum perfectly. This is a statement about a finite table with access to all forced counts while constructing the lookup.

## A runnable shortcut using one instrument

The [rules](roles.py) below use one response table at deployment. We choose the opening in three ways, then optimize both remaining choices by listing splits and their singleton counts. These rules illustrate an important limit of the comparison. Exceeding the common-opening ceiling does not establish transfer outside this design template.

For an odd test $j$, count how many of the four answer cells on $j,e$ contain at least one name isolated by some third test. In a tie choose the earlier odd test in a common random priority order.

| Rule | First purchase | Expected count | Fraction |
| --- | --- | ---: | ---: |
| `odd` | Choose the odd test with the larger number of productive cells | 1,173 | 8.98% |
| `pair` | If any two-test batch wins, buy $e$. Otherwise use `odd` | 1,226 | 9.39% |
| `screen` | Compute the exact value of opening with $e$ and buy it if four names can be certified. Otherwise use `odd` | 1,280.5 | 9.81% |

The `pair` rule only uses fixed results for its first decision. It earns 650 cases on the equal stratum and 576 on the unequal stratum. Both the definition and the choice to report this exploratory rule followed inspection of the labels. The `screen` rule additionally solves the two branches of one possible opening. The cost of the mathematical computation is outside the physical budget. In all three rows our [replay](roles.py) checks the executed branches against both forced counts and continuing costs. The only possible first-step tie is between the two odd tests. Later ties preserve both score and cost. Summing ascending and descending priorities integrates these quantities exactly. This is why the totals in `two_priority_totals` in [roles.json](roles.json) are doubled.

For example, the following runs one actual optical episode. The experimenter sets the replay row. The selection rule receives just the public response words and observed history. Use it only on the seven-test challenge.

~~~python
from probefork import Episode, prove, seven_pair
from tools.sevenaudit.roles import choose

panel = seven_pair(17, domain="optics").left
words = tuple(sum(b << j for j, b in enumerate(row)) for row in panel.compile().rows())
trial = Episode(panel, row=0, budget=3)
obs = trial.observe()
while (j := choose(words, obs.history, rule="pair")) is not None:
    obs = trial.measure(j)
print(obs.history, trial.submit(prove(obs.table, obs.history)))
~~~

For this seed the recorded history is `((0, 1), (3, 0), (6, 1))`. The verifier accepts an unresolved report for zero reward after three purchases.

## How we reconstructed the population

* [replay.cpp](replay.cpp) independently consumes the specified pseudo-random stream. It enumerates all 729 partial assignments on the ordinary bits to force the changes at doubletons. With precisely one occupied singleton and one occupied doubleton in a cell, both must share the change status. Opposite singletons cannot coexist in a cell without doubletons. It then stores the occupied ordinary sites for each value of $e$ and computes the values of all possible first two purchases from their four answer cells.
* Of 40,000,000 proposals, 4,709,358 passed the change-assignment check. The 5,611 proposals with disjoint optimal starts matched the full generator stream by digest. Of them, 205 had unequal values. [draws.py](draws.py) reconstructs the quotas, checks for repeated cuts or constants, excludes distance collisions and reconstructs the resolution-preserving control. It reproduces every admitted record. In generator order 5,326 candidates arrived after their stratum was full, 93 failed the distance check before the corresponding quota was filled and 192 were admitted.
* The sorted collection of per-name Hamming distance histograms is invariant under renaming rows, permuting tests and reversing polarities. The 384 histograms are distinct as collections. This proves inequivalence of all retained supports up to those operations. Distinct parameterizations or distinct response supports need not be independent statistical replicates. The conservative uniqueness filter can discard inequivalent supports.
* [audit.py](audit.py) rebuilds the two word lists in their specified naming. It verifies the 24,576 pair-by-subset comparisons, including exact agreement of every set of isolated names, every cell-size distribution and the labeled laws through two tests. Nine deliberate data changes are rejected with the file digest check bypassed. This is a check against accidental corruption and inconsistent data. A trusted source for the verifier is still required.
* [devices.py](devices.py) takes the first public sample seed for each pair. It independently reconstructs the random row order, test order, polarities and arm swaps. It compares the resulting named cases to a direct complex wave sum and an independently emitted gate-level Icarus Verilog circuit with a movable stuck-low fault. Each rendering supplies 58,752 bit positions, counting six shared probes once and all three additions. Reusing 996 distinct pin assignments gives 33,864 simulated pin-by-fault cases. These are engineered realizations of the same binary design. They are simulation checks and provide no evidence of two independent transfer samples or of validation on physical hardware.
