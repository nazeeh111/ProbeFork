# Which diagnoses can a policy afford?

A missed diagnosis can mean several things. Perhaps the instrument cannot resolve that case in time. Perhaps targeting that case would force the experimenter to sacrifice other diagnoses. Or every optimal policy would have resolved the case and the agent made an avoidable mistake. ProbeFork computes the difference and lets a second algorithm check the answer.

**Try the [offline lab](../demo/index.html).** Choose **Same cases → Compare twins → Explore individual cases**. Inspect mask 0. It takes three readings on either instrument. The best policy that includes mask 0 certifies three cases on each side. That costs one success on A, where four are achievable, and nothing on B.

## Check a case from the command line

Run in a fresh directory with `probefork` installed. The examples use zero-based test and candidate numbers. Proof writers require a new file.

~~~sh
python -m probefork construct same-rows > twins.json
python -m probefork explain twins.json --budget 3 --proof cases.json
python -m probefork check-explanation twins.json cases.json --budget 3
python -m probefork explain twins.json --arm right --budget 3
~~~

The first entry for A reads

~~~json
{
  "row": 0,
  "minimum_tests": 3,
  "solve_loss": 1,
  "miss_loss": 0,
  "status": "costly",
  "witness": [0, 1, 3]
}
~~~

To prioritize mask 0, measure detector 0. While readings agree with its predictions, continue along the witness. On the first disagreement switch to a count-optimal continuation. This is a policy selected in advance. It never gets told whether mask 0 is the truth. The listed path attains the lowest loss. It need not be the shortest way to resolve the case.

After measuring 0 and 1 and seeing two zeros, check how the answer changes.

~~~sh
python -m probefork explain twins.json --budget 3 --reading 0=0 --reading 1=0 --proof next.json
python -m probefork check-explanation twins.json next.json --budget 3 --reading 0=0 --reading 1=0
~~~

One reading remains. The conditional optimum is one, and now mask 0 is optional. Detector 3 suffices. The budget includes previous readings. Check the original panel and transcript independently. The proof can verify an implication from those inputs, never their physical authenticity.

## Two constraints, four outcomes

Each leaf uses the exact reader. Certification includes proving an entire indistinguishable class. Forcing a **miss** means that the case still has distinguishable rivals at termination. A policy can stop early. It cannot refuse to count an already established conclusion. For each surviving row separately, subtract the largest attainable count satisfying the stated constraint from the unconditional optimum on the same evidence.

| Status | `solve_loss` | `miss_loss` | Interpretation |
|---|---:|---:|---|
| Impossible | `null` | 0 | No strategy within budget resolves this case. |
| Costly | Positive | 0 | Some strategy resolves it. Every optimum misses it. |
| Optional | 0 | 0 | Optimal strategies disagree on this case. |
| Mandatory | 0 | Positive or `null` | Every optimum resolves this case. |

`null` means the constraint is infeasible. For example, at a proven tie the whole class is mandatory and forcing a miss is infeasible. “Impossible” here refers to **certifying the response class with this budget**. A case can be impossible in this sense even when the full instrument would identify it uniquely. Conversely, a fundamentally ambiguous class can be mandatory because its ambiguity is easy to prove.

All counts give one vote to each live candidate. All optimal trees count, including those with different expenditures. The prices are individual lower bounds. Adding them can double-count the same lost opportunities.

### Use the API

~~~python
from probefork import check_coverage, coverage_proof
from probefork.realize import seed

a, b = seed("same-rows")
proof = coverage_proof(a, budget=3)
assert proof["result"]["rows"][0]["witness"] == [0, 1, 3]
assert check_coverage(a, 3, proof)
assert not check_coverage(b, 3, proof)
~~~

The [producer](../probefork/diagnostics.py) assigns the loss in optimal count to each choice. Follow a path on one candidate, optimizing the unused sibling at every split. These losses telescope. A shortest path to a pure class minimizes the price of including that candidate. A path to a nonpure cell followed by a stop prices a miss when the remaining optimal count is added. The verifier first checks the full [optimality proof](../probefork/certificates.py). It then works backward through every verified state, constraining only the child containing the candidate. It checks both prices, the shortest attainable depth and the submitted route. Small exhaustive tests [enumerate the full sets of successes](../tests/test_coverage.py).

## A stronger match between instruments

![Every fixed triple resolves the same rows in both instruments. A has one optimal set of four, while B has sixteen optimal sets of three.](images/cases.png)

Read the dark dots down each column. The test indices below the left panel list each of the 20 possible triples. The highlighted triple `2, 3, 5` resolves masks 12, 13 and 18. It is the best fixed choice for either menu.

Every one of the **64 subsets**, including unaffordable ones, resolves exactly the same named masks on both instruments. This fixes even the result of reweighting the masks for a fixed subset. Response labels are allowed to change. The two instruments also agree on every fixed batch's multiset of cell sizes and on every labeled one- and two-test distribution.

- With A, every three-step optimal policy resolves exactly `{2, 5, 12, 18}`. Each of five other reachable cases costs one success to include.
- With B, the sixteen optimal sets collectively cover nine cases. None of the nine is mandatory.
- Thirteen further masks are impossible within budget in either instrument. Every mask can be identified with the full menu.

The [proof](../paper/named-proof.tex) extends the construction to every order $k\ge2$. Match labeled laws through order $k$ and change only one test. With distinct full binary rows, the earliest possible difference in optimal certification occurs at budget $k+1$. Matching the named successes requires at least $k+4$ tests, one more than [matching profiles alone](width.md). The construction attains both thresholds. Adding share bits preserves each copy's two prices exactly in absolute counts.

The [executable checks](../tools/check_rows.py) compile the same mathematical pair into digital circuits and two optical models. They compare all fixed subsets and enumerate attainable success sets on four seed pairs. The [record](../results/audit/rows.json) also checks copies of the six-test example through order four. With Icarus Verilog installed, run from the repository root

~~~sh
python -m tools.check_rows --verilog --through 4
~~~

The [research audit](research/novelty.md) connects these sets to teaching sets, unlabeled certificates and local reducts. See the [evaluation protocol](../experiments/COVERAGE.md) for how the analysis was applied retrospectively to recorded policies.


## What failed on held-out optics?

The [main records](../results/paths) and the [row audit](../results/coverage) include 76 archives, 11,264 menu and budget combinations and 184,832 candidate positions. Counting repeated evaluations of all policies gives 29,203,456 episodes. A [second implementation](../tools/rowcheck/README.md) reconstructs the possible score sets, verifies when each case became infeasible along each path and checks all 608 arrays and 1,729 table rows.

Here is the direct paired numerical selector on the main 320 optical systems, with the exact reader. The counts include twelve training seeds, all sixteen truths, both refinements and both budgets. They describe the recorded sample.

| Position at the start | Trials | Certified | Missed |
|---|---:|---:|---:|
| Impossible | 20,700 | 0 | 20,700 |
| Costly | 15,972 | 4,450 | 11,522 |
| Optional | 48,804 | 27,057 | 21,747 |
| Mandatory | 160,284 | 141,563 | 18,721 |
| Total | 245,760 | 173,070 | 72,690 |

Of the 51,990 initially feasible misses, 14,126 first became infeasible after purchase one, 21,109 after two, 11,130 after three and 5,625 after four. Only the longer budget contributes to the last count. An early loss of feasibility for the actual truth can occur even in an optimal experiment because the policy has to trade off different cases before it knows which one is real.

The exact score is 186,684. Every optimum resolves 160,284 mandatory and 26,400 optional cases. The selector gave up 18,721 mandatory cases but solved 657 more optional cases than this allocation and 4,450 costly cases. Its total deficit is therefore $18{,}721-657-4{,}450=13{,}614$. Simply counting mandatory misses would overstate the gap.

[Per-policy counts](../results/coverage/breakdown.csv) · [Initial statuses](../results/coverage/classification.csv) · [Independent replay](../tools/rowcheck/evidence/paths.json)

### Three different thresholds

With one changed column, six tests, three purchases, distinct full words, identical named successes for all 64 subsets, matching profiles and labeled counts through pairs, the first population size depends on the question. A prescribed first test can change value at 18 rows. The best attainable total can change at 22. The sets of optimal openings can be disjoint at 26. The [finite search](../tools/rowcheck/bounds.md) normalizes the singletons by symmetry and tests placements of the doubletons. The normalized counts are not prevalence estimates.

Use [preserving rollout](retention.md) to keep a policy's original successes while trying to improve it. That guide also shows an individual obligation that changes even when the full labeled distribution of readings agrees.


## Two sharp probability gaps

Suppose the same named cases can be certified with each fixed set of tests, every batch preserves the distribution of surviving set sizes and all labeled reading laws agree through order $k$. Assume distinct complete binary responses, unit cost, uniform weights and one changed test.

- With up to $k$ readings the scores agree. Every adaptive leaf has the same size on either instrument.
- With $k+1$ readings, every finite difference in **optimal success probability** is strictly below $1/6$. The limit is sharp over growing orders. The optimal probabilities in the [attaining sequence](../paper/deadline-tight.tex) tend to $1/2$ and $1/3$. If $N$ is the population and $g$ is the positive difference in counts, the inequalities $N>2^k+4g$ and $N\ge8g-2^k$ force $N/2^k\to3$ along any such sequence.
- With a longer horizon, the supremum can reach $1/2$ for each fixed matching order. The [larger-gap construction](../paper/halfgap-proof.tex) has a different budget and library.

The first limit still holds if the number of tests beyond $k$ is allowed to grow arbitrarily slowly without bound. Sharpness for a constant additive allowance remains open. The [on-demand generator](../tools/limitfamily/README.md) executes a prescribed policy on finite instances with up to 5,774,407 tests in the release checks. The [separate audit](../tools/tightdeadline/README.md) verifies individual steps of the proof on finite inputs. Neither computes an optimal decision tree for these large libraries.

A different [minimum-width family](implicit.md) can force both an unequal optimum and disjoint optimal first choices with only $k+4$ tests for $k\ge3$. There the gap is exactly one diagnosis. Its [calibration variant](calibration.md) measures how well an agent can learn which of those openings to take.


## Why an odd number of candidates changes the answer

Suppose a library has an odd number of equally likely candidates. For every fixed subset of binary tests, record only the **mean number of candidates left**. Together with the marginal number of ones on each test, these summaries determine the entire distribution of response words. The mapping from words to physical names can still be unknown. If the labels of zero and one are arbitrary, independent flips of the tests are the only remaining freedom.

This is a restriction on proposed benchmark pairs. With an odd population, matching every batch profile and the one-test counts forces the optimal count to agree at **every** budget. All 128 summaries agree in the [38-mask example](../demo/starts.html). Its even population allows the optimal counts to differ.

For even sizes near $N=\rho\,2^k$, with $1\le\rho\le3$, the largest possible difference in counts at budget $k+1$ is $(\rho-1)2^k/4+o(2^k)$. This assumes one changed test, all named fixed diagnoses and profiles preserved, matching labeled readings through order $k$, uniformly weighted distinct binary responses and any diverging allowance of extra tests. For $\rho\ge9/2$ the asymptotic maximum is $2\cdot 2^k/3+o(2^k)$ diagnoses. Dropping the profile match extends these results to odd sizes.

![For even populations the maximum gap peaks at one sixth at a population of three times 2 to the k. Between 3 and 9/2 times 2 to the k the lower and upper bounds differ by at most 0.43 percentage points.](images/density.png)

The shaded region is the remaining mathematical uncertainty. Both bounds apply to exact population sizes under the stated limits. It is possible to lose almost one sixth of all diagnoses when $N$ approaches $3\cdot2^k$, but to lose more diagnoses in absolute terms when $N$ is larger. See the [proof](../paper/density.tex), [construction](../paper/dense.tex) and [reconstruction code](../tools/oddprofile/README.md).

A [second large library](mixture.md) uses interchangeable tags to combine populations of 30 and six names without giving up any of the fixed matches. It is small enough after a common prefix to evaluate every learned policy exactly, including all its tied choices.

The [independent finite checks](../tools/densitycheck/README.md) cover 134,217,728 fixed subsets via grouping on an example with 3,136 rows. They verify the name, profile and labeled matches. The scores 512 and 256 belong to two prescribed policies. Optimal scores for this finite example remain unknown.

A [reduced example](../tools/tightdeadline/large.json) with 320 cases illustrates why optimization matters. Changing the instrument lowers the score of a particular strategy from 32 to 24. All 17 forced first-test scores nevertheless agree. The optimal policies both certify 56 cases.
