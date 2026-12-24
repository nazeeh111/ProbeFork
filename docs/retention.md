# Improve a policy without dropping a previously resolved case

A higher mean can come from adding many successes and losing a few. For a diagnostic policy those losses matter. Someone may be depending on a particular fault being caught.

ProbeFork can take an existing deterministic selector and **keep every case for which it already obtains a complete certificate**. It also computes the best possible total under that restriction and the fewest previous successes that must be lost to reach the unconstrained optimum.

## One required case

Consider nine aperture masks and five possible tests. Only the final detector's reference changes. The response-word distribution is identical, even when the full five-bit patterns are retained. Every fixed subset certifies exactly the same named masks. Both instruments can resolve six cases with three purchases, and a fixed triple resolves at most five. The difference appears if mask 0 matters.

~~~sh
python -m probefork retain examples/optics/priority-a.json --case 0 --proof keep.json
python -m probefork check-retention examples/optics/priority-a.json keep.json --case 0
python -m probefork retain examples/optics/priority-b.json --case 0
~~~

| Instrument | Best total | Best total if mask 0 is required | Does every optimal tree solve mask 0? |
|---|---:|---:|---|
| [A](../examples/optics/priority-a.json) | 6 | 5 | No, every optimum misses it |
| [B](../examples/optics/priority-b.json) | 6 | 6 | Yes |

Masks 0 and 1 exchange complete words. Each requires exactly the fixed index set `{0, 1, 4}` or a superset. The other masks keep their predictions. The three answers on this batch need not be the same. The question is which other paths a shared policy can fit around that one record.

This pure exchange is a separate control. The [training generator](../probefork/generate.py) explicitly rejects pairs that are equivalent by permuting candidates within old classes. [The check](../tools/check_priority_case.py) recreates these panels on two optical devices and one digital circuit. The [receipt](../results/audit/priority.json) records every fixed subset and optimal set. [Independent calculations](../tools/rowcheck/swaps.md) study this type of example.

## Protect a complete policy

Omit `--case` to protect every case resolved by the shipped numerical selector, or repeat it to name a required list. Each name is a row index. For a policy's success on a tie, all the tied rows are protected.

~~~sh
python -m probefork retain examples/circuit/mux.json --budget 3
python -m probefork play examples/circuit/mux.json --policy preserve --budget 3 --row 0
~~~

The first command optimizes the two priorities exactly. The second demonstrates the less expensive rollout rule on one replay row. That row is set outside the policy for inspection.

~~~python
from probefork import PreservingRollout, Retention, Selector, check_retention, generate

table = generate(17, n=16, m=6).left.compile()
selector = Selector(table)
upgrade = PreservingRollout(table, selector.choose)
protected = upgrade.incumbent(3)
first = upgrade.choose(table.full, 3)
keep = Retention(table, protected)
total = Retention(table, protected, first="total")
assert keep.value(3).kept == len(protected)
assert keep.value(3).solved <= total.value(3).solved
assert check_retention(table, 3, protected, keep.proof(3))
~~~

### The rollout guarantee

At a public state, simulate the base policy to the end from each candidate row. Cache its set of successes. Try each informative test, simulating base continuations after both answers. Reject a test if that simulation loses any of the original successes. Among the rest choose the highest count, then the most balanced split, then the lowest index. Replan on the real answer.

The base action is feasible because it recovers exactly the original set. If the base stops without resolution, the protected set is empty. On each child the same construction preserves the successes of its base continuation by induction on the remaining budget. The two children are disjoint, so those sets combine. This proves the claim at the parent. It also proves weak improvement under any distribution over the same rows. A single loss would violate that guarantee for the distribution concentrated on the lost row.

The rule assumes a stationary noiseless table, an exact interpreter and a deterministic base that depends only on the live set and remaining budget. The hard budget is preserved. Expenditure on a particular row can increase. The guarantee can fail if the model changes, a reporting policy makes mistakes, a test has errors or a learned base changes behavior between simulation and execution.

### Two exact comparisons

Let $s$ be the total count of certified rows and $k$ the count among protected cases. Both are integers between zero and $N$.

- `first="keep"` maximizes $(N+1)k+s$. If the original case list came from a feasible policy, every protected case can be kept. With an arbitrary list, check `kept` before interpreting `solved`.
- `first="total"` maximizes $(N+1)s+k$. Subtract the resulting `kept` from the list size to obtain the minimum number of losses at full performance.

The [portable planner](../probefork/retention.py) gives each row an integer weight. For the first priority it uses weight $N+2$ on protected rows and one otherwise. For the second it uses $N+2$ on protected rows and $N+1$ otherwise. This is equivalent to duplicating rows. A proof needs just one prediction per row and test. The [certificate checker](../probefork/certificates.py) independently derives and verifies the weighted count and cost at every reachable state, with weights bound to the externally specified order and cases. The last tiebreak minimizes weighted expenditure. The [tests](../tests/test_weights.py) compare the values and decisions to literal duplication and exercise large serialized proofs.

The [batch comparison](../experiments/RETENTION.md) works directly on sets. It evaluates the original, ordinary rollout and preserving rollout on identical public states, and uses the two exact priorities as bounds.


## What happened on optical diagnoses?

The [measurement records](../results/retention/paths/) keep the same candidate, budget, menu and selector weights. Changing the controller can still change who gets diagnosed.

| Primary optics, twelve seeds | Verified | Newly certified | Previously certified and lost |
|---|---:|---:|---:|
| Original selector | 70.42% | — | — |
| Ordinary rollout | 75.52% | 27,503 | 14,986 |
| Preserving rollout | 73.14% | 6,686 | 0 |
| Best total with full retention | 73.54% | 7,651 | 0 |
| Maximum total with fewest losses | 75.96% | 20,700 | 7,086 |

Each row of the table covers the same 245,760 cases, including two budgets, two arms and twelve seeds on the same 320 systems. These trials are correlated. A new certificate can prove ambiguity or a single diagnosis. The denominator includes all trials, so the percentage lost under ordinary rollout is 6.10%. Among 15,360 menu and seed combinations, 6,726 had at least one regression.

The preserving rule improved the main certificate rate by **2.72 percentage points** [2.23, 3.24], versus 3.11 [2.57, 3.66] available at the exact optimum with full retention. On the second optical sample of 192 systems the gain was 2.78 points [2.26, 3.33]. These are retrospective pointwise 95% intervals from 10,000 paired draws across systems and training seeds. That second evaluation uses the same twelve trained selectors. The [independent training replication](learning-replication.md) uses different weights.

[All outcomes](../results/retention/tables/outcomes.csv) · [Intervals](../results/retention/tables/effects.csv) · [Per-checkpoint counts](../results/retention/tables/seedwise.csv)

In those tables `safe` means preserving rollout and `keep` means the best count under the retention constraint. `avoidable_loss` measures their difference in total success. Both keep every earlier success. `forced_loss` counts prior successes that even the most accommodating unconstrained optimum must sacrifice in aggregate. There can be several distinct best sets. The table does not imply that any particular member must be lost.


## Why a list can be expensive even when each name is free

A nine-mask example distinguishes two individual prices. A stronger construction asks what can happen when **all individual prices agree**.

Consider the [two-exchange family](../tools/keepcheck/JOINT.md). One detector changes on four rows. Each complete response pattern keeps its frequency. Every fixed set isolates the same named diagnoses. Even the cost of requiring or omitting each individual name stays fixed. Yet a list of earlier successes is free to keep on B and can cost nearly the whole attainable population on A. At 128 cases and seven purchases, the unrestricted optimum is 120 in both arms. Retaining a particular four-case list allows 88 on A and all 120 on B. The A optimum need drop just two earlier cases.

A [second family](../paper/protection.tex) changes two rows only. It keeps every individual inclusion price, while some omission prices differ. The common rule used to produce the list sees the public table and names. On 89 rows, keeping 0, 15 and 78 allows 49 successes on A and 85 on B. Both unrestricted totals are 86. The [explicit trees and finite optimality checks](../results/audit/sparse.json) cover this example and a larger one. These examples are constructed controls. The random training generator excludes changes equivalent to swapping names within an existing class.

## Independent verification

The [second implementation](../tools/keepcheck/README.md) rebuilt every attainable success set at the retention study's starting states. It checked 17,910,720 neural choices and all 8,847,360 retention trajectories, including models and panels outside the table above. The [record](../tools/keepcheck/receipt.json) distinguishes those checks from overlapping comparisons against earlier studies. These checks use the same learned weights and data.
