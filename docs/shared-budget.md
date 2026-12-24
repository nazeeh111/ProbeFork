# When the next measurement should be on a different device

You have a line of independent devices to diagnose. Every device uses the same six available tests. A test can be bought once **per device**. A single deadline applies to the entire line. The score is one only if every device has a verified diagnosis. An unresolved device leaves the job incomplete. You can revisit a partially examined device later.

Try the [offline two-device bench](../demo/deadline.html) and its [worked example](../demo/README.md#share-a-single-deadline). Both strategies can be replayed on the same hidden pair.

Two versions of the instrument give exactly the same answer to these questions about one device.

* How many cases does each fixed set of tests identify, and which ones?
* What is the distribution of remaining candidate counts after any fixed batch?
* How many cases can the best adaptive policy resolve, given any budget?
* What if you prescribe any initial batch, see the answers together and adapt thereafter?

These are counts **before** the prescribed batch returns. Start with test 5 and allow four further purchases. A can resolve 9 of 11 cases on a zero and all 13 on a one. B resolves 11 cases on either branch. Both totals are 22. See the [conditional comparison](research/composition.md).

Yet at **two devices and nine measurements**, the best schedules resolve both with probabilities 390/576 on A and 384/576 on B. The effect grows because the time to finish one device differs.

## Reproduce the small case

~~~sh
python -m probefork construct pooled > devices.json
python -m probefork pooled devices.json --copies 2 --budget 9 --exact
python -m probefork pooled devices.json --copies 2 --budget 9 --arm right --exact
~~~

The CLI returns 65/96 and 2/3. The corresponding serial optima are 91/144 and 5/8. Use `--serial-only` to run just the ordered search. Both rules have the same budget limits. Four readings can identify some pairs. Twelve suffice for all and no smaller deadline gives that guarantee. The default physical realization uses 24 masks. Add `--device circuit` to the construction command for a stuck-wire realization. In either case the only change per device is the final test. Applying the change to a line of devices changes that many tests in the full problem.

## Run the policy

~~~python
from probefork import PooledEpisode, PooledOracle
from probefork.realize import construction, realize

pair = realize(construction("pooled"), "circuit")
episode = PooledEpisode(pair.right, rows=(7, 21), budget=9)
observation = episode.observe()
planner = PooledOracle(observation.table)
while (choice := planner.choose(observation)) is not None:
    device, test = choice
    observation = episode.measure(device, test)
reports = observation.reports()
score = episode.submit(reports)
assert score.valid and score.spent <= 9
print(observation.histories, reports, score)
~~~

The row tuple above is for a replay. An evaluation draws one independent uniform row per device and keeps the tuple private. A policy receives only the public response table, separate acquired histories and remaining budget. A complete report is a tuple of local proofs. The Cartesian product of the surviving sets describes all possible hidden tuples. The verifier checks every component and rejects the entire submission if any claim is invalid. An honest unresolved report on at least one device gives zero if the other reports are valid.

`PooledOracle` optimizes over all next device and test choices. It stops when the entire job is conclusive or no continuing schedule can succeed. Its value is the exact fraction of hidden tuples on which the joint task can be completed. It treats copies with identical survivor sets as exchangeable. The optimization has no secondary cost criterion. Tied actions and realized costs can change with the order in which equivalent subproblems are considered. `budget_limits(copies)` returns the smallest budget that permits any success and the smallest one that guarantees success. To compute the latter, take the minimum over next tests of one plus the worse child depth. This quantity adds across devices. An adverse answer can decrease the sum by at most one, and running each local guarantee in turn attains it.

The solver merges local states with the same row count and the same set of unordered child pairs, working upward from resolved states. This preserves the available actions and the probability of their outcomes. A resolved group of five rows still contributes five cases. The device that should be measured and the physical detector index are recovered from the actual histories. If every informative policy has the same completion-time distribution on each remaining device, interleaving cannot change the product of their generating polynomials. The implementation uses this fact to handle large jobs with fixed time distributions. The general search is still combinatorial. Use `Completion.bounds` for large jobs.


## Why the single-device curve misses the effect

![One-device optima agree at every budget. With a shared deadline, the lower bound on success in A rises while the upper bound in B falls.](images/deadline.png)

Let $D$ be the number of measurements to finish a diagnosis if work can continue to completion. In A the smallest possible average is $113/24$. In B it is $114/24$. Neither is read off from the isolated deadline scores. Those scores can use **a different tree at each deadline**. Completion requires one consistent policy across all depths.

For $n$ devices, an intermediate deadline per device makes optimal success tend to one on A and zero on B. A can repeat a minimum-mean tree. To bound B, optimize the discounted completion moment $E[z^D]$ at $0<z<1$. Its maximum on $n$ devices is the $n$th power of the one-device maximum, even if the agent switches between devices. An on-time success with total budget $B$ contributes at least $z^B$ to the expectation. The resulting upper bound needs only a one-device computation. This is an application of [discounted-score tensorization](https://arxiv.org/abs/2512.08268).

| Devices | Budget | Lower bound on A success | Upper bound on B success |
|---:|---:|---:|---:|
| 2,400 | 11,350 | 75.81% | 39.50% |
| 4,800 | 22,700 | 93.85% | 15.61% |
| 9,600 | 45,400 | 99.60% | 2.44% |
| 19,200 | 90,800 | 99.99% | 0.06% |

A tighter [independent calculation](../tools/schedulecheck/README.md) at 9,600 devices sums the exact completion probability of a particular tree on A and optimizes the discounted bound at a chosen weight of 24/25 on B. A can exceed 99.9588%, while B cannot reach 1.8032%. The gap exceeds **98.1556 percentage points**.

The displayed bounds in the table round outward. The [record](../results/audit/pooled.json) uses integer arithmetic rounded outward at one part per trillion. The archived `gap_lower` is a lower bound on the absolute difference. A zero there determines neither the sign nor equality. These are implications of the finite laws. We did not train a policy on a line of 19,200 devices.

~~~python
from fractions import Fraction
from probefork import Completion
from probefork.realize import seed

fast, slow = seed("pooled")
assert Completion(fast).law.mean == Fraction(113, 24)
a, b = seed("pooled-perfect")
assert Completion(a).law.through(1000, 4000) == 1
achievable, upper = Completion(b, Fraction(3, 4)).bounds(1000, 4000)
assert 0 < achievable <= upper == Fraction(95, 96) ** 1000
~~~

The second pair trades away equality of individual deadline scores. It makes the separation possible with 16 masks and a guaranteed four-test strategy on A. `Completion.bounds` returns a feasible probability from repeating the selected tree and an upper bound for any schedule. It evaluates the feasible fraction by exact polynomial convolution. Arithmetic grows with the number of devices. `--discount` on the CLI chooses the positive rational discount for the upper bound. Two additional minimum-mean trees also compete for the CLI's lower bound.


## A reason to leave a device unfinished

On instrument B take the deadline to be the integer part of $19n/4$. Suppose a serial scheduler can replan after every purchase but must finish the current device before starting another. Even this scheduler cannot match a policy that starts by measuring detector 5 on every device in the examples below.

1. If the first answer is one, 13 cases survive. Their fastest average completion has just one distribution of durations. Finish these devices first.
2. If the answer is zero, 11 cases survive. Keep these devices until you know the remaining budget. For each one, choose between two trees with equal mean duration. One is less variable. The other offers a better chance of a quick finish at the risk of a longer path.
3. For each outstanding device, the [finite recursion](../tools/poolcheck/schedule.py) chooses the duration distribution giving the greatest probability of completing all remaining work. The only information it needs at this point is the number of devices and time left.

| Devices | Readings | Best serial | This interleaved policy |
|---:|---:|---:|---:|
| 32 | 152 | 61.81% | 62.12% |
| 64 | 304 | 59.24% | 59.80% |
| 128 | 608 | 57.29% | 58.06% |
| 256 | 1,216 | 55.83% | 56.80% |
| Limit | $19/4$ per device | 52.18% | 53.66% |

With just two devices on B this particular schedule achieves 334 of 576, short of the best serial schedule at 360. Allowing the last device to use its optimal policy for the remaining budget raises the count to 368. The best unrestricted interleaving resolves 384. The strict advantage in the limit holds for any fixed real offset $s$ at deadline $\lfloor 19n/4+s\sqrt n\rfloor$.

The finite numbers are counts over all possible hidden tuples, divided by their population and rounded. The serial column optimizes over all complete trees. The interleaved column is a feasible schedule at each finite size. It optimizes among schedules that use only mean-minimizing decisions. The [proof](../paper/pooled-proof.tex) shows why this extra restriction no longer changes the limiting probability.

## Train a scheduling policy

The [Gymnasium entry point](api.md#independent-devices-with-a-shared-deadline) supports both schedules. [Six MaskablePPO runs](../examples/POOLED.md) tested the integration. All final models improved over initialization but fell short of entropy's 300 successes out of 576. With switches permitted, seed 61 obtained 242 on A and 242 on B. Six previously solved pairs were lost and six others were gained. Equal counts alone conceal this change.

## Check the evidence

~~~sh
python -BS -m tools.poolcheck
python -BS -m tools.poolcheck --verilog
python -BS -m tools.poolcheck.initial
python -BS -m tools.schedulecheck.reference --evidence results/audit/pooled.json
python -BS -m tools.schedulecheck.api_probe
~~~

The default [checker](../tools/poolcheck/finite.py) enumerates complete local depth histograms, checks the named matches and uses a single expanded 576-row table to verify the two-device solutions. The second command additionally checks the general solver, both optical realizations and the gate implementation with Icarus through matching order four.
