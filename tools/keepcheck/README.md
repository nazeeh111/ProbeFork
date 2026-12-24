# Independent check of preserving rollout

Does an improvement in the **number** of diagnoses also protect the cases the original policy could certify? This audit independently reconstructs the policies, attainable success sets, raw paths and uncertainty estimates on the [retention study](../../experiments/RETENTION.md). The optional [joint-priority examples](JOINT.md) show why even a complete list of individual inclusion prices can miss almost the whole cost.

## What was verified

All 16 retention archives matched the reconstructed choices, including the optimal policies' tie breaks. The independent neural pass made 17,910,720 selections at 298,512 informative states. The complete replay checked 29,711,224 purchases on 8,847,360 trajectories from the retention study and compared 6,497,280 earlier lookahead trajectories. On the shared systems it also checked 2,162,688 trajectories from the primary study and 33,792 individual case prices. These overlap counts are comparisons of the same experiments.

All 108 aggregate rows and 768 seed-specific rows matched exactly. The largest absolute difference over the 84 interval records, including by-seed estimates, was below $1.4\times10^{-17}$. See the [verification record](receipt.json). This is a second implementation within the same project. It checks inference, planning and analysis on the released inputs. It does not repeat training or supply an external replication.

## Reproduce

Start at the root of the complete repository. For fresh neural scores use Python 3.11+, NumPy 2, the [research dependencies](../../docs/reproduce.md), a compatible CPU PyTorch installation and a C++17 compiler. Use the same one-thread settings as in the study. Choose a fresh destination to rerun the neural calculations.

~~~sh
python -B -m tools.keepcheck.tables
python -B -m unittest -v tools.keepcheck.test_audit
python -B -m tools.keepcheck --published
python -B -m tools.keepcheck.scores work/new-keep-scores
python -B -m tools.keepcheck work/new-keep-scores
~~~

- [tables.py](tables.py) needs only NumPy 2. It reconstructs the implications of all 8,847,360 new and 5,898,240 baseline trajectories from their observations. It checks legality and all three tables. This mode cannot tell whether a legal selection actually came from a particular model.
- [test_audit.py](test_audit.py) invokes the C++ checker and the public API. It includes a direct enumeration of tiny trees, incorrect prefixes and seed orders, and replacement of a proposed rollout by a legal, preserving base trajectory. The replacement still meets the retention guarantee but fails exact policy replay. On the actual three-purchase left menu of `optics-00009`, replacing the `smol:101` preserving rollout by its incumbent would retain all seven previous successes while missing the expected eighth. The full replay would reject the opening immediately.
- With `--published`, NumPy 2 and C++17 suffice to reconstruct every choice and table **conditional on the included [neural actions](decisions.npz)**. This includes decisions the original trajectories never visited. The checker regenerates the ordered public survivor graph, pairs it with these local decisions, then rebuilds complete strategies. This mode skips the model forward passes.
- [scores.py](scores.py) reconstructs every learned decision on every reachable informative history in the study's numerical layout. It reads the underlying catalogs and the fitted parameters. The scorer receives only the public predictions, survivors and remaining budget. The [separate context checker](../check_contexts.py) supplies independent feature and neural formulas, including the 12 initializations. It uses the same CPU PyTorch arithmetic and weights as the study. We do not repeat optimization here.
- [The full replay](replay.py) compiles [a separate solver](enumerate.cpp) in a temporary directory. It verifies all 16 archives and compares [the reference record](receipt.json) and [the supplemental diagnostic](conflicts.json). With `--export work/new-keep-results` it instead saves fresh copies, including all neural actions, to a new directory. Use `CXX` to select a compiler executable.

The scoring command can resume after an interruption using completed chunks you generated. The cache header binds all four public cohorts, 48 checkpoint files, the scalar bank and both independent inference source files. A matching digest verifies the input identity alone. An externally supplied cache is not evidence of independent neural execution. For a complete reproduction evaluate the scores yourself. Numerical tie behavior can depend on CPU arithmetic.

## Which actions and cases are checked?

The audit uses all 720 systems on both refined arms and both budgets. The 64 base methods comprise four classical rules and twelve seeds of five network variants. A menu–policy combination is one basis for counting regressions. Every hidden row, including every member of a tie, is evaluated separately within it.

The neural stage expands sets of possible rows under every informative purchase. The C++ program receives those choices along with the columns and the changed test index. It does not read any optimal values, saved trajectories or expected terminal labels.

The solver recursively enumerates **all distinct attainable sets of successful cases**. At a pure state the whole equivalence class succeeds. A nonpure state permits the empty set by stopping. Each informative test contributes every possible union of an attainable set from each branch. This proves both feasibility and completeness by induction. Duplicate columns or equivalent policies can induce the same set. The counts refer to distinct sets, not numbers of decision trees.

For each base policy, simulate both branches to obtain the success set of a candidate purchase. Compare ordinary rollout against a second rule that restricts choices to those retaining the current base set. Both prefer more successes, then more balance in row counts, then a lower index. For each exact objective, optimize directly over the enumerated sets by lexicographic comparison against the incumbent's **root** set. Recover the first test in public order whose children witness that value. This matches the archival tie rule. The [public planner](../../probefork/retention.py) optimizes the same ordered pair of counts and then minimizes weighted expenditure. It can take a different path on a tie. The checker also derives individual inclusion and omission costs, affordable depths, all forced opening values, lower and upper planning bounds, and the thirteen portfolio policies from the earlier study. A separate Python path calculation checks every observed bit and the terminal set against the original menu.

The [retention path archives](../../results/retention/paths/) are compared to all 16 [lookahead archives](../../results/lookahead/paths/). Twelve archives also overlap the [main evaluation](../../results/paths/) and [individual price study](../../results/coverage/). Those comparisons include the 63 common base methods and entropy rollout. The additional diffraction cohort evaluates the original twelve paired selectors among the other methods. It is distinct from refitting a policy in the earlier learning replication.

## Count definitions and intervals

[The original tables](../../results/retention/tables/) contain integer trial totals, integer seed-level totals and descriptive paired intervals. Added and lost counts are always relative to the incumbent. The denominator of a lost trial rate includes **all** candidate rows. The `*_any_loss` columns instead count menu–policy combinations with at least one loss.

- `forced_loss` counts how many original successes the best possible total requires losing. It does not identify cases that must be missed by every optimum.
- `cost` counts the gap between the unrestricted best total and the best total keeping the original set. It vanishes exactly when `forced_loss` vanishes.
- `avoidable_loss` counts the extra cases an exact planner could certify while still protecting all incumbents, beyond preserving rollout. Preserving rollout itself loses zero previous successes.

Each effect uses 10,000 crossed bootstrap samples with seed 721013. The independent computation resamples whole training seeds and whole systems, retains their Cartesian product and averages the selected budgets, both arms and all sixteen rows inside each draw. It uses integer sums of the sampled intersections and interpolates the two percentile endpoints explicitly. Every effect compares one population of systems and the original paired selector. The intervals are exploratory and conditional on the original fitting library.

## When several individually free cases conflict

We added this diagnostic after examining the aggregate counts. It is separate from the original analysis. A blocking group is a subset of incumbent successes that no single optimal tree can certify together. With incumbent set $I$ and a complete list of optimal success sets $O$, a group blocks exactly when it intersects $I\setminus O$ for every optimum. The [enumerator](conflicts.py) checks subsets of $I$ in increasing cardinality and supplies example groups and all optimal sets. The smallest group is measured in named cases. A minimum group can never need two members of the same full tie, since every policy succeeds or fails on both together.

In [conflicts.json](conflicts.json), `minimum_size_0` counts menu–policy combinations with no blocker and `minimum_size_1` counts those with at least one individually costly requirement. Larger minimum sizes mean every smaller subset is free to mandate. The `all_individually_free` counter includes only positive joint costs. `individual_bound_strict` also includes a positive joint cost exceeding a nonzero largest individual cost. Distinct policies on one menu and the repeated budgets are dependent. These are descriptive counts, without additional inferential claims.


Across 2,880 menus the root search found 7,969,681 distinct success sets, counting each menu separately. The largest single family contained 38,774 sets. For the original twelve paired selectors the following table counts menu–policy combinations across both arms and both budgets. Every row with a positive joint price has a minimum blocking group of some size.

| Diffraction sample | Combinations | Positive joint price | Every individual free despite positive price | Minimum group of 2 | 3 | 4 | 5 or more |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | 15,360 | 3,867 | 1,298 | 961 | 282 | 55 | 0 |
| Additional systems | 9,216 | 2,214 | 714 | 518 | 166 | 24 | 6 |

On the primary sample, full retention cost 5,963 successes in total relative to ordinary optimization. Of these, 1,723 came from combinations where every individual priority was free. At the optimum, the minimum number of previous successes to give up was 7,086. These are different quantities.

One four-purchase example from `repoptics-00032` illustrates why the distinction matters. On the left arm the selector `smol:139` resolved 12 rows. There are nine distinct ways to certify a maximum of 14 rows, counted by their success sets. **Every one of the 924 six-case subsets** of the original 12 can be included in such a maximum. No optimum includes cases 0 through 6 together. Keeping all 12 allows 13 successes. An optimum need lose just one previous success.

The `repoptics_smol_7` entry of [conflicts.json](conflicts.json) gives the columns, incumbent and every optimal set for this example. The [tests](test_audit.py) independently reconstruct all 18 displayed examples by direct tree enumeration. They check every smaller group by testing all subsets of the preceding size and verify both count objectives with the public proof checker.


To inspect this case using only the standard library and a checkout, run the following from the repository root.

~~~python
import json
from pathlib import Path

from probefork import Retention, Table, check_retention

data = json.loads(Path("tools/keepcheck/conflicts.json").read_text())
case = data["examples"]["repoptics_smol_7"]
t = Table(case["input_population"], tuple(case["columns"]))
for priority in ("keep", "total"):
    solver = Retention(t, case["incumbent"], first=priority)
    proof = solver.proof(case["budget"])
    assert check_retention(t, case["budget"], case["incumbent"], proof, first=priority)
    print(priority, proof["solved"], proof["kept"])
~~~

The expected output gives 13 solved and 12 retained for `keep`, then 14 solved and 11 retained for `total`. The receipt and decision map remain necessary to check which previous successes belonged to the specified model.
