# The cost of checking one rival

An instrument has a **detector** that is constant across the declared library and differs on one other implementation. If its answer rules out the rival, the controller still needs to diagnose the original circuit. Buying this test first can consume much of the budget. Can a policy safely leave it until the end?

## A last measurement suffices

Use the [fixed target](FRONTIER.md) of ordinary complete response classes plus a singleton rival $z$. Assume deterministic, binary, unit-cost measurements, a hard path budget $B\ge1$ and nonnegative weights on nominal rows. A certificate earns the weights of its class. An incomplete answer earns zero. Every certificate must be sound for the full support. Let

- $U$ be maximum nominal success before adding the rival,
- $X$ be maximum nominal success with the rival and detector present, and
- $Z$ be the same maximum with the additional requirement of certifying the rival.

**Claim.** Each augmented optimum admits a tree in which buying the detector, if needed at all, ends the experiment on both answers.

**Exchange.** Remove detector queries below a branch that already rules out $z$. Their outcomes are constant. Otherwise the detector's positive child certifies $z$ immediately, and its negative child applies a nominal decision tree. Move that tree above the detector. Follow its ordinary tests also when the rival is true. On disagreement with the rival, the nominal branch can finish as before. Only one path in this tree can remain compatible with $z$, because its responses are deterministic. At that leaf buy the detector. If there is no compatible leaf, the observations already isolate $z$. Every nominal certificate survives, $z$ remains certified, and no path exceeds the old budget. This exchange need not preserve expected measurement cost or the latency of detecting $z$.

The resulting [solver](defer.py) follows only the rival's path. At each ordinary test, a branch inconsistent with the rival becomes a nominal subproblem. Its value adds to the optimal continuation on the consistent branch. If every remaining nominal row has the same ordinary response word, the detector earns them all. If the last purchase arrives with several distinct words, the detector earns zero nominal rows and still certifies the rival. A final ordinary test cannot both certify the rival and resolve distinct remaining words. Maximization over earlier ordinary tests therefore suffices.

## Two sharp loss bounds

Let $w_1\ge w_2$ be the two heaviest ordinary response classes, padding by zero if necessary. Then

$$
0\le U-X\le w_1,\quad 0\le X-Z\le w_1,\quad 0\le U-Z\le w_1+w_2.
$$

Removing the rival can only help. To bound $U-X$, run an optimal nominal tree with the rival present. Only the leaf it reaches could lose a certificate. For either of the stronger guarantees start with a tree attaining $X$ or $U$ and trace the rival. If already isolated, stop. If a purchase remains at the leaf, append the detector. Otherwise replace the final ordinary split at that leaf's parent by the detector. At most two old successes at class level can be lost, one per child. From an $X$ tree in which the rival is unresolved, the rival's leaf contributed no success, so only its sibling can lose a class. This proves the bounds.

**Tight example.** Take all $2^B$ ordinary binary words of length $B$, each of weight $d$, one test per bit. Add a rival imitating the all-zero word with its own detector. For $N=d\,2^B$, one has $U=N$, $X=N-d$, $Z=N-2d$. Testing every ordinary bit loses just the all-zero class when the rival is included. Any tree certifying the rival must take the detector on the all-zero nominal path. At most $B-1$ ordinary purchases remain on that path, so at least two classes go unresolved. Testing $B-1$ bits first, then using the detector only on all-zero histories and the remaining bit on every other history, attains the bound.

Every **fixed** batch certifying the rival must take the detector everywhere, leaving each nominal word tied with at least one other class. It certifies zero nominal rows. The adaptive advantage here is conditional on covering the rival. Without that requirement the all-ordinary fixed batch already attains $X$.

Under a uniform prior over **classes**, including the rival, $X-Z\le1$ means there always exists an optimal tree that certifies the rival. A uniform prior over **rows** can instead put greater weight on multirow classes. In `add8u_0FP-pins-002` at budget three, $X=7$ and $Z=5$. The [critical prior](FRONTIER.md) is $2/(16+2)=1/9$. A uniform prior over the 17 rows puts the rival below it.

## Finite checks on the arithmetic modules

This analysis followed inspection of the detector frontiers. The table uses every arm and budget with an available detector. Entries give the mean fraction of 16 nominal rows certified **subject to detecting the rival**. A fixed batch may omit the detector when ordinary tests already separate the rival. Detector-first trees adapt only after checking the rival. The last column counts how many instances permit strictly higher nominal success with unrestricted timing than with a mandatory first check.

| Reading | Budget | Menus | Best fixed | Detector first | Adaptive optimum | Strict gain |
|---|---:|---:|---:|---:|---:|---:|
| Single pin | 3 | 255 | 23.53% | 25.02% | 42.75% | 248 |
| Single pin | 4 | 255 | 41.10% | 49.90% | 68.24% | 206 |
| Parity | 3 | 254 | 23.92% | 16.73% | 43.16% | 254 |
| Parity | 4 | 254 | 54.31% | 51.50% | 88.75% | 254 |

The rival matched a complete nominal word on 153 of the 255 pin menus and 36 of the 254 parity menus. In this subset the detector is indispensable at either budget. Over both budgets, relaxing the first-purchase requirement improved nominal coverage in 262/306 pin cases and 72/72 parity cases. Thus the improvement persists even where no ordinary test sequence could replace the detector.

The last-measurement solver attained the unrestricted $Z$ on all 1,018 menu-budget cases. The observed losses $X-Z$ were 0, 1 or 2 rows in 601, 379 and 38 cases respectively. This pooled count weights each available menu and budget once. The arms are paired, budgets reuse menus, and the four arithmetic designs come from one library. None of these counts estimates a rate on unseen circuits.

Run `python -BS -m tools.netlists defer` from the repository root. [Late paths](evidence/late.jsonl.gz) use index 7 for the detector. [Batch witnesses](evidence/detection_batches.jsonl.gz) include the best fixed coverage and a maximizing subset. The tests include the tight examples at all four budgets with 16 nominal rows.
