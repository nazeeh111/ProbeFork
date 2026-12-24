# One bit of shared context

[Try this on the 38 masks](../../demo/starts.html#context) · [Check the numbers](checked.json) · [Read the proof](../../paper/incidence.tex)

The two best openings are detector 4 on A and detector 6 on B. A rule that ranks each test separately using the local information below can certify at most **six** cases across the two equally sized instruments. Sharing a single bit across scores suffices for **seven**. This bit comes from the public prediction matrix and costs no measurement. The rules in this directory are explicit constructions for this family. They have no fitted parameters.

## The information available for scoring one test

For a proposed detector, separate the live masks into outcomes. For every survivor in one outcome, visit all detectors. Count how many live masks would give that survivor's answer and how many in the proposed outcome would do so. Sort these pairs within each survivor, then sort the records across survivors. The records omit the names of the masks and the links back to detector identities. The rule can also use every indexed one- and two-detector reading frequency, the observed history and the earlier sets of records.

All these data for detector 4 stay fixed across A and B. The same holds for 6. A rule assigning one priority to each test from its own records and the common information must preserve the relative order of 4 and 6, with a common tie rule. Other tests might outrank one or both.

| Best possible total with a prescribed first test | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2 | 2 | 2 | 2 | **3** | 2 | 2 |
| B | 2 | 2 | 2 | 2 | 3 | 2 | **4** |

If 4 ranks above 6, B scores at most three. If 6 ranks above 4, A scores at most two. The sum is at most six either way, even with ideal later choices. Our local rule attains three on each.

## Where the extra bit comes from

Write $H_c$ for the number of tokens with within-outcome count $c$ in one survivor's record. There is a unique outcome of size 21 in which some $H_{18}$ is positive. Sum $H_{10}H_{14}$ over its 21 records. The answer is 13 on A and 12 on B. Broadcast whether it is below 13.

- With a false or absent bit, open with the unique detector whose smaller side has size 10.
- With a true bit, choose the detector whose smaller side has size 18 and contains a positive $H_{15}$.
- With two readings left, add the values of the two sides. A side with at most two survivors contributes its size. A larger side contributes one precisely when some $H_1$ is positive there. This is the best possible remaining count on distinct words.
- On the final purchase maximize the number of singleton sides.

This works for the two instruments, column reorderings, row relabelings and independent flips of detector polarity. The [learned architecture](../../experiments/incidence/policy.py) uses the unmarked counts and their first two moments, so this limitation also applies to that kind of score function. Its fitted models use a 16-row vocabulary. No learned score on the 38-row problem is inferred.

## Verify

~~~sh
python -BS -m tools.incidencescope
python -BS -m demo.starts
~~~

The first program checks all 5,040 priority orders and both score rules, a 48-menu relabeling test, and three forward realizations of the 38-row seed. With the extra marginal count the records change at tests 0, 1, 2, 3 and 5. With only the within-outcome count the changes are confined to 3 and 5.

The controls include all 90 partial share assignments at matching orders 2 through 5. At order $k$ the parity construction has $38\cdot2^{k-2}$ rows and budget $k+1$. Any unpurchased share is balanced while two or more remain. The rule buys such shares until three purchases remain, then uses the procedure above. At order five the total increases from 48 to 56 out of 608 cases. The [article](../../paper/incidence.tex) proves the optimum for this information restriction at all orders, including policies which do not buy the shares first.

The counts sum two deployments of one rule. The physical menus are public. This experiment is distinct from [learning the unknown instrument](../../docs/calibration.md), which places a limit on what the controller can observe about the instrument itself.
