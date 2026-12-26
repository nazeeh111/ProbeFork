# How many fixed batches must disclose more?

The [local theorem](../batchcheck/THRESHOLD.md) bounds the number of bits needed **from one batch**. The worst-case total can grow with the entire number of such batches. Another issue appears when the task is to choose a policy. Every pair of instruments can admit a common optimum while all instruments together require more information.

Use $h\ge3$ purchases from $m$ binary tests, uniform distinct complete responses, and a reader that knows the instrument at the end. Before choosing a test the controller receives all labeled counts through $h-1$ readings. From each $h$-batch it also receives the counts of winners grouped by every $r$-subset, $0\le r\le h-2$. A winner is a name isolated by that batch. There is no cross-batch linking of individual names in these reports.

A local encoder may transmit a message computed from the common public reports and its own full batch count table. All these messages arrive before the first purchase, with simultaneous lengths fixed by the public reports or prefix-free local codes. Their costs are additional to the initial reports. In particular the location of a nonempty message cannot transmit information for free.

## Claims and scope

| Task and hypotheses | What can be required | Argument and checks |
| --- | --- | --- |
| Compute the scalar optimum with $r=0$ or $1$ | $\Theta_h(m^h)$ total local bits. The promise itself permits only two optimal counts. One central bit would suffice. | [Special pair](RECTANGLE.md) · [Checker](rectangle.py) · [Receipt](rectangle.json) |
| Compute it with any $r$ and a common zero setting for every pivotal change. Preserve all fixed diagnoses by name. | $\Omega_{h,r}(m^{h-r})$ local bits, including a quadratic lower bound at $r=h-2$ | [Block construction](PARITY.md) · [Checker](named.py) · [Receipt](named.json) |
| Keep one designated changed column and all fixed diagnoses by name. Find a common optimal policy including minimum cost. | A minimal incompatible family of $k=\Omega_{h,r}(m^{h-r-1})$ settings with sharp relative loss $1/k$. Every proper subfamily has a common optimum and every prescribed first choice has the same value and price across settings. | [Conflict](CONFLICT.md) · [Smaller example](SIMPLE.md) · [Checker](conflict.py) · [Receipt](conflict.json) |
| Bound the population while keeping all pivotal pairs based at one instrument | $\Omega_{h,r}(m^{h-r})$ bits with $O_h(m^h)$ names. This construction allows the named diagnoses to differ. | [Construction](PRODUCT.md) · [Checker](product.py) · [Receipt](product.json) |

In a pivotal pair just one test need change by name. In the first row different placements use different possible first instruments, whose initial reports all agree. In the second row all pivotal pairs start at one instrument, and which test changes can depend on the pair. In the third row every instrument in the family agrees on all but the same single test by name. The first row does not assume that higher-order profiles are public. Only the second and third rows require matching fixed diagnoses at every size. The stronger requirement of all higher-order profiles matching is separate.

The rates concern exact decisions. With $h$ fixed the number of certifications never exceeds $2^h$, so an asymptotically large message cost here need not indicate a large difference in *probability*. We do not claim the optimal total-message exponent for general $r\ge2$.

## A three-setting check

The [small example](SIMPLE.md) has three settings, twelve binary tests, 160 candidates per setting and a budget of three. Every setting achieves four identifications. The first two settings admit a common policy achieving both optima, as do the other two pairs. A single controller on all three settings can achieve at most **10 of 480** cases in total. A bit separating one setting from the other two restores the informed score of **12 of 480**. This example keeps the setting-specific terminal reader separate from the controller.

For working detectors try the [64-name circuit and grating](DEVICES.md). Only test 4 changes across the three settings. The common strategy identifies 10 of 192 cases. One answer about a prediction count raises that to 12. The [replay](devices.json) covers every response and includes complete certificate submissions.

For verification use Python 3.11 or later from the repository root.

~~~sh
python -BS -m tools.productcheck --public
python -BS -m tools.productcheck --all --public
~~~

The first command runs a small check from each family and compares the 160-name example with the packaged planner and decoder. The second reconstructs all the receipts and repeats this package comparison. The independent calculations use only the standard library. Omitting `--public` leaves the production package out of the check. The receipts are read only.

Each of the five mathematical checkers also has a `--check` command, for example `python -BS -m tools.productcheck.named --check`. Omit that switch to print a freshly computed JSON record without changing the tracked one.

## Coverage

* The two-group checker compares every placement with its switched versions. The 64 constructed instruments across three sizes exercise 47 individually pivotal batches. It checks the upper and lower counts by unrestricted recursion and tests the one-column alignment by switching an option.
* The disjoint-block checker compares each zero setting with all single-bit edits. Its four examples cover 36 pivotal fields. It checks every fixed named status through a binary-cube calculation. When an axis is omitted, two cells merge. The result is multiple if either cell already was multiple or both were occupied. The procedure folds axes in a fixed order and prunes a subtree only when no singleton remains. A separate direct comparison on 2,400 three-bit cases verifies the fold, including 1,792 cases with a real difference.
* The conflict checker includes both the quartet of tags from the general result and the simpler construction. It compares every prescribed first choice by success and cost and recomputes pooled optima on all 35 nonempty subfamilies across five examples. The [paired version](paired.py) checks the sharp relative loss on [two further families](paired.json), including all 38 nonempty subfamilies and the status of each named diagnosis across every fixed batch.
* The population checker solves 228 settings. The `dense` and `thin` records test the two variants of the polynomial-size argument. The `one` records check a simpler control with $t=h-r-1$ groups of options, a fixed context of $r+1$ bits, one tag per selector and no need for named agreement. In that control a selector takes one option from each group.

The finite counts are deterministic checks, independent of the number of learning seeds or natural systems. The proofs of the asymptotic bounds are mathematical arguments. No claim of machine-checked generality or external replication is made for them.
