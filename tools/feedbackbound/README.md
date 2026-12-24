# What a hidden instrument can disclose

Two response tables are public. A fair bit chooses the instrument setting, then one of the $N$ names in that table is drawn uniformly. Each chosen test reveals one binary reading. At the stop, a trusted reader knows the setting and decides whether the actual readings certify the target. There is no earlier success flag. All unused tests remain legal.

The [Lean model](FeedbackValue.lean) compares four kinds of information. Each value is the best number of successes pooled over $2N$ equally likely setting–name pairs.

| Symbol | Information available before each decision |
| --- | --- |
| $R$ | Raw readings, chosen tests and memory |
| $M$ | The same, plus which unused tests have both outcomes possible in the actual setting |
| $C$ | The same, plus both conditional answer counts for every unused test |
| $A$ | The setting is known before the first purchase |

`Allowed` describes two deterministic test trees. At a history where the agent has yet to learn the setting, the trees must agree on the current action unless their displays now differ. After a difference, the controller can remember which setting is active and follow different legal subtrees. When a raw reading is impossible on one side, its empty branch contributes zero, so using a common tree costs nothing there. `raw_iff` identifies raw policies with single legal trees, `attained` and `Allowed.le_value` prove the recursion exactly optimizes singleton certification, and `ordered` gives $R\le M\le C\le A$.

## Any measurement budget

A fixed batch matches **by name** if it isolates exactly the same named cases under both settings. Assume this for every batch and let $F$ count the names whose reading changes in a single replaced column. If the separate settings have optima $a,b$, then $A=a+b$ and [`one_column`](FeedbackBound.lean) proves

$$
A+|a-b|\ \le\ R+F.
$$

Deploy either optimal policy on both settings. Each unchanged name follows the same path and retains every fixed certificate. Comparing the two replays charges the advantage of disclosure and the absolute gap together. [`coupling`](FeedbackBound.lean) permits several changed columns when $F$ counts the union of affected names. A gain of half the population requires all names to change, full certification on both settings and raw score $N$.

Dropping the named agreement gives $2F$ in place of $F$ by [`without_names`](FeedbackUnnamed.lean). Moving a name can lose a singleton at its previous leaf and spoil another at its new leaf. The second family below attains the factor two.

## The first unmatched deadline

Let the tables agree on all **labeled** reading counts for batches of size at most $k$. At budgets through $k$, [`no_early_gain`](FeedbackBound.lean) proves $R=A$ for singleton credit. With $k+1$ purchases, [`tradeoff`](FeedbackTradeoff.lean) proves two simultaneous bounds

$$
4C\le R+3M+N,\qquad 2C\le R+M+2\cdot 2^k .
$$

No named agreement, single replacement or equality of higher-order batch profiles is required. Before the final decision every forecast is already determined by the purchased readings. In the last cell of a common prefix, both settings have the same number of survivors. Up to three survivors a mask is as good as full information. At four or more, one last measurement can certify at most one name on either side. Summing the two resulting local bounds controls the loss by both population and number of available histories.

The following seeds are checked by kernel reduction. Each mask's low bit is row zero. The distinguished test appears first in Lean. For $k=d+1$, substitute the detector XOR the parity of $d$ fresh position bits and expose the position bits as extra tests. Multiply $N$, $F$ and the four scores by $2^d$.

| Seed | Detector A, B | Ordinary masks | Width | $N$ | $F$ | $R,M,C,A$ |
| --- | --- | --- | --- | ---: | ---: | --- |
| Routing | 12, 3 | 2, 8 | $k+2$ | 4 | 4 | 4, 8, 8, 8 |
| Without named agreement | 12, 6 | 2, 8 | $k+2$ | 4 | 2 | 4, 8, 8, 8 |
| Balance | 240, 15 | 97, 22, 170 | $k+3$ | 8 | 8 | 2, 2, 4, 4 |

[`value_lift`](FeedbackLift.lean) treats every interleaving of the measurements. [`Family.step`](FeedbackFamily.lean) propagates the widths, counts, shared ordinary tests, distinct complete words, low-order laws and all batch profiles. [`sharp`, `sharp_without_names` and `mask_gap`](FeedbackSharp.lean) give the three families at every $k\ge 1$. Both named families attain both inequalities, verified in [`Controls.endpoints`](FeedbackChecks.lean).

## Crediting an entire indistinguishable class

If two names have identical complete responses, an experiment cannot distinguish them. [`Classes.earn`](FeedbackClasses.lean) gives full credit for a surviving cell precisely when every complete word in it is the same. Since the cell was formed by actual measurements, it then contains every name with that word. For the Python interface use `FeedbackOracle(left, right, classes=True)`.

Let $W$ bound the largest class **on either one setting**. Thus the smaller of the two maximum class sizes suffices. With the same labeled matching assumption through order $k$, [`Classes.weighted`](FeedbackClasses.lean) proves

$$
(W+3)C\le WR+3M+WN,\qquad 2C\le R+M+2W\cdot 2^k .
$$

[`Controls.class_deadline`](FeedbackChecks.lean) supplies existence of the three optima, their ordering and both inequalities in terms of successive gains. The proof constructs comparison policies for every allowed count policy. If the masks differ, the mask already distinguishes the settings. Otherwise copy the other setting's splitting test onto the size-bounded setting. A redundant purchase on the other setting can instead be replaced by the bounded setting's choice.

To see the key local estimate, let a preferred test $q$ outscore the copied splitter $r$ by $d>0$ in a cell of size $n$. One pure child $P$ of $q$ lies entirely in a child $X$ of $r$. If $X$ were pure, then $r$ would earn at least $|P|$. If both children of $q$ were pure, the opposite child $S$ of $r$ would be pure too and $r$ would earn all $n$. Hence $X$ is impure and contains a point outside $P$. The other child of $q$ therefore contains that point and all of $S$, so it is impure. This gives $d\le |P|\le W$. If $r$ earns zero, $S$ has at least two names. Otherwise $r$ earns at least one. Either way $d+3\le n$, and $(W+3)d\le Wn$. See [`final_gap` and `final_bound`](FeedbackClassCell.lean).

### Integer refinement

The [`charged` theorem](FeedbackClasses.lean) gives one integer $z$ with

$$
0\le z\le 2^k,\quad C\le M+Wz,\quad
C+3z\le R+N,\quad C+Wz\le R+2W\cdot2^k .
$$

The proof counts final histories where the two masks agree and copying the other arm's splitter loses credit on the bounded setting. Each such history loses at most $W$, with at least three names in excess of the loss. Each remaining history costs at most $2W$ on that setting and uses no charge. At earlier stops all three comparison policies may stop. For $W>0$ the smallest possible choice $z=\lceil(C-M)/W\rceil$ therefore satisfies both upper bounds.

[`Controls.rounding`](FeedbackChecks.lean) verifies two examples where the linear inequalities alone miss an obstruction. Write $X=M-R$ and $Y=C-M$. At $k=0$ the tuple $(W,N,X,Y)=(2,4,1,1)$ passes both linear bounds, but $X+Y+3z>N$. The tuple $(3,8,4,1)$ also passes both linear bounds, but $X+Y+Wz>2W$. These are excluded integer combinations, without any claim of a physical realization.

At $k=0$ this stronger choice of $W$ can be tight with unequal maximum class sizes. Take the following multisets of three-bit words for any positive integer $W$.

| Setting | Repeated word | Other words |
| --- | --- | --- |
| A | $W+1$ copies of 000 | 100, 111 |
| B | $W$ copies of 000 | 011, 110, 111 |

All tests split on both sides. The first test certifies $W+1$ names on A and zero on B. The second certifies one on A and $W$ on B. The third cannot improve those totals. Thus $R=M=W+1$ and $C=2W+1$ with $N=W+3$. The two weighted inequalities are equalities. This example is checked numerically for five multiplicities in the Python controls.

### Exact width and population

[The finite threshold](DENSITY.md) characterizes every width and population attaining $C-M=W2^k$. For each $k\ge1$ the examples need only one changed column. That construction and the width argument are separate from the Lean proof.

## Reproduce

Use the project's [Lean 4.36.0 pin](../../formal/lean-toolchain), including `leanexport`, `leanchecker` and `lean4lean`, a POSIX shell, `awk` and Python 3.11 or newer. The script checks a local release under `work/lean/` first and otherwise uses the compiler on `PATH`. Run from the repository root.

```sh
sh tools/feedbackbound/check.sh
```

The [script](check.sh) compiles ten modules in this directory, including the acceptance module. It first rebuilds twelve dependencies from [the core proofs](../../formal/README.md) and two from [the named bounds](../namedbound/README.md). There are 24 compiled project modules in the clean replay. Lean’s `Init` is the only external library. The script creates a fresh directory under `work/feedback-lean/`, builds all dependencies with warnings treated as errors, and runs [the acceptance module](FeedbackChecks.lean). Its 67 requested roots are checked against [the recorded transitive axiom report](axioms.txt). [The audit](audit.py) also reads the exported declaration inventory, checks that every requested theorem is present and requires exactly `propext`, `Classical.choice` and `Quot.sound` as the union of axioms. It rejects four damaged copies of the report. The default Lean kernel and Lean4Lean replay the exported proof terms. [Four nearby false statements](Rejected.lean.in) must fail by computation, with no other errors.

The [clean replay receipt](receipt.txt) records 1,580 exported theorems, default kernel acceptance and 2,731 declarations checked by Lean4Lean. It preserves the script output except for the temporary directory line. The counts differ because the kernels replay definitions as well as theorems.

The [Python controls](controls.py) can also be run separately.

```sh
python3 -BS -m tools.feedbackbound.controls
```

These translate the three seeds at orders 1 through 4, compare the named families with the public unguarded instruments at orders 3 and 4, check all fixed batches and recompute all four scores. The repeated-word checks exercise ten asymmetric instances and twenty instances from [`alias_pair`](../../probefork/blind.py). Python checks are implementation comparisons. The Lean results concern the primary success objective. They leave cost tie-breaking, noisy signals, guarded constructions, the all-order repeated-word witness and any empirical performance claims to separate arguments or checks.

### Direct comparison at one purchase

[`census.py`](census.py) lists every multiset of $N$ words on three labeled binary tests, allowing repetitions and constant tests. For each ordered pair it computes $R$ by comparing the three common actions, and $A$ by optimizing on each side separately. A different display reveals the setting and permits $A$. Otherwise the display permits just $R$. At this one-purchase horizon a test always weakly improves on immediate submission. This enumeration works directly on complete words. It compares one representative of every distinct tuple of two class caps and four scores against `FeedbackOracle`.

| Names per setting | Ordered pairs | $C>M$ | $C-M$ not divisible by $W$ | $C>M$ with unequal caps | Tuples replayed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 108,900 | 5,760 | 2,688 | 2,304 | 73 |
| 5 | 627,264 | 67,680 | 53,040 | 28,224 | 160 |

Here $W$ is the smaller maximum class size. All ordered pairs satisfy both rounded inequalities. The table counts multisets with labeled columns and bit polarities. It makes no frequency claim about deployed instruments.
