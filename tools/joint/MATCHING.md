# Identical fixed batches can hide a nearly maximal reward conflict

**Constructed diagnostic.** This result was developed after inspecting a repeated failure in the joint study. It concerns an optimal experimenter with a fixed fallible reporter. It does not assert that the trained experimenter found these strategies. [Executable proof checks](profiles.py) and [device descriptions, trees and trajectories](evidence/conflict/profiles.json) are included.

## Statement

The hidden mechanism is uniform among $N$ candidate rows. A policy buys exactly $b=m-1$ distinct tests and submits one full report. Its frozen reporter gets the surviving set right, identifies singletons and supplies a separator whenever the evidence remains open. It fails on every conclusive tie. The count checkpoint at seed 101 satisfies this condition for all noiseless histories of one through four measurements by [exact coefficient checks](CONFLICT.md). For larger budgets this behavior is a premise about a reader.

Write $S$ for the number of rows the observations resolve with perfect reporting, $P$ for the number of verified resolutions, $I$ for invalid reports, and $R=P-I$ for the total reward. For this reader $S=P+I$. Divide by $N$ for probabilities and mean reward.

For any $k\ge2$, $1\le p<k$, set $r=2^p$, $M=2^k$. Choose an integer $d\ge2$. There are two menus A and B with $m=k+r+1$ tests and $N=M(d+r+1)$ rows. They differ in a single detector. Both strictly refine the common base and induce the same full equivalence classes. The following quantities agree.

1. Every labeled joint law through order $k$, even stratified by the full class size.
2. For **every indexed fixed batch** of any width, the multiset of posterior cells described by the sizes of the complete equivalence classes in each cell. This implies equality of every batch profile and the same signed returns for every feasible fixed batch.
3. The ideal adaptive optimum $S=N$ and the largest possible number of actual certificates $P=M(r+1)$. Both objectives are attained by one common decision rule.

Only A gains signed reward from adapting. Its gain over the best fixed batch, also its advantage over B, is
$$
\frac{R^*_A-R^*_B}{N}=\frac{(d-1)(1-1/r)}{d+r+1}.
$$
On A **every** signed-optimal adaptive tree makes fewer successful reports than a signed-optimal fixed batch. The drop in available evidence, also the difference in available resolution between signed optimizers on B and A, is
$$
\frac{S_B^{R}-S_A^{R}}{N}=\frac{(d+1)(1-1/r)}{d+r+1}.
$$
Both ratios tend to one with $k=p+1$, $d=r^2$ and $p\to\infty$. This limit is sharp. Availability lies in $[0,1]$ after normalization. A particular hidden row yields either $0$ or $+1$ if it is a singleton and either $0$ or $-1$ otherwise. Its possible reward difference is at most one. The limit uses increasingly large equivalence classes. The loss in actual positive certificates is only $M(1-1/r)$ rows, a vanishing fraction in this limit.

## Construction

Use $k$ bits for an address $y$, $r$ binary measurements for a context $C\subseteq\{1,\ldots,r\}$, and the last detector $g$. Let $j$ be the unique index in $1,\ldots,r$ for which the lowest $p$ address bits are the reflected Gray code $G(j-1)$. Each fixed setting of the other $k-p$ address bits is a group containing one address of each index $j$. Let $\pi(y)$ be the parity of all $k$ address bits.

At each address put one class of $d$ rows at the empty context. These are the only nonsingleton classes in the full menu. The last detector gives $\pi(y)$ there in A and its complement in B. Add one singleton row for each entry below. For these rows the last detector is common to A and B.

| Value of $g$ | Singleton contexts at the address of index $j$ |
|---|---|
| $\pi(y)$ | $\{j\}$ and all pairs $\{i,j\}$ with $i<j$ |
| $1-\pi(y)$ for $j<r$ | All pairs $\{j,i\}$ with $j<i$ |
| $1-\pi(y)$ for $j=r$ | All singletons $\{i\}$, including $\{r\}$ |

Here a singleton **row** means a member of a class of size one. A singleton **context** means that one context bit is set. The all-zero context occurs only in the large class.

There are $r+1$ singleton rows per address on average. The base has one additional tie per group at index $r$, context $\{r\}$. Either detector resolves it. A control returning the XOR of the lowest and highest address bits is constant within every base class. It has the same balanced marginal as each detector because a high address bit is free and can be toggled. No initial test is constant or duplicates another up to polarity.

## Proof of profile agreement

Only the large classes change their detector reading. A batch omitting the detector or any address bit has equal labeled class counts in every cell. If an address bit is omitted, pairing addresses across that bit balances the two parities on the large classes, all of which have empty context.

It remains to consider a batch containing all address bits and $g$. Write $U$ for the set of *unmeasured* context coordinates, $t=|U|$. Only cells with zero on every measured context bit can contain a large class. For an address of index $j$, count the eligible singleton rows on its two detector values. The number on the parity value is
$$
a_j=\mathbf1_{j\in U}\big(1+|\{i\in U:i<j\}|\big).
$$
The number on the opposite value is
$$
c_j=\mathbf1_{j\in U}|\{i\in U:j<i\}|\quad(j<r),\qquad c_r=t.
$$
Each list of $r$ integers has the same multiset, $1,\ldots,t$ and $r-t$ zeros. The first gives ascending ranks in $U$. The second gives descending ranks starting at zero, with the terminal zero at index $r$ replaced by $t$. A places one class of size $d$ alongside the $a_j$ singletons, B alongside the $c_j$ singletons. Thus the multiset of lists of class sizes agrees, including the remaining cells containing only singleton rows. Empty cells can be deleted. This proves the second property.

## Full resolution and fixed maxima

To resolve every class with $b$ tests, omit $g$ whenever that leaves no tie. This can be done adaptively. Read all address bits except the lowest. Unless the two possible indices are $r-1,r$, use all ordinary coordinates. For the exceptional pair of indices test context $r-1$. If it is zero, test context $r$ too. The pattern $(0,1)$ forces index $r$, since at index $r-1$ the only context containing $r$ also contains $r-1$. In that case skip the lowest address bit and read everything else, including $g$. In every other case the original tie is impossible, so finish the ordinary coordinates. This resolves all $N$ rows with an ideal interpreter and all $M(r+1)$ singleton rows with the fixed reader.

Omitting $g$ nonadaptively leaves a pair of singleton rows per group unresolved. Omitting one high address bit does the same on average, because the two detector values at the original tie match across the paired groups. Omitting a low address bit produces at least one such pair per group. Indeed two indices $i<j$ separated by that address bit both include context $\{i,j\}$, with opposite orientations and opposite address parities, hence the same detector answer. Omitting any context coordinate merges a large class with a singleton in every group. Therefore the maximum fixed availability is $N-2M/r$ and at least one singleton per group must be sacrificed by any fixed rule.

## Why signed reward changes the preferred tests

Each reached full-budget leaf can contain at most two distinct complete signatures, since one bit is unmeasured. A large class can share its leaf only with a singleton row at the same address, one context bit away, with the same $g$. Changing one address bit would change the parity on the large classes. Thus every address in A can leave its large class unresolved. In B only index $r$ in each group can.

Let $h$ count large classes left unresolved and $\ell$ count leaves merging two singleton rows. Then
$$
P=M(r+1)-h-2\ell,\quad
I=d(M-h),\quad
S=N-(d+1)h-2\ell.
$$
For invalid-report penalty $\lambda>0$,
$$
P-\lambda I=M(r+1-\lambda d)+(\lambda d-1)h-2\ell.
$$
The following strategies attain the largest possible $h$ with $\ell=0$.

* In A read the address and then every remaining test except context bit $j$. Among the rows with $g=\pi(y)$ the large class and the row with context $\{j\}$ agree. The remaining pairs $\{i,j\}$ retain distinct nonzero bits $i$. The opposite orientation has either pairs sharing $j$ or all singleton contexts. No two of its rows merge. This gives $h=M$.
* In B omit context bit $r$ throughout. Only the large class at index $r$ merges with a singleton. No two singleton rows of the same orientation differ only on the last context bit, since a pair extending the singleton $\{j\}$ adds a smaller index. Thus $h=M/r$. This rule is fixed, and achieves the same counts on A by profile agreement.

Consequently for $\lambda>1/d$ these are the required counts for every maximizing tree. This includes the actual penalty one. For $\lambda<1/d$ every optimizer resolves every class. At equality both extremes are possible. Randomizing over deterministic trees does not improve these maxima. These fixed-batch comparisons use exactly $b$ purchases. The adaptive result has the following stronger form.

## Requiring every purchase to split the survivors

The adaptive optima above also hold under a stronger rule. Stop as soon as the evidence is conclusive. Otherwise purchase an informative test while any budget remains. Each such tree can be padded after resolution to be a full-budget tree with the same score, because the reader's behavior then depends only on class size. Thus its optimum cannot exceed the preceding bound. For full availability, simulate any constant queries in the full-resolution strategy without spending budget. That strategy resolves all classes, so it is permitted to stop early.

For the signed optimum in B, read $y$. At $j<r$ read context bits in increasing order until resolved. At $j=r$ first read $g$, then the first $r-1$ context bits. In that case the orientation opposite to parity contains the large class and one row for every one-bit context. Only $\{r\}$ remains paired with the large class. The other orientation contains $\{r\}$ and the pairs $\{i,r\}$, all separable. Each purchase splits while the evidence is open.

In A, the difficulty is the order of the queries. The following construction leaves an address bit unmeasured until late in the experiment. It arranges that the other possible address supplies a missing alternative explanation. This is the reason for the Gray code.

1. Read the $k-p$ high address bits and $g$. This determines which parity of the remaining $p$ address bits is required **if** a large class is present. On the reflected Gray code $G(i)=i\mathbin{\oplus}\lfloor i/2\rfloor$, the parity is exactly the lowest binary bit of $i$. Write $i=j-1$.
2. Read $p-1$ low address bits adaptively, leaving two consecutive indices in cyclic order. To do so, start with the implied lowest binary bit of $i$. While the current binary bit is zero and there is a higher position, read the Gray bit at that position to recover the next binary bit. At the first one, or the highest position if reached, keep this Gray bit unmeasured and read all other bits. Denote the unmeasured position by $q$. Exactly one completion has the required parity. If its index starts at $i>0$, $q$ is the position of the least significant one in $i$. Otherwise $q=p-1$. Flipping this one Gray bit changes $G(i)$ to $G(i-1)$ with subtraction modulo $r$. Every partially queried address has rows of both orientations, so these purchases split.
3. The address of index $j$ contributes its large class and its parity-aligned singleton rows. The other possible address, of predecessor index $j-1$ or $r$ on wrap-around, contributes only rows of opposite orientation. Read all context bits $t>j$. Each positive answer isolates one predecessor row. For $j>1$ these are the pairs $\{j-1,t\}$. For $j=1$ they are the one-bit contexts $\{t\}$.
4. If all those answers are negative, just one predecessor row survives, at $\{j-1,j\}$ or $\{1\}$, respectively. Read bit $q$ to separate it. At the address of index $j$ read every context $t<j$. Each one isolates $\{t,j\}$. The leaf containing the large class also contains the singleton with context $\{j\}$. No other class is left open.

This achieves the same $h=M,\ell=0$ as before with every query informative. The result does require that an unresolved agent must continue experimenting when it has budget. Permitting voluntary early unresolved submissions can change the incentive. The original training study uses the stated fixed number of purchases.

## What changes when unresolved agents may stop early?

The **difference between arms disappears** with voluntary early stopping. The conflict between signed reward and final available evidence persists. In either arm read the $r$ context bits first. On the empty context all $M$ large classes remain possible. Stop and supply a separator. For any other context except $\{r\}$, read the $k$ address bits. For $\{r\}$ the index is already known to be $r$, so buy only the high address bits and $g$. Every singleton row is identified in budget. Any constant purchase can be skipped by supplying its forced value to the policy internally.

This yields $P=S=M(r+1)$ and $I=0$. No policy can obtain more verified certificates because the reader always fails on conclusive ties. Consequently **every** optimum for $P-\lambda I$ with $\lambda>0$ has these counts. It forgoes a fraction $d/(d+r+1)$ of all available resolutions, which tends to one in the same limit. The finite checks enumerate the voluntary-stopping triples independently. Stopping before any measurement also cannot improve a positive maximum.

## Checks and interpretation

The finite checks at $k=2$, $r=2$, $d=2,3$ have five tests and budget four. The learned reader qualifies directly. The complete sets of attainable triples are recorded for both arms. The verifier checks every fixed subset through budget four. The proof of the two adaptive optima uses explicit trees, two independent recursions and exhaustive attainable triples. An independent recursion on distinct words checks the stronger mandatory-splitting rule. Separate Icarus Verilog and diffraction implementations check executable versions of the same matched devices. Spare optical sensors used to distinguish physical shapes at construction time are excluded from both menus. Two wider tests check the profile formulas, neighborhoods and adaptive policies under the stated hypothetical reporter behavior.

| $N$ | Maximum signed total A / B | Available at that optimum A / B | Certificates at that optimum A / B |
|---:|---:|---:|---:|
| 20 | 8 / 6 | 8 / 14 | 8 / 10 |
| 24 | 8 / 4 | 8 / 16 | 8 / 10 |

The trained actor's own signed totals are zero on each 20-row menu and −4 on each 24-row menu. Its experiment choices miss the optimum. These are constructed examples, with no implication of deliberate concealment. If reporting is perfect, the three measures agree and the incentive conflict disappears.
