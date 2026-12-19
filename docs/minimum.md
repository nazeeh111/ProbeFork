# The minimum number of tests for a value gap

**Proposition.** Let $k\ge 1$. On a uniform list of $N$ distinct binary response words with $m=k+2$ tests, the labeled $k$-test counts determine the optimum number of certified rows at budget $k+1$. They even determine the best completion value of every adaptive prefix through depth $k$ with no repeated test on a path, including each forced first action. The conclusion requires neither agreement of the larger cell-size multisets nor a common set of old columns.

**Proof.** Repetitions can be skipped. Completing each path to $k+1$ distinct measurements cannot lose a certified row. Freeze the first $k$ measurements of such a tree, allowing them to depend on past outcomes. A leaf of this prefix is a cylinder with size $s$ known from the labeled $k$-test counts. Exactly two unasked binary tests remain. The $s$ surviving words have distinct two-bit suffixes, so $s\le4$. With one purchase left, their optimum number certified is
$$
g(s)=\min\{s,4-s\}, \qquad s=0,1,2,3,4.
$$
In particular, any pair differs on at least one remaining bit. Any three of the four possible suffixes split one against two on either bit, and all four split two against two. The last choice is independent across prefix leaves. Thus the best completion of the prefix scores $\sum_\ell g(s_\ell)$. Maximizing this expression over the allowed prefixes proves the claim. Randomization cannot improve the maximum. $\square$

With at most $k+1$ tests the full menu can be bought. Together with either construction in [the hierarchy](hierarchy.md), this establishes **exactly $k+3$ tests** for a value gap at budget $k+1$ under the stated matching and refinement conditions, for every $k\ge2$. The ten-row construction gives the same minimum for a difference in whether adaptivity helps under matching fixed profiles.

The lower bound also applies to regret under the hierarchy's information restriction. Use the common labeled counts to plan a maximizing depth-$k$ prefix, breaking ties deterministically. Only at a two-row leaf can the choice of last test matter. There, the conditional single-test profiles at the realized history identify a separating test by its profile $[1,1]$. This attains the optimum on every compatible table. No hypothetical conditional laws are needed. In conjunction with the hierarchy's positive loss at $m=k+3$, the same test minimum holds for strictly positive regret under that restriction.

## Where the gap first appears

At $m=k+3$ a depth-$k$ leaf has three remaining bits. Now **only cells of size four or five** can change the best completion score of a common prefix. For $s=0,1,2,3$, the best possible counts remain $0,1,2,1$ since any nonconstant test splits three rows one against two. For $s\ge6$, no side of a split can hold more than four rows, so neither side can be a singleton. For $s=4,5$, a singleton split may or may not exist. Each such cell contributes a difference of at most one. Taking a maximizing prefix in the better arm and evaluating its best completion in the other arm bounds the absolute gap by $\min\{2^k,\lfloor N/4\rfloor\}$ rows.

On the 16-row seed, ask $d$ first, then $e$ on zero and $b$ on one. Direct enumeration yields the following final-purchase scores.

| Prefix | Rows | Remaining tests in order | Positive scores | Negative scores |
| --- | ---: | --- | --- | --- |
| $d=0,e=0$ | 5 | $a,b,c$ | 0,1,0 | 0,0,0 |
| $d=0,e=1$ | 5 | $a,b,c$ | 0,0,1 | 0,0,1 |
| $d=1,b=0$ | 2 | $a,c,e$ | 2,2,0 | 2,2,2 |
| $d=1,b=1$ | 4 | $a,c,e$ | 0,0,1 | 0,0,0 |

Thus the prefix wins five versus three after optimal completion. The negative arm can attain four by changing its first test. On the ten-row seed, asking $e$ then $c$ on zero and $a$ on one leaves cells of size $2,4,2,2$. Only $e=0,c=1$ changes the optimum, since $b$ isolates one of its four rows only in the positive arm. This gives seven versus six.

## Why a final conditional law can matter

The proposition compares optimal values. It does not imply that an optimal tree with only transcript feedback works for every compatible table. Here is an optional sharp example.

For $y\in\{0,1\}^k$, let $p(y)$ be its parity. Arm $a\in\{0,1\}$ has the two rows
$$
(0,1,y),\quad (b,b,y),\qquad b=p(y)\oplus a.
$$
Use the last bit of $y$ as the upgraded probe. To align rows between arms, index the first kind by $y$ and the second by $(b,y_1,\ldots,y_{k-1})$. Then all old responses are common, and the first kind has old duplicates split by the upgrade. The complete rows are distinct. Flipping the last bit of $y$ maps one full support onto the other, preserving each indexed profile. On the second kind, any subset omitting a bit of $y$ has the same labeled law in either arm, since parity remains fair given the observed bits of $y$. The only subset of size at most $k$ containing every bit of $y$ records $y$ alone and also has equal law.

Knowing the arm, ask all $k$ bits of $y$, then one of the first two probes separating $(0,1)$ from $(b,b)$. This certifies every row. A fixed subset of size $k+1$ always certifies exactly half. Omitting a bit of $y$ merges the first kind into pairs. Omitting either of the first two tests merges the two kinds on half of the words $y$.

Under transcript feedback alone, every common tree completed to depth $k+1$ certifies exactly half the rows averaged over the two arms. To see this, its leaves pair the vertices of the complete binary cube into edges. A collision is an edge whose endpoints are both present in an arm. Summed over both arms, the collision count on each edge equals the number of its endpoints of the first kind. For an edge varying a bit of $y$, the first kind contributes two collisions when present, and diagonal endpoints have opposite parities so never collide. For an edge varying one of the first two tests, the diagonal endpoint appears in exactly one arm and the other endpoint is either common or absent. Thus there are $2^k$ collisions in total. Each loses two rows and each arm contains $2^{k+1}$ rows. The resulting mean regret $1/2$ is sharp, since following a tree optimized for either one of two equiprobable arms always limits mean regret to at most $1/2$ when one chooses the arm with the larger oracle value. A final one-test conditional law removes this regret completely.

## Reproduction

From the ProbeFork root run

```sh
python3 -B -m tools.check_minimum
```

The script compares a direct decision-tree recursion to the prefix formula on every nonempty four-bit support, groups forced-root vectors by their labeled two-test counts, checks the optional example and recomputes both repository witnesses for orders two through five. These finite checks support the examples. The all-order minimum follows from the proof and the hierarchy construction.
