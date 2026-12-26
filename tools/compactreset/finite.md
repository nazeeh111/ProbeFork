# A polynomial test count for the exact finite optimum

[Reset model](../../docs/retest.md) · [Packing program](../resetlp/README.md) · [Finite checks](finite.py) · [Asymptotically optimal width](README.md)

The [original proof](../../article/reset-proof.tex) uses a distinct test at every internal vertex to attain the exact optimal ratio $R_b$. Can different vertices safely share a measurement? We show that at most $2^{40}(D+1)^5+3$ ordinary tests suffice for $D=b-2\ge1$. This existence bound has a large constant and the construction still uses a large population. Neither the exponent nor the constant is claimed to be optimal.

A terminal parent is a node at depth $d-1$ in an ordinary tree of depth $d$. Buying the tests on a path through that parent includes the parent's own test. We need to preserve the smallest possible number of purchases that can cover any given number of terminal parents. We also need each rival specimen to remain a rival after the labels change. The two checks have different roles.

## Counting paths

Write $n=D+1$, $H=\lceil\log_2 n\rceil$, $Q=2^{40}n^2$. In each depth-$d$ tree, for $1\le d\le D$, give each internal vertex a test label consisting of its tree ID, level, most recent $H$ branch bits (the whole history if shorter), and an independent uniform color in $[Q]$. At a given level at most $2^H<2n$ suffixes occur before coloring. Summing over $D(D+1)/2<n^2/2$ levels and adding the two auxiliary bits and one neutral indicator gives the claimed bound.

It suffices that any $2\le r\le n$ distinct root-to-terminal-parent paths in one tree collectively use at least $d+E(r)$ labels, where $E(r)=2(r-1)-\operatorname{popcount}(r-1)$. A single path uses $d$ labels. Any greater collection contains $n$ paths and thus exceeds the budget since $E(n)\ge D$.

Start their induced binary trie at its first branching vertex, and denote by $L$ the common distance from that vertex to the terminal parents. Write
$$
 a_i=\#\text{ vertices at trie level }i,\quad b_i=\lceil r/2^{L-i}\rceil,
 \quad p_i=a_i-b_i\ge0,\quad w=\sum_{i=0}^L p_i,\quad T=\sum_i a_i.
$$
Then $a_0=b_0=1$, $a_L=b_L=r$, and $T=L+1+E(r)+w$. Including the earlier common prefix gives $d+E(r)+w$ vertices. Each prefix label is unique by its level. A violating trie therefore contains at least $w+1$ vertices repeating an earlier label in a fixed listing. No collision can occur for $L\le H$. Otherwise let $t=L-H>0$. The first $t$ levels after the root have $a_i\ge2,b_i=1$, so $w\ge t$.

The bad events below depend on independent vertex colors. Connect any two events, including those of different types, when they use a common vertex variable.

## Nearby terminal parents, $1\le t\le H/2$

For each possible branching root, forbid $t+1$ or more repetitions in its entire height-$L$ subtree down to terminal parents. This excludes all offending path sets branching there. On level $i>H$, each vertex has fewer than $2^{i-H}$ earlier candidates with the same suffix. The number of candidate pairs is at most
$\sum_{i=H+1}^L 2^i 2^{i-H}< 2^{H+2t+1}$.
Prescribe $t+1$ distinct later endpoints, each with an earlier partner. Their required equalities have probability $Q^{-t-1}$ by sequential exposure, even when partners repeat. Union bounding yields probability at most
$$
 (2^{H+2t+1}/Q)^{t+1}
 \le (2^{-37}2^{2t-H})^{t+1}
 \le 2^{-33t-37} n^{-2}.
$$
Here $H\ge2t$, so $(t+1)(H-2t)\ge2H-4t$. Give the event weight $z_t=2^{-10t}/n^2$. Each vertex belongs to at most one such subtree for each $t$, since its tree is fixed and the root depth is determined. Each event involves fewer than $2^{L+1}\le 2(2n)^{3/2}<8n^2$ variables.

## More distant terminal parents, $t>H/2$

For each trie forbid its own packing violation. Here $w\ge t>H/2$, $L\le3w$, $T\le\min(n^2,4w+2n)$. The number of unary nodes on level $i<L$ is $u_i=2a_i-a_{i+1}$. Its sum $U=T-2r+1=w+L-\operatorname{popcount}(r-1)$ is at most $4w$.

For given level sizes, specify unary positions and directions. This gives at most
$$
 \prod_{i<L} 2^{u_i}\binom{a_i}{u_i}
 \le 2^{w+2U} \prod_{i<L} b_i^{u_i}
$$
shapes. Indeed among $b_i+p_i$ positions one can mark an arbitrary subset of the last $p_i$ and at most $u_i$ of the first $b_i$. The latter choices are at most $(1+b_i)^{u_i}$ by padded ordered lists. With $q_i=2b_i-b_{i+1}\in\{0,1\}$,
$$
 \prod_{i<L} b_i^{u_i}
 =\prod_{i<L} b_i^{q_i}
   \prod_{i=1}^{L-1}\left(b_i^2/b_{i-1}\right)^{p_i}
 \le 2^{H(H-1)/2}(2n)^{w-t}
 \le (2n)^w .
$$
The first product uses $b_{L-h}\le2^{H-h}$ for $1\le h\le H$, and $b_i=1$ earlier. The second has factors 1 for $i\le t$, consuming at least $t$ units of surplus, and bases at most $2n$ later. Finally $2^{H-1}<n$ and $t>H/2$. This costs at most $(2^{10}n)^w$ shapes per profile. There are at most $\binom{w+L}{L}\le2^{4w}$ profiles. For a fixed involved vertex, there are at most $n^2\le2^{4w}$ choices of branching ancestor and $r$. Thus at most $(2^{18} n)^w$ events of slack $w$ involve any one variable.

For each later endpoint at level $i>H$, at most $a_{i-H}\le \min(n,w+1)$ trie vertices can be a partner. An ancestor there has only one descendant with a specified $H$-bit suffix, and $b_{i-H}=1$. Thus
$$
 \Pr[\text{violation}]\le \binom{T}{w+1}
 \left(\frac{\min(n,w+1)}{Q}\right)^{w+1}
 \le \left(\frac{6 e n}{Q}\right)^{w+1}
 \le (2^{35} n)^{-w-1}.
$$
Give this event weight $y_w=(2^{34}n)^{-w}$.

## Simultaneous choice

Both types have probability less than half their weights. The sum of weights of all neighbors of any event is bounded by
$$
 8n^2 \left(\sum_{t\ge1}2^{-10t}/n^2
      +\sum_{w>H/2} 2^{-16w}\right)
 \le \frac8{1023}+\frac{8 n^{-6}}{1-2^{-16}}<\tfrac12
 \quad(n\ge2).
$$
The product of one minus neighboring weights is therefore greater than one half. The asymmetric local lemma in the independent-variable setting gives positive probability of avoiding all events. [Moser and Tardos, Theorem 1.1 and the dependency graph preceding Theorem 1.2](https://arxiv.org/pdf/0903.0544).

## Using the labels as actual tests

To use these labels, keep the original product of independently uniform terminal parents, with zero bits on inactive trees. At each active level give the selected test its path direction (one at the last level) and **every other test of that tree and level the opposite**. A blocker flips only the selected bit at one level in each active tree, in all combinations as in the article. The suffix distinguishes the next query immediately after a flip, so the observed answer there is the opposite. This persists through the last level, which returns zero. Thus traversal detects targets, and omitting one path bit per active tree leaves its corresponding blocker. Every fixed list still obeys the LP packing prices. Use the two auxiliary bits, the neutral indicator and the control from the [original construction](../../article/reset-proof.tex). For each used test a blocker flipping it while leaving the other same-tree bits intact rules out constant, duplicate and complementary columns within that tree. Across trees the earliest active type supplies all path tuples; each column of a depth at least two varies on these targets. At depth one its sole column is one there and zero on blockers. All remaining matching and optimal guessing arguments are unchanged.

The choice of the unused answers matters. Consider a depth-ten tree with a distinct label at each vertex except for the terminal parents with addresses 000000000 and 100000000. Give these two the same label. Their paths still cost eighteen different tests together, so a budget of ten cannot cover both. Filling every unused bit with zero allows a single-bit rival to reach a terminal one on two of the 5,120 possible flips. Complementing each unused bit of an active level eliminates both failures. Zeros were safe for inactive trees and for the original construction with a different test at each vertex.

Run `python -BS -m tools.compactreset.finite` from the repository root. It verifies this example and checks the shape counts against the number of subsets of terminal parents spanning both children. It aggregates level sequences and their multiplicities by dynamic programming through $D=20$. It checks finite steps of the proof and does not attempt to enumerate the global coloring space.
