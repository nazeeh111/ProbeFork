# A strict gap bound at the first possible deadline

With one replaced binary test, the same fixed diagnoses and equal labeled counts through order $k$, the gap in optimal certification rates at budget $k+1$ is **strictly below $1/6$**. The tables must have distinct complete words and the rows have equal weight. The proof works at every menu width. See the [finite-horizon proposition in the paper](../../paper/first-horizon.tex).

## Check the proof

From the repository root, run

```sh
sh tools/firstdeadline/check.sh
```

The script uses [Lean 4.36.0](../../formal/lean-toolchain), a POSIX shell, `mktemp`, `awk` and `cmp`. It builds a new set of dependencies in a fresh directory under `work/named-bound/deadline/` with warnings treated as errors. Only Lean's `Init` library is needed outside the repository. There is no prerequisite build.

[DeadlineChecks.lean](DeadlineChecks.lean) imports the results, checks their types and applies them to a concrete family. The verifier checks the names and transitive axiom dependencies in all 23 reports against [axioms.txt](axioms.txt). Only Lean's `propext`, `Classical.choice` and `Quot.sound` are allowed. It checks that a missing entry and a fabricated dependency fail the audit and that Lean rejects two false inequalities on twelve-row inputs.

## Exact statements

Let $N$ be the number of distinct row names. The menus share all ordinary columns. In both menus a row is identified when it is the only survivor of the purchased readings. The [named match](../../formal/Rows.lean) requires every fixed test subset to identify the same names in each table. The [labeled counts](../../formal/Minimum.lean) count survivors for each legal word of each length up to $k$. No agreement of higher-order profile multisets is needed.

Let $a,b$ be the optimal numbers of rows identified under the same hard budget $k+1$. Write $g$ for their absolute difference and $K=2^k$. For $g>0$, [first_deadline](DeadlineBound.lean) proves

$$
 K+4g<N, \qquad 3g<2K, \qquad 6g<N.
$$

The stronger [first_deadline_binary](DeadlineBound.lean) sets $r$ equal to the number of ones in the binary representation of $K-g$ and proves

$$
 K+4g<N, \qquad 3g+r\le 2K, \qquad 6g+r\le N.
$$

[forced_first_deadline](DeadlineBound.lean) gives the same binary correction when both controllers must buy a prescribed test first and $k>0$. Here $k$ purchases remain after the common opening, and both menus may optimize the continuation for each response.

In Lean the absolute difference is `max (a-b) (b-a)` because subtraction of natural numbers truncates at zero. The strict rate bound follows by division for $N>0$. The finite Lean argument only gives the upper bound. A separate [mathematical construction](../../paper/deadline-tight.tex) approaches it.

## Why the bound holds

1. **Follow three menus along each transcript.** Write T for the better table and U for the other. V is U with the replacement bit complemented. Its optimum is the same as U's at the root. An unchanged row in T follows exactly the same readings in U, and a changed row follows the same readings in V. [DeadlineState.lean](DeadlineState.lean) proves the two singleton transfers and uses the [mixed-cell criterion](../../formal/RowsGeometry.lean) to show that in the presence of an unchanged survivor, a changed survivor exists in T exactly when one exists in U.
2. **Get a witness on the other branch.** A positive gap with one purchase beyond the matched order requires a labeled word with unequal counts. Summing over the two answers to its first test gives equal totals. Thus the discrepancy reverses sign when that answer flips. [DeadlineWitness.lean](DeadlineWitness.lean) applies this observation to a sibling, even if the optimal continuation there uses different tests.
3. **Count the rows of each sibling subtree.** [DeadlineBound.lean](DeadlineBound.lean) recurses along optimal T decisions wherever T still has a positive advantage over U. It handles an entire child with no advantage as one subtree. With $h=2^j$ possible prefixes in this subtree before the final purchase, let $f,u$ be its changed and unchanged T counts and $c$ the V optimum. [DeadlineCharge.lean](DeadlineCharge.lean) proves $f\ge h$, strictly if $u>0$, and $c+f\ge 2h$. The key case is a one-test discrepancy and only one changed T row. The U surplus and T surplus occur on opposite answers. Each answer lacks changed rows in one table, so neither can have any unchanged rows. The single T row is recovered in V.
4. **Keep one unit of slack per subtree.** Let $x$ be its T optimum. If $x<2h$, the charge implies $x+1\le c+f$. If $x=2h$, every available leaf is a singleton and $f+u=2h$, hence $u<f$. Preserving the changed successes gives $x\le c+u$. Either way, $x+1\le c+f$ and $x+1\le c+2h$.
5. **Add the subtrees.** With one test left, a positive advantage means one success in T and zero in U on at least four rows. V recovers that success. Write $L$ for the number of these losses, $H=K-L$ for the remaining prefix count and $F,U_0$ for the corresponding sums of $f,u$. [DeadlineLedger.lean](DeadlineLedger.lean) proves $L,U_0\ge g$, $F>H$, and $N\ge 4L+F+U_0$. Each subtree contributes a power of two to $H$, so the [binary digit count](DeadlineBits.lean) $w(H)$ is at most the number of such subtrees. Summing the two slack inequalities yields $g+w(H)\le F$ and $g+w(H)\le 2H$. Finally $w(K-g)\le w(H)+L-g$, giving the displayed bounds.

## Controls

- The [30-row family](../namedbound/BoundMinimum.lean) gives a positive gap at every order $k\ge2$. For $t=2^{k-2}$ the optima are $2t$ and $t$ on $30t$ rows. The gap as a fraction of the population is $1/30$. [Controls.prescribed](DeadlineChecks.lean) also checks the forced theorem with column 3 first on the seed. The optimal counts are 2 and 1 after including this purchase in the budget.
- [Missing the second-order match](DeadlineControl.lean) changes the conclusion. Twelve rows agree on every one-test law and every fixed diagnosis. The two-test word 00 on indices 4 and 3 has counts 4 and 3. With three purchases the optima are 6 and 4, giving exactly $1/6$.
- [Missing the named match](DeadlineControl.lean) also allows a gap of exactly $1/6$. A second twelve-row pair matches every labeled count through pairs and has optima 6 and 4. Tests 4 and 0 isolate row zero in only one arm. The profiles on tests 4, 0 and 1 differ as well. The theorem makes no assumption on those triple profiles.
- The [digit test](DeadlineControl.lean) checks the arithmetic at $K=8,N=32,g=5$. The strict inequalities alone allow these numbers. The binary correction excludes them because $3g+2=17>16$.
- The equal-weight assumption matters. [Minimum.quarter](../namedbound/BoundMinimumPrior.lean) verifies a rate gap of $1/4$ for the same named family under a strictly positive common prior. The matching conditions in that example compare unweighted counts.
