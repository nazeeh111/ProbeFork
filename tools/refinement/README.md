# A finite refinement at the first unmatched deadline

[The Lean proof](RefineBound.lean) establishes the [finite refinement](../../paper/deadline-tight.tex) for one replaced binary test. Write $N$ for the population, $K=2^k$ and $g$ for the absolute gap between optimal singleton counts at budget $k+1$. The result is

$$
8g\le N+K.
$$

It can strengthen the [earlier binary bounds](../firstdeadline/README.md). For example, those inequalities permit $K=16$, $N=62$, $g=10$ at the level of integer constraints. The new inequality rules this triple out.

## Check

Run from the repository root using the [pinned Lean release](../../formal/lean-toolchain), a POSIX shell, `mktemp`, `awk` and Python 3.11 or later.

~~~sh
sh tools/refinement/check.sh
~~~

The [script](check.sh) builds from source in a fresh directory under `work/deadline-lean`. It uses one Lean worker, treats warnings as errors and imports only the project's modules and Lean's `Init` library. It resolves the compiler in `formal`, with a fallback for unpacked Lean 4.36.0 releases under `work/lean`. The release includes `leanexport`, `leanchecker` and `lean4lean`.

[The checks](RefineChecks.lean) apply the theorem at explicit types. [The audit](audit.py) verifies 23 declaration names and transitive axiom reports against [the expected output](axioms.txt). It tests rejection of an omission, duplication, unsupported axiom and name change. A separate scan of the exported proof terms for the three bounds checks their presence and the actual axiom declarations. Only `propext`, `Classical.choice` and `Quot.sound` occur.

The clean build exported 1,324 theorem declarations. Lean's kernel accepted the export and the independent Lean4Lean kernel checked 2,274 declarations in total, including the definitions used by the proofs.

## Statements and assumptions

In namespace `ProbeFork.Refinement`, `finite_refinement` has exactly the hypotheses of `ProbeFork.Deadline.first_deadline`. The two tables have a common list of distinct row names and a common list of distinct tests. They agree on the ordinary tests. Both full menus separate every row. Every fixed sublist isolates the same names in both tables, and each legal labeled word through order $k$ has the same count. The theorem does not require higher-order cell-size profiles. All rows have weight one.

- `Controls.contract` spells out the predicates and derives $8g-K\le N$ with natural-number subtraction.
- `forced_refinement` also covers a prescribed common first test when $k>0$. There are $k$ remaining purchases after the opening.
- `squeeze` combines the new result with the strict deadline bound. With positive gap and $D=N-6g$ it gives

$$
D>0,\qquad 2g\le K+D,\qquad K<2g+D,\qquad
N\le 3K+4D,\qquad 3K<N+2D.
$$

Consequently, along a sequence with $g/N\to1/6$, dividing by $N$ shows $K/N\to1/3$ and hence $g/K\to1/2$. Lean proves the displayed integer inequalities. The limit interpretation and the construction approaching one sixth in the paper are outside this proof.

## Proof

Compare the reference table T, its competitor U, and V obtained by complementing the replaced test in U. At each common labeled transcript let $a,b,c$ be their respective continuation optima, $n$ the T cell size and $h$ the maximum number of prefixes before the last purchase. In a cell exhibiting a discrepant word the [induction](RefineEstimate.lean) proves

$$
8a\le 5b+3c+n+h.
$$

**One purchase left.** At a loss the reference scores one, the competitor zero and the complemented policy at least one. At least four names and one prefix are required. This pays for the inequality directly.

**A subtree where $a\le b$.** Let $f$ and $u$ count changed and unchanged T rows. [The strengthened charge](RefineCharge.lean) proves $3h\le2c+f$. Together with capacity $a\le2h$ this gives $2a\le2c+f+h$. The [existing replay argument](../firstdeadline/DeadlineWitness.lean) gives $a\le c+u$. Adding five copies of $a\le b$ proves the induction inequality because $f+u=n$.

To see the charge, follow a discrepant word. Matched shorter counts propagate the discrepancy to both answers to its first test. At the last purchase one answer has a T surplus. Every unchanged row or row at an ordinary doubleton would have a matching complete word in U. Since complete T words are distinct, these matches are injective. Thus the surplus contains a changed row $x$ whose ordinary site is a singleton.

If at least three changed rows remain, their count suffices for this prefix. With at most two, the [interval argument](RefineTrace.lean) certifies $x$. For each rival $y$, there is a changed survivor $z\ne x$ agreeing with $x$ on all ordinary bits shared with $y$. A changed $y$ itself works. For unchanged $y$, the [mixed-cell criterion](../../formal/RowsGeometry.lean) supplies a changed doubleton. Its member matching $x$ on the replaced test survives even if that test was already bought. At most one such $z$ exists. Any ordinary test separating $x,z$ is still available and separates $x$ from every rival. If no rival exists, stop. In either case the changed singleton transfers to V. This argument works in the given order of the discrepant word.

**Propagation.** When $a>b$ with several purchases available, an optimal T opening has a child with a strict advantage. That child supplies a discrepant word for itself and its sibling. Apply the induction inequality on both sides and add. At the root $b=c$ by invariance under complementing a test. Exchanging the tables gives the absolute gap.

## Controls

- The [30-row seed and all its lifts](../namedbound/BoundMinimum.lean) exercise both orientations at positive gap $2^d$, order $d+2$. Forcing test 3 first on the seed gives scores 2 and 1.
- A separate 16-row counterexample retains every hypothesis except the named match. The ordinary coordinates are the four bits of the row index. The replacement masks are 7905 and 27030, with row zero in the low bit. Both menus match all labeled counts through order two. Tests 4, 2 and 3 isolate row zero only in T. The three-purchase optima are 4 and 0, which would require $32\le20$.
- The script asks Lean to reject that false inequality and the numerical claim $8\cdot10\le62+16$. It checks for actual refutations by kernel reduction.
