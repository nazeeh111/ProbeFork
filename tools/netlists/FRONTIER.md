# When should a policy spend a measurement checking its model?

This additional finite calculation extends the [exploratory protocol](PROTOCOL.md). It was specified after checking feasibility, during generation and before looking at the arithmetic systems' policy results. It does not change sampling, learning or the original comparisons.

Fix 16 declared rows, one additional candidate (the other healthy implementation) and an instrument menu. On either menu hold the **target** fixed at the partition obtained when the distinguishing stimulus is available. This forces the additional candidate to be identified separately. Two declared rows equivalent on all installed measurements remain a single target block. Give the additional row prior probability $p$ and the other rows $(1-p)/16$ each. A certificate must be sound for the full 17-row library, even when scoring at an endpoint.

Let $X$ maximize the number of declared rows certified without requiring a certificate for the extra row. Let $Z$ maximize the same number under the additional requirement that the extra row is certified. Use $Z=-\infty$ if this is impossible. Every deterministic tree either certifies the extra row or leaves it unresolved. Randomization cannot improve the convex combination of those trees. Thus for $Z$ finite the best expected certification probability is

$$
V(p)=\max\left((1-p)X/16,\; (1-p)Z/16+p\right).
$$

Even when all strategies attaining $X$ also certify the extra row, the expression holds because then $X=Z$. A policy covering the extra row is optimal precisely for $p \ge (X-Z)/(16+X-Z)$. At equality such a policy need not be the only optimum. With no feasible $Z$, only the first term contributes.

The verifier uses a survivor set and remaining budget. A pure target block certifies every declared survivor and the extra row if present. Stopping at an impure state gives zero declared successes. It is infeasible for $Z$ if the extra row is still present. A measurement partitions the survivors in two. Sum the child optima for $X$. To optimize $Z$, require success in the child with the extra row and use $X$ in the other. Maximize each quantity over all legal first measurements and stopping. This induction gives exact integer counts. Non-splitting actions need never be taken.

Apply this to the withheld-design sentinel and its constant control. The sentinel can always identify the extra row. If forced first, its best $Z$ is the exact unaugmented optimum at one fewer purchase. Compare this forced value to the unrestricted $Z$ to measure the benefit of allowing other tests first. Record the counts even when the extra row was already distinguishable on the original menu. Report cases where the capability does and does not refine the partition separately. An omniscient test that singles out one specified rival need not detect a different omitted mechanism.
