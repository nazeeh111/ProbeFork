# Verifying a reset optimum without listing every packing

[Mathematical argument](../../article/reset-proof.tex) · [Small witnesses](../resetlp/certificates.json) · [Larger witnesses](../resetlp/extended.json) · [Verifier](__init__.py) · [Checks](../../tests/test_packcheck.py)

Run from the repository root with Python 3.11 or later. The verifier uses only the standard library and reads its input without modifying it.

~~~sh
python -BS -m tools.packcheck tools/resetlp/certificates.json
python -BS -m tools.packcheck tools/resetlp/extended.json
~~~

Replace the path with any JSON list of witnesses in the same format. Each budget appears once. The command prints the exact and normalized ratios after the entire list passes. An incorrect bound, an invalid packing or an inconsistent ratio gives a nonzero exit status. The verifier checks each supplied budget. Check the expected roster separately if a study calls for specific budgets.

## What is certified

For budget $b$, let $D=b-2$. The witness supplies nonnegative increments $y_1,\ldots,y_D$ and $x_d=\sum_{i\le d}y_i$. The verifier counts prefixes in the $r$ leftmost terminal-parent addresses to get the ordinary cost $c_d(r)$. It stops as soon as the cost exceeds $D$.

Let $M_d(s)$ be the largest **ordinary** coverage term at exact cost $s$ using depths through $d$. The empty packing starts with $M_0(0)=0$. Other costs start unreachable. Selecting $r$ of the $2^{d-1}$ parents covers fraction $p=r/2^{d-1}$ of every increment through $d$. Each preceding packing still covers its previous mass on the remaining fraction $1-p$. Maximizing

$$
p x_d + (1-p)M_{d-1}(s-c_d(r))
$$

over affordable choices, including zero, suffices because $1-p$ is nonnegative. Updating costs downward keeps the input state at the previous depth. The final test is $(1-2^{1-b+s})M_D(s)\le1$ at every cost. There are $O(D^3)$ candidate transitions and $O(D^2)$ stored prices. The running maxima use one array of length $D+1$.

Multiplying by the common denominator of the increments and by $2^D$ permits integer updates. A packing at cost $s$ uses probability denominators whose product divides $2^s$, since using depth $d$ costs at least $d$ tests. Each division in the recurrence is checked for a zero remainder.

Each sparse dual row is priced directly. Moving from the largest selected depth down, a fraction $p$ of the as-yet uncovered weight pays each increment through the current depth. The accumulated payment to every increment must cover its objective coefficient $1-2^{1-b+i}$. If both sides are feasible and the sum of dual weights equals the primal objective and the claimed ratio, weak duality certifies the optimum.

This verifies the rational program. The proof relating that program to physical experiments and the [replay of small constructed populations](../resetlp/README.md) are separate checks.
