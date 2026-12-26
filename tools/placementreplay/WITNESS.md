# Correct signs can select the wrong tree

The smooth hand score $(a,b,c)=(3,1,-2)$ solves as many worlds as the exact public planner on the five transfer groups. Its [binary predicate](../leafproof/README.md) is correct for any number of settings. Does this explain the equality? The following counterexample separates those claims. The last section gives a sufficient margin condition for the smooth score itself.

## A circuit with a one-world loss

Run from the repository root with Python and NumPy.

~~~sh
python -B -m tools.placementreplay.witness
~~~

The [example](witness.py) was constructed after seeing the empirical result. It is a synthetic 17-input parity circuit outside the randomized device bank. The script executes the circuit and runs both placement family checks. No training or transfer records enter this check.

Sixteen AND gates share an enable pin. Each receives a different input bit. One gate output is stuck at zero. An internal wire reports the parity of the sixteen gate outputs. An external output reports the XOR of that parity and the enable pin. Set the enable pin high and subtract the fault-free reading by XOR. The reading is exactly the input bit at the faulty channel.

Use the six external input masks $(27900,27891,24320,1011,828,3120)$ in that order. For the internal wire use mask $12469$ in the first setting. In the second setting use $49337$ on A and $49334$ on B. The control mask is $4159$. The two settings are equiprobable, persist across purchases and are independent of the uniform fault. Each of the two changed pairs is a full class of ordinary readings. Exchanging the answers within both pairs preserves the entire reading distribution separately for each setting.

The table gives optimal identity counts out of 32 after forcing the first test and permitting two further binary measurements. The last row gives the best smooth score for each forced opening on A using the same horizon.

| First test | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 9 | 8 | 8 | 8 | 4 | 2 | 7 |
| B | 8 | 10 | 8 | 6 | 8 | 2 | 7 |
| Smooth A | −42.194 | −40.103 | −40.103 | −44.386 | −60.810 | −74.808 | −54.364 |

**The smooth score loses one identity on A.** It favors tests 1 or 2 over the unique optimal test 0. Every resolution of the deployed ties solves eight worlds on A and ten on B. The [integer bounds](enclose.py) give the same counts for exact real maximization without rounding.

To see why, write each terminal cell as $(s,n)$ for numbers of worlds and names. Both strategies obtain four cells $(2,1)$. With the first test fixed and later ties going to the smallest index, the other four cells are

* $(1,1),(6,3),(8,6),(9,6)$ after test 0
* $(4,2),(4,2),(4,2),(12,6)$ after test 1 or 2.

A cell contributes $3s\tanh(4(3-2n)/s)$. Each unresolved $(4,2)$ contributes about $-9.14$, well above the saturated value $-12$. The three such cells together give enough extra score to outweigh the lost identification. An exact binary planner counts both types of unresolved cells as failures.

## When does the smooth score preserve identity counts?

Here is a sufficient bound for **full remaining lookahead** on a finite uniform population. Consider a real pre-gain logit $\theta=a/s+2br/s+c$ with $r=s-n$. Suppose the maximum copies of a name is $M$. Require strict signs at all [four tests](../leafproof/README.md), including strictly negative values on both failure cells. Let $\varepsilon$ be the smallest absolute logit on those tests.

The same margin holds on every allowed cell. Indeed, with $m=s/n\in[1,M]$ the logit is $2b+c+(a/n-2b)/m$. The signs at one copy imply $a>0$. For fixed $m$ this decreases in $n$, so only $n=1,2$ matter. At each such $n$ the extrema in $m$ occur at 1 or $M$.

Scale all three coefficients by $\lambda>0$. Write $K=1+\exp(8\lambda\varepsilon)$. For any tree on $h$ surviving worlds that identifies $C$, let $V$ be its total smooth score with per-world utility $3\tanh(4\lambda\theta)$. The error from $+3$ on a success and from $-3$ on a failure is at most $6/K$ per world. Thus

$$
6C-3h-6C/K \le V \le 6C-3h+6(h-C)/K.
$$

For two trees on the same survivors with $\Delta\ge1$ additional identifications in the first,

$$
V_1-V_2 \ge 6\left(\Delta-\frac{h+\Delta}{K}\right).
$$

When $h\le W$ this gap is at least $6(1-(W+1)/K)$. If the bound exceeds the rounding increment, every maximizing action after rounding admits an optimal count continuation. Apply the argument at each subsequent cell. This assumes that action scores use unrounded full-horizon backups followed by rounding for selection. For public identification and a finite menu, allowing early stops does not increase the maximum count because splitting a cell preserves every existing proof.

For the hand rule with $M=2$, the margin is $1/4$. **Doubling the coefficients** gives $K=1+\exp(4)>51$. At $W=32$ the bound exceeds two units, comfortably above the study's $10^{-6}$ increment. The script checks the per-world bound with directed integer intervals on all 152 legal cell types and recovers nine plus ten on this circuit. This argument covers real scores and final rounding. It gives no guarantee for a floating-point implementation, expenditure within count ties, shorter lookahead or learning. The empirical comparison used the original coefficients throughout.

## Margins of the fitted heads

A separate post hoc calculation reads the [stored coefficients](../../results/placement/fit/) and their training provenance. It uses no transfer cases. For $M=2$ and $W\le32$ the sufficient multiplier $\lceil 1/(2\varepsilon)\rceil$ ensures $K>51$. [The calculation](margins.py) computes $\varepsilon$ from the four signed values as exact rationals and checks the minimum across all 152 cell types whenever that margin is positive.

~~~sh
python -B -m tools.placementreplay.margins
~~~

All 195 fits passing the binary test have strictly positive margins. Of these, 171 use full search. The other 24 use two steps of lookahead and would require a change of horizon for the guarantee. For the 24 Plan fits, the sufficient integer multipliers range from 5 to 6. For the 24 Sample fits, they range from 6 to 21. These bounds concern exact multiplication of the represented coefficients. Smaller multipliers may also work. No altered fit was deployed.
