# A sharp half-gap with every fixed diagnosis preserved

Take two binary tables on the same equally weighted named rows. Complete words are distinct within each table. Changing one test $e$ preserves the rows isolated by every fixed subset, the indexed profile of every subset and labeled counts through any prescribed order $k$. Then

$$
\sup \frac{|V_A-V_B|}{N}=\frac12,
$$

where $V$ is the largest number of rows isolated by one adaptive strategy and the supremum allows arbitrary finite menu sizes, populations and hard budgets. Both versions of $e$ can strictly refine the old table. The budget grows with the construction. This is a noiseless result.

**Upper bound.** In B execute an A-optimal tree. Buy $e$ when called for, give the tree a fair guessed answer in place of the real answer, and use the genuine record for verification. Each A success still has its identifying set of tests purchased with probability at least one half. These tests isolate the same name in B. Hence $V_B\ge V_A/2$, and similarly with the arms exchanged. This argument only needs the named condition and also allows nonuniform probability weights.

**Outline of the lower bound.** A changed bit determines which bank of readings is correct, once the agent has collected local evidence. Two sets of positions have identical separate distributions and identically distributed unions. Their intersections behave differently. This lets A obtain the needed evidence cheaply. In B many individual bits are still uncertain when the agent must choose a bank. The proof bounds the effect of distributing those measurements adaptively. A vanishing fraction of extra rows ensures that even the identities of all fixed diagnoses agree.

## Rows and ordinary tests

Let $L\ge32$ tend to infinity. For each $L$ take an odd prime $p\ge64L$. Use

$$
R=p^8,\quad r=4\lceil\log_2(L+1)\rceil,\quad
S=L+r+p^2,\quad M=RS,\quad T=4LR,\quad Q=2L+3.
$$

Rows start as all assignments to the following $b$ bits.

* A selector $u$.
* $L$ blocks with four address strings of length $R$ per block, one bit $y_i$ and $r$ payload bits $v_i$ per block.
* $M$ bank bits $w$ organized as $S$ strings of length $R$. Use the majorities of these strings in order as $L$ bits $z_i$, a common $r$-bit index $K$, then $p^2$ auxiliary bits $t_{aj}$ for $a,j\in\mathbb F_p$.

The budget is $b=1+T+L+Lr+M$. Until the exclusions and duplications below, the $2^b$ rows are equally likely independent bits.

**The two banks.** For each position $j=0,\ldots,M-1$ and each label $s=0,1$, a test reads $w_j$ if $s=u$ and $F_j(w)$ otherwise. To define $F$, write $j$ in base $p$ and use its digits as the coefficients of a polynomial $P_j$ over $\mathbb F_p$, constant term first. These polynomials are distinct and have degree at most ten because $M<p^{11}$. Set

$$
F_j(w)=\bigoplus_{a\in\mathbb F_p}t_{a,P_j(a)}.
$$

Under the initial independent bits, any at most $Q$ distinct coordinates of $F$ are independent fair bits. For each one of the corresponding polynomials, at most $10(Q-1)<p$ evaluation points collide with any of the others. Thus each XOR includes a bit used by none of the others. Conditioning on all but these private bits proves the claim.

Remove the rows with $F(F(w))=w$. There are at most $2^{p^2}$ such $w$ since they belong to the image of $F$. The ordered pair of bank readings now determines $u,w$. Indeed an opposite selector would require the opposite bank to equal $F(w)$ as its true string, with $F(F(w))=w$.

**Local readings.** Each of the $T$ raw address bits is directly purchasable. Within one block suppress its index. The four address majorities specify $a\in\mathbb Z/4$, $\ell\in\{1,2\}$ and $c\in\{0,1\}$ in this order, using two bits for $a$. Let $h$ be the parity of all $4R$ raw address bits in the block. Define sets modulo four,

$$
D_0=\{a,a+1\},\qquad
D_1=
\begin{cases}
\{a+2\}& c=0,\ \ell=1,\\
\{a,a+1\}& c=0,\ \ell=2,\\
\{a+1,\ldots,a+\ell\}& c=1.
\end{cases}
$$

Five local tests are $y\oplus z$ and the four bits

$$
y\,{\bf1}[j\in D_z]\,{\bf1}[v\ne0],\qquad j\in\mathbb Z/4.
$$

**Payload readings.** For every block, index $k\in\{0,1\}^r$, bit $s$ and payload position $j$ there is a test $v_j{\bf1}[k=K,\ s=y]$. Call a payload purchase active if both labels match. All these tests are ordinary. The total menu size with $e$ is $m=1+T+5L+2M+2^{r+1}Lr$.

**Guards and the new test.** An assignment with any $v_i=0$ is a guard. Duplicate each guard once. Otherwise retain a single copy. All ordinary tests are unchanged by duplication. Apart from these pairs all ordinary words are distinct. Reading all ordinary tests recovers $u,w$, all addresses, then every $y$ via $y\oplus z$, and every $v$ via its active tests.

Write $d=1$ on the additional copy and zero on all other rows. Set

$$
f_i=h_i\oplus c_i y_i,\qquad
g_i=h_i\oplus1\oplus(1-c_i)y_i,
$$

$$
e_A=d\oplus u\oplus\bigoplus_i f_i,\qquad
e_B=d\oplus u\oplus\bigoplus_i g_i.
$$

Both versions split every old pair. Complete words are now distinct. The color $e_A\oplus e_B=\bigoplus_i(1\oplus y_i)$ is constant on each old word.

## Why the matches hold

### The same named successes

Fix any ordinary cell, meaning a set of rows compatible with specific answers to a subset of ordinary tests. If all its rows have the same color, the two splits by $e$ coincide up to orientation. Otherwise take two rows of different colors. In some block their $y$ bits differ. Replace that block's payload by zero on each row. Both modified words remain in the cell. Indeed the only readings that can change are membership and payload readings in this block. Any such reading shared by the original rows must have been zero, since they differ in $y$. Both words are now guard pairs of opposite colors. Thus adding $e$ leaves at least two candidates on each side in both arms. Every fixed subset isolates exactly the same names.

### Profiles and labeled laws

Fix an arbitrary batch of ordinary tests. In an ordinary cell the count $n$ and signed sum $\sum(-1)^e$ determine the two extension counts upon adding $e$ as half their sum and half their difference. We match ordinary cells with the same count and the same signed sum up to sign. In the following argument first hold $u,w,y,v$ fixed, including the multiplicity of each guard. Bank and payload readings are then fixed. It suffices to match address and local outcomes block by block, with the same bijection and sign convention for all these held variables. The joint signed sum for fixed $u,w,y,v$ factors across blocks, times $(-1)^u$ for an unpaired row or zero for a guard pair. The ordinary count uses the same factorization with weight two for a guard, one otherwise. We can sum the equalities over all held variables.

If at least one raw address bit of a block is not selected, keep the identity bijection there. At $y=1$, $f=g$. At $y=0$ the selected local tests do not depend on that address, so the two signed sums both vanish by flipping a missing bit. Thus even the signs agree.

If all addresses of the block are selected, keep the identity on any outcome with a positive membership reading. This forces $y=1$. For the all-zero membership outcome let $J$ be the selected positions. At $c=0$ and $c=1$ separately, the pair of indicators $({\bf1}[J\cap D_0=\varnothing],{\bf1}[J\cap D_1=\varnothing])$ has the same distribution. Indeed $D_0,D_1,D_0\cup D_1$ each have the same separate distributions. The union is an interval of length two or three with equal probabilities and uniform start. Each specification of the four majority bits represents the same number of raw addresses.

Exchange addresses between $c=0$ and $c=1$ by a bijection preserving the indicator pair. The all-zero membership event then agrees for every fixed $y,z,v$, and $y\oplus z$ agrees if purchased. The signs of $f$ at the original address and $g$ at its partner differ by the common factor $(-1)^{1+h+h'}$, where $h'$ is the partner's parity. This is independent of the held variables as required. Hence all indexed profiles agree. For a batch including $e$ of size at most $4R$ every block misses a raw address bit. The labeled laws therefore agree through order $4R$.

## Performance of A

Buy $e_A$ and the raw addresses. In each $c=1$ block buy membership at $a+1$, obtaining $y$ on unpaired rows. In each $c=0$ block buy $y\oplus z$. Since $f=h$ there, the $L$ local purchases determine every $f_i$ on unpaired rows. Infer $u$ and buy every bit in that bank. Use its values of $z$ to recover the remaining $y$ bits. Buy all active payloads according to the recovered $K,y$. This costs $b$.

On an unpaired row there is at least one positive payload reading in every block. This excludes every guard. All unpaired rows compatible with the transcript have the same selector, true bank and local bits by the preceding decoding, and the same payloads. Thus every unpaired row is certified. A guard needs no special treatment for this lower bound.

## Performance of B

We bound the number of B successes in units of $2^b$ before normalizing by the actual population. Set

$$
\rho=p^{-4},\qquad \gamma=L2^{-r},\qquad D=\lfloor L/32\rfloor.
$$

Write $\delta$ for the fraction of excluded $w$ among all strings. Since $M\ge p^{10}$ and $M\ge2p^2$,

$$
(M+1)\delta\le (M+1)2^{p^2-M}\le \rho.
$$

We show the two rates satisfy

$$
\begin{aligned}
V_A/N &\ge 1-2\gamma,\\
V_B/N &\le \frac{2\gamma+\eta}{1-\rho},\\
\eta &= \rho +(16L+2S)\rho + L(r+1)2^{-r}+2^{2-D}\\
&\quad +(1+2\rho)^Q\!\left[(L+2)2^{-r}+\frac12
                 +\frac{3^D}{2}(11/12)^L\right].
\end{aligned}
$$

Every term apart from the half vanishes. For example, $3^{1/32}(11/12)<1$. The count of guard copies in units of $2^b$ is at most $2\gamma$. The population in the same units is $(1-\delta)(1+\delta_0)$ where $\delta_0\le\gamma$ is the probability that some payload is zero. In particular A succeeds on at least the fraction $(1-\delta_0)/(1+\delta_0)$. It remains to bound the original non-guard B successes by $\eta$ in units of $2^b$.

### A successful run must choose a bank early

Use the original uniform bits. Declare exceptional any assignment meeting at least one of the following conditions.

* Its bank is excluded or one bit away from exclusion.
* The margin (absolute difference between numbers of zeros and ones) is less than five in any address string or less than three in any bank string.
* A payload has at most one positive bit.

Their combined probability is at most $\rho +(16L+2S)\rho+L(r+1)2^{-r}$. Indeed each atom of the binomial distribution with $R$ trials and probability $1/2$ is at most $1/\sqrt R=\rho$. For an even number $2n$ of trials, square the central probability $\prod_{j=1}^n(2j-1)/(2j)$ and bound each squared factor by $(2j-1)/(2j+1)$ to get a bound $1/(2n+1)$ on the square. For odd length the maximal atom cannot increase on adding one more trial to an even length.

On a nonexceptional successful path:

1. Every bit of the true bank was purchased from the correct bank. Flipping any missing bit preserves all majorities and leaves a valid row with the same observations, including every reading of the incorrect bank.
2. Every payload bit was purchased under its active labels. Flipping a missing bit would preserve nonzero status and every observed answer.
3. All $T$ raw address bits were purchased or all but one and $e_B$ were purchased. One missing bit can be flipped if $e_B$ is absent. Two missing bits can be flipped together even with $e_B$, since all address majorities and the overall parity are preserved.

These costs total at least $M+Lr+T$. Thus there are at most $L+1$ remaining purchases, including incorrect bank tests and inactive payload tests. The first $Q=2L+3$ bank purchases must have majority label $u$. Read that guess just before the $Q$th bank answer.

### Many repeated local tests are expensive

Consider all nonexceptional successful paths with at least $D$ local purchases in excess of one per visited block. Fix the addresses, $w$ and $u$. The only unknowns are now $L$ bits $y$ and $Lr$ payload bits. Restrict the policy tree to these paths and contract all nodes with only one child. Address and bank tests cannot branch. In each block at most **one** local membership or parity test can branch along a path. Indeed on these rows the payload is nonzero and $z$ is fixed. Each of those tests is constant or gives $y$ up to complementation.

At least $T-1+M+D$ purchases thus do not branch. The contracted tree has depth at most $L+Lr+2-D$. Each successful leaf can correspond to only one row. Counting leaves and averaging over the fixed bits bounds this contribution by $2^{2-D}$. This argument allows arbitrary interleaving and all uses of the new test.

### A comparison with fair bank answers

We can now restrict to paths with fewer than $D$ extra local purchases. Fix the policy's coins. Use the original uniform bits, without conditioning on any success or nonexceptional event. For the comparison only, answer the first $Q-1$ bank purchases by independent fair bits. We need observations up to the decision to make bank purchase $Q$. The policy may be continued arbitrarily, including by stopping, on impossible histories, with distinct tests and the same budget.

Consider events depending on this prefix and the hidden variables **other than the raw bank bits and the auxiliary majority bits**, allowing the values $z_i,K$. Their real probabilities with ordinary answers are at most $(1+2\rho)^Q$ times their probabilities in this comparison. To verify this, fix all such hidden variables and the path. The order and indices of purchases are then fixed. Condition additionally on the auxiliary majority bits. For $j$ purchased positions within a single true bank string, the likelihood of a specified pattern relative to independent fair answers is at most

$$
1+\frac{j}{\sqrt{R-Q}}\le 1+2j\rho.
$$

Indeed the likelihood ratio is twice the conditional probability of the specified majority given these $j$ fixed bits. It is largest when all $j$ agree with that majority. By symmetry, its excess over one is then the probability that the sum of the remaining $R-j$ fair signs has absolute value less than $j$. There are at most $j$ eligible atoms. Different strings are independent under the conditioning, so the product is at most $(1+2\rho)^Q$. The incorrect bank readings are deterministic here. Integrating over the independent auxiliary majorities, their joint probability is precisely the fair value by the polynomial argument. This proves the claim, including when both labels of one position are purchased. Conditioning on nonexceptional strings here would be unjustified.

### The payload cannot usually reveal the selector before this decision

On a successful nonexceptional path, if an active payload test occurs before the bank guess, its first occurrence must be among the first $L+2$ payload attempts, since at most $L+1$ are inactive.

In the fair comparison process use the ordinary membership readings on non-guard rows. Extend those readings to all uniform payloads by using unsuppressed membership and $d=0$ everywhere. The extension agrees on every non-guard row. Now run a separate shadow copy of the policy with those same readings, coins and fair bank answers, replacing **every** payload answer by zero. Never check whether a payload test is active in the shadow run. Record the complete list of the first $L+2$ payload indices chosen before stopping or making the bank guess, padding unused entries with a symbol outside the index set. The entire list, including its padding, is independent of $K$.

The shadow run and the comparison process agree up to and including the decision to make the first active payload purchase. Thus if the first active purchase is among the stated attempts, the shadow list contains $K$. By the union bound this costs at most $(L+2)2^{-r}$ in the comparison process, even if we disregard the need to match $y$.

### Conditional bias of the guess

Use the comparison process with all payload answers zero and the same unsuppressed membership rule. It agrees up to the guess on the remaining paths. Give the analyst all addresses and $e_B$ at the start. The pairs $(y_i,z_i)$ are still independent and uniform, since $u$ was a fair independent bit. Conditional on any fixed prefix they still factor over blocks. Each probe either observes one block, is already known, or supplies independent noise. The correct selector is a known offset XOR the $y_i$ in blocks with $c_i=0$.

If $c=0,\ell=1$, the sets $D_0,D_1$ are disjoint. After at most one local purchase, on any outcome compatible with $y=0$ the absolute conditional bias of $y$ is at most $1/3$. A reading $y\oplus z$ gives no bias. A membership reading either is constant or, on zero, excludes exactly one pair with $y=1$ from the four possible pairs $(y,z)$.

Let $X$ count the blocks with $c=0,\ell=1,y=0$. With fewer than $D$ excess local purchases, at most $D$ of these blocks could have received more than one local test. Multiplication of biases bounds the absolute conditional bias of $u$ by $3^{D-X}$. This inequality holds for each hidden assignment giving that prefix, so it can be averaged even though $X$ itself need not be observed. Under the uniform assignment $X$ has the binomial law with parameters $L,1/8$. Thus the probability of reaching this decision with the allowed purchases and guessing correctly is at most

$$
\frac12+\frac12\,3^D(11/12)^L.
$$

The comparison likelihood factor applies to this term and the earlier index hit term. Together with the exceptional set and the leaf count this proves the stated bounds.

## What the limit uses

The construction concerns noiseless decisions, single-use tests, exact evidence and a common hard budget. The benchmark's small random training families are different populations. Neither training nor empirical approximation underlies the theorem. The proof allows the two mechanisms to differ on many rows but in exactly one **column**. Fixing the same names isolated by each batch does not fix the compatible combinations of those successes in a tree. A change of a single reading error assumption is a different intervention.

## Finite checks and scope of the bound

[The checker](named.py) uses the theorem's parameters to evaluate the displayed bounds with exact rational arithmetic. It also finds the private bits for two groups of bank indices at each of four block counts. For $L=1,3,7$ this tests the polynomial independence calculation alone. The analytical sequence uses $L\ge32$.

~~~sh
python -BS -m tools.onecolumn.named --check
python -BS -m tools.onecolumn.named --check --oracle
python -BS -m unittest tools.onecolumn.test_onecolumn
~~~

For example, $L=1024$ and $p=65537$ give a lower bound of $0.999999999883$ on the certification probability in A and an upper bound of $0.500000004192$ in B, rounded outwards. These are inequalities from the proof. The corresponding menu has more than $10^{48}$ tests. The [audit record](named.json) gives the actual integers.

A reduced model has one block, length-one strings, one payload bit, one index bit and two bank bits. Its incorrect bank is constantly 00 and the all-zero true bank is excluded. These parameters isolate the checks of the guard rule, the row names and the indexed profile bijection. They do not implement the likelihood argument for a large gap. The checker enumerates all 262,144 fixed subsets of 18 tests. It verifies the same named isolations and the same profile in every case, including 2,442 subsets that require matching differently sized splits across ordinary cells. It verifies the concrete A strategy on all 192 non-guard rows. With nine purchases the exact adaptive oracle certifies **464 of 576** rows on either setting. This tiny example has zero value gap. A negative control deletes the guards and freezes the ordinary addresses and banks. Adding $e$ then isolates different cases in the two instruments.

The order $4R$ is smaller than the budget by a growing amount in the analytical construction. A [parity lift](../../paper/theory.tex) preserves the gap and moves the ratio of order to budget arbitrarily close to one by increasing both by the same amount. It leaves their additive difference unchanged.
