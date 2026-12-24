# One possible error can reverse what is identifiable

The same batch summaries can be adequate for every noiseless decision objective in the [width theorem](width.md) yet miss an arbitrarily large difference in the ability to issue a proof tolerant of one wrong bit. The effect below already appears with a fixed batch. It is a change in the proof requirement.

## Statement

Take $k\ge3$, $q=k+1$ purchases and $m=q+1$ binary tests. The row is uniform and all complete words are distinct. The two menus change only one measurement. Each change strictly refines the same old panel. All labeled counts agree through order $k$. Every indexed subset, even those too expensive to purchase, has the same multiset of positive noiseless cell sizes under both menus.

A **one-error certificate** identifies the only row within Hamming distance one of a transcript on its measured coordinates. Tests cannot be repeated. Evaluate the fraction of clean rows for which a certificate can be issued by one policy, even though it must be sound for at most one erroneous reading. The error possibility is retained even on a clean record.

**Theorem.** The maximum difference $G_q$ in optimal clean coverage satisfies

$$
1-G_q=\Theta(1/q),\qquad
G_q\le\frac{q-1}{q+3},\qquad
\lim_{q\to\infty}q(1-G_q)=4.
$$

One explicit pair allows a certificate on $1-O(1/q)$ of the clean records in A. In B **no possible record** at this budget admits a certificate, even with adaptive choices. The original noiseless optimal certification counts, including forced first purchases, agree. So do all optimal convex cell costs. These noiseless statements follow from the [two-bit suffix argument](minimum.md).

For an error present with probability $\epsilon$ and uniform over the $m$ positions, with both draws independent of the row and policy coins, the maximum gap in *expected* one-error certification is exactly $(1-\epsilon q/(q+1))G_q$ and tends to $1-\epsilon$ for each fixed $0\le\epsilon\le1$. The support requirement continues to allow every zero- or one-error possibility, including at the endpoints. The uniform assumption here concerns planning and evaluation only.

This is a sharp menu width for the effect at these orders. With at most $k$ tests the counts specify the full distribution. At width $q$, equal counts through $q-1$ imply the signed difference of supports is zero or alternates in parity on the entire cube. In the latter case the arms are two parity halves related by a bit complement. They cannot have different optimal coverage.

## Construction

Write a row as $(x,f)$ for a $q$-bit word and one flag bit. Use $x_q$ as the changed test. Let $P_0,P_1$ be the even and odd words of length $q$ with $R=2^{q-1}$ words each. Let $E\subset P_0$ and $O\subset P_1$ have the same size $t$. In arm $\theta\in\{0,1\}$ use

$$
(P_\theta\times\{0\})\ \cup\ ((E\cup O)\times\{1\}).
$$

Arm A has $\theta=0$. Align the flag-zero faces by $x_1,\ldots,x_{q-1}$ and align the common faces identically. Omitting any coordinate of $x$ makes the counts identical with labels. On all $x$ coordinates alone there are $t$ doubletons and $R$ singleton cells under either arm. Reading all regular bits and the flag gives only singletons. Thus all profiles agree. In the design below the all-zero word and the last unit vector both occur at flag one. These old ties split on purchasing $x_q$.

### A small dominating set on one side

Let $d=\lfloor\log_2 q\rfloor$ and $t=R/2^d$. Assign a $d$-bit label to each coordinate of $x$. Include every possible label. Reserve the last $d+1$ coordinates for the $d$ unit labels and the zero label in that order. Use any repeated labels needed to fill the earlier positions.

Let $E$ consist of the even words for which the XOR of labels at positive coordinates is zero. For every assignment outside the reserved positions, exactly one setting of their $d$ unit bits gives the required label and exactly one setting of the last bit makes parity even. Thus $|E|=t$. Every odd word has a neighbor in $E$ since one can flip an index bearing the word's current XOR. This uses the elementary parity-check covering construction from [Hamming's error-correction work](https://doi.org/10.1002/j.1538-7305.1950.tb00463.x). The proof needs only the stated coverage and count.

### A small neighborhood on the other side

For $q\ge5$ take $h$ to be the largest positive odd integer with $dh\le q-d-1$. Use $d$ disjoint blocks of $h$ coordinates outside the reserved positions. Include in $O$ exactly the odd words with a strict majority of zeros in **every** block. There are $t$ because each condition halves the count and the final parity bit is free. The unit vector in the last position belongs to $O$.

Write $\Gamma(O)$ for all even neighbors of $O$. An even word satisfying all block conditions can flip an unrestricted bit to reach $O$. A word violating the conditions must fail in exactly one block, with exactly $(h+1)/2$ ones there. Flipping one of those ones suffices. Hence
$$
|\Gamma(O)|=t(1+d\beta_h),\qquad \beta_h=\binom{h}{(h+1)/2}/2^{h-1}.
$$
This property uses none of the reserved coordinates, so exactly a $2^{-d}$ fraction of the even words in that neighborhood belong to $E$.

At $q=4$ keep the same labels and let $O$ have its first two bits zero. Here $E=\{0000,1111\}$ and $O=\{0001,0010\}$. There is exactly one even word outside $E\cup\Gamma(O)$.

## Which records give a proof?

A transcript on a subset $J$ is consistent with all rows whose projections differ from it in at most one position. Its order is immaterial since the same observed bits induce the same choices. A shorter successful path can be extended by unused tests. Consider the subsets of $q$ measurements.

* **Read the flag, omit one bit of $x$.** At flag zero, every word on the remaining $q-1$ positions occurs. A zero flag observation has many possible explanations. For a one flag observation, the flag-zero row with the same projected word is still possible. Another explanation at flag one exists. Complete the observed partial word to odd parity and take its neighbor in $E$. The projected distance is at most one. No record works.
* **Read $x$, omit the flag.** An observed word of the other parity has $q$ neighbors of the active parity. A word of the active parity has exactly its own flag-zero row nearby, plus any common rows at distance at most one. In B every such word has a neighbor in $E$. In A precisely the words outside $E\cup\Gamma(O)$ of even parity succeed. A successful row must have no error on a purchased test.

A fixed design reading $x$ attains everything any adaptive policy can achieve. In A the number of successful clean records for $q\ge5$ is
$$
s=(1-2^{-d})(R-t(1+d\beta_h)).
$$
In B there are none. The clean difference is $s/(R+2t)$. With corruption probability $\epsilon$ multiply this by $1-\epsilon q/(q+1)$ since an error in the unused flag does not matter. This result concerns at most $q$ purchases. A larger budget changes the question.

By the central binomial bound $\beta_h=O(1/\sqrt{h})$, so $d\beta_h\to0$. Consequently the clean gap is $1-(4+o(1))/2^d$. When $q=2^d$, the leading constant is four.

## An upper bound for any matched pair

View the support difference as a function $D$ on $\{0,1\}^m$, taking values in $\{-1,0,1\}$. Vanishing low-order marginals make all coefficients of the parity basis of degree at most $m-2$ zero. Indeed, the inner product with a parity on those coordinates is a signed sum of their marginal counts. Multiply $D$ by full parity. This leaves only the constant and individual sign coordinates, an affine function with the same three possible values. The coefficient of the changed coordinate vanishes because the remaining $m-1$ coordinates agree with labels.

Every nonzero sign coefficient has magnitude at least $1/2$ by comparing opposite endpoints of an edge. The sum of their magnitudes is at most one. Strict refinement requires some zero of $D$ since an old tie uses both full words in both arms. If $D$ is nonzero, up to flipping bits and exchanging arms the two possibilities are a half plus half of a single sign, or a half of each of two signs. The first is the flag construction above with arbitrary common set on the other face. Its two parity counts there must be equal by the $q$-test profile omitting the flag.

### Single flag

For **clean** records including the flag in the $q$ purchases, the projected flag-zero face is full. Every flag-zero row has a neighbor and every flag-one row has an opposite-flag explanation. The only useful clean design is therefore to read $x$. Clean successes in A and B are
$$
R-t-y,\quad R-t-z,\qquad y=|\Gamma(O)\setminus E|,\quad z=|\Gamma(E)\setminus O|.
$$
Exchange the arms to have $z\ge y$. In the $q$-regular cube the number of edges from $E$ to $P_1\setminus O$ and from $O$ to $P_0\setminus E$ is the same, namely $qt$ minus the edges between $E$ and $O$. Hence $z\le qy$ and $z\le\min(qt,R-t)$. The gap is at most
$$
(1-1/q)\,\frac{\min(qt,R-t)}{R+2t}\le\frac{q-1}{q+3},
$$
where the maximum of the real relaxation occurs at $t=R/(q+1)$.

### Two flags

The diagonal flag pairs 00 and 11 carry one varying row per remaining word $x$ of length $m-2$, choosing 00 or 11 by parity and interchanging them in the other arm. Common rows lie at 01 or 10. Each common row has a diagonal neighbor with the same $x$ and cannot be certified cleanly. The same holds for a diagonal row with any common row at its $x$.

Omitting an $x$ coordinate leaves a diagonal competitor within distance one. Flip that coordinate and another $x$ coordinate to preserve the diagonal flags. Thus one should read all of $x$ and one flag. In that projection, all different diagonal rows are at distance at least two. For an $x$ without a common row, the only possible blockers are common rows at neighboring $x$ words whose retained flag equals the diagonal value. There is a usable choice of flag exactly when those neighbors contain at most one off-diagonal type. This criterion is invariant when 00 and 11 interchange. Reading $x$ first allows that choice independently at every $x$. The optimal clean scores agree.

### Uniform random corruption

For any nontrivial pair in the single-flag case all successful purchases of $x$ alone require no measured error and a clean-eligible active row. When omitting one coordinate of $x$, an observation with flag zero has many flag-zero explanations. A successful record must show flag one. The unique flag-zero completion of the purchased $x$ bits to the active parity is always possible. Success requires the absence of a common row within projected distance one. In particular this active row would qualify as a clean success on the full $x$ projection, since omitting a coordinate cannot increase distance. The error must have occurred in the flag. Thus reading $x$ already recovers every case recoverable by any policy. Its expected score is the optimal clean coverage times $1-\epsilon q/(q+1)$.

In the two-flag case, omitting an $x$ coordinate leaves two diagonal explanations for every off-diagonal observation. For a diagonal observation both the matching remaining $x$ prefix and any one-coordinate neighbor extend to the observed flags at distance at most one. Omitting a flag projects the diagonal rows onto a full parity half of the $q$ coordinates read. A record of opposite parity has $q$ diagonal explanations. A success must therefore have no measured error and must certify a diagonal row. For any completed tree this amounts precisely to a clean success and either no error or an error at the single unmeasured position. Padding early stops is harmless for validity. The optimal expected score again scales by the same factor. Identical supports have zero gap. This proves the exact formula for the maximum gap.

## The leading constant at all widths

The simple generator attains the sharp leading constant on powers of two. The following existence argument removes that restriction. The [covering theorem of Kabatiansky and Panchenko](https://www.mathnet.ru/eng/ppi717) gives a dominating set of size $t=(1+o(1))R/q$ in the $(q-1)$-cube, where domination means distance at most one to some member. See also [Theorem 6.1 in the hypercube domination analysis](https://people.math.sc.edu/griggs/Spanning20190530.pdf#page=8). Translate to include zero and append an even parity bit to each member to form $E$. Every odd $q$-word has a neighbor in $E$. For a prefix already in the set, flip its parity bit. Otherwise the prefix can be corrected in one bit without changing the final bit.

For $O$ use $B=\lceil 2\log_2 q\rceil$ disjoint blocks of equal largest odd size at most $(q-1)/B$ in the first $q-1$ coordinates, for sufficiently large $q$. Partition the odd words by their $B$ majority signs. Each part has $u=R/2^B=o(t)$ words. By the same counting argument as above, each neighborhood has size $u(1+B\beta_h)$ with $B\beta_h=o(1)$. Include the all-zero majority part, then enough other parts to reach $t$ words. Trim the last part to size while retaining the last unit vector. Thus $|\Gamma(O)|\le (t+u)(1+B\beta_h)=(1+o(1))t$. The second arm still admits no certificate. The first certifies at least $R-(2+o(1))t$ clean records among $R+2t$. This yields $G_q\ge1-(4+o(1))/q$ for every sufficiently large $q$. The upper bound finishes the limit. The proof uses the established radius-one **covering** result only.

## Checks and interpretation

* [Generator and exact formula](../probefork/tolerance.py)
* [Enumeration by projected word, including possible false readings](../tools/check_tolerance.py)
* [General one-error oracle and collision verifier](../probefork/robust.py)

The exponential examples are mathematical witnesses. The formula evaluates their sizes without generating the full system. The executable examples remain small. No claim about the frequency of such designs in a laboratory follows from this result.

## Small exact maxima

An [independent finite enumeration](../tools/boundary/README.md) maximizes the clean gap at four and five purchases. The two-flag case is excluded by the preceding proof. These are deliberately different examples from the formula-based family.

| Purchases | CLI name and order | Rows | Clean successes A | Clean successes B |
| ---: | --- | ---: | ---: | ---: |
| 4 | `tolerance-max --order 3` | 12 | 2 | 0 |
| 5 | `tolerance-max --order 4` | 22 | 5 | 1 |
| 5 | `tolerance-zero --order 4` | 24 | 4 | 0 |

The last row maximizes the difference subject to a zero in B. To generate one of the instruments, use the following commands. The probability printed by `robust` uses a 10% chance of an error, with the soundness requirement unchanged.

~~~sh
python -m probefork construct tolerance-max --order 4 > instrument.json
python -m probefork robust instrument.json --budget 5 --arm left
python -m probefork robust instrument.json --budget 5 --arm right
~~~
