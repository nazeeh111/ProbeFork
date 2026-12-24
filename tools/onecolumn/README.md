# How much can a single sensor change?

In noiseless binary diagnosis an agent with the better sensor can certify **every row** while one with the other can certify only half, up to a term tending to zero. The two instruments agree on the profile of *every* fixed batch, including the unaffordable batches. They also agree on labeled counts through an arbitrarily high order. Only one binary test differs.

The bound does not use a product of independently changed sensors. Several blocks jointly determine a **single** changed bit. There is no cost for switching between blocks. The budget is exactly $\log_2 N$ purchases where $N$ is the number of equally likely rows. A certificate identifies the whole row.

The [named construction](named.md) also preserves which **individual cases** each fixed batch isolates. There the first instrument certifies a fraction approaching one and the difference approaches one half, the largest possible under that additional match. Its small number of doubled guard rows makes the finite budget and population different from the perfect-tree example below.

The unrestricted upper bound below leaves a gap between one half and two thirds when the names can change.

## Upper bounds for all budgets

Assume uniform weights and distinct complete words in each arm. Let $V_A,V_B$ be the maximum numbers of certified rows under a common hard budget. Let $e$ be the single test with different predictions. Neither upper bound needs matched profiles.

* **For arbitrary row names**, $3V_B\ge 2V_A-N$. In particular, $|V_A-V_B|\le 2N/3$.
* **If every fixed subset isolates exactly the same names**, $2V_B\ge V_A$. In particular, $|V_A-V_B|\le N/2$.

For the first claim, take an optimal A tree. Fix a single answer to $e$ everywhere in it and contract these nodes. For at least one choice at least $V_A/2$ successful leaves remain nonempty. The subtrees in this count had disjoint paths in A and still have disjoint paths in the contracted tree. Purchase their ordinary tests on B. A leaf that never needed $e$ is still a singleton. At every other retained leaf spend the saved purchase on a best remaining splitting test, or stop if already certain. With $s$ candidates at that leaf this certifies at least $(4-s)/3$ cases. For $s=1$ the case is solved, a pair separates, three give at least one singleton, and the bound is nonpositive thereafter. The sum of all these $s$ is at most $N$. This gives the first inequality, and exchanging A and B gives the absolute bound.

For the named claim, actually purchase $e$ whenever called for. Give the A tree a fair guessed answer in place of this reading for planning purposes. Keep the original reading to verify the evidence. On an A-certified row the same set of tests as in A is purchased with probability at least $1/2$. That set still certifies the row by hypothesis. The expectation is a lower bound for the best deterministic tree. The same reasoning gives $2^{-d}$ retention if there are $d$ changed binary tests and the named condition holds. It also allows nonuniform priors, with counts replaced by probability mass.

## Construction

Choose $L\ge1$ and an odd integer $R\ge3$. The unknown row consists of independent fair bits.

* One bit $u$ chooses which of two groups of measurements reads a bank of data correctly.
* There are $L$ blocks. Block $i$ has four strings of $R$ address bits each and one bit $y_i$.
* The bank has $L+1$ strings $w_0,\ldots,w_L$ of $R$ bits each. Let $z_i$ be the majority of $w_i$ for $i>0$. Let $t$ be the majority of $w_0$.

Thus $b=\log_2 N=1+(4R+1)L+(L+1)R$. The whole bank is part of the diagnosis. All tests are deterministic, single-use and cost one. The number of tests is $m=1+(4R+5)L+2(L+1)R$.

**Addresses.** Each address bit can be bought directly. Within one block let the four majorities of its four address strings specify $a\in\mathbb Z/4$, $\ell\in\{1,2\}$ and $c\in\{0,1\}$ in this order, with two bits for $a$. They are independent and uniform. Write $h$ for the parity of the $4R$ actual address bits.

**Five local tests per block.** Suppress the index $i$. Use the sets

$$
D_0=\{a,a+1\}, \qquad
D_1=
\begin{cases}
\{a+2\}& c=0,\ \ell=1,\\
\{a,a+1\}& c=0,\ \ell=2,\\
\{a+1,\ldots,a+\ell\}& c=1.
\end{cases}
$$

All positions are modulo four. One test reads $y\oplus z$. Four tests, indexed by $j\in\mathbb Z/4$, read $y\,{\bf1}[j\in D_z]$.

**Bank.** For each bit $w$ in the bank, two labeled tests $v=0,1$ are available. Test $v$ returns $w$ if $v=u$ and $t$ otherwise. We call those groups the correct and incorrect banks. The agent has no advance access to $u$.

**The one changed test.** The alternatives in A and B are
$$
e_A=u\oplus\bigoplus_{i=1}^L f_i,\qquad
e_B=u\oplus\bigoplus_{i=1}^L g_i,\qquad
f=h\oplus c y,\qquad g=h\oplus1\oplus(1-c)y.
$$

In both settings all complete rows are distinct. The addresses are read out, $y$ is the logical OR of the four membership tests, then the last test determines $u$, and the correct bank recovers its data. With the last test deleted the values $u=0,1$ remain indistinguishable if the whole bank is constant. These are actual refinements. The two alternatives are neither identical nor global complements, since their XOR is $\bigoplus_i(1\oplus y_i)$.

**Perfect strategy in A.** Read all address bits and the upgraded bit. In each $c=1$ block read position $a+1$, obtaining $y$ regardless of $z$. In each $c=0$ block read $y\oplus z$, since $f=h$ needs no knowledge of $y$. This gives every $f_i$ and hence $u$. Read every bit of the correct bank and finish computing $y_i$. This uses exactly $b$ purchases.

## Fixed profiles agree

A profile lists the positive cell counts without the labels of the answer words. The test subset itself is indexed. A stronger identity, keeping labels, holds through order $4R$.

Fix any subset of address and local tests in one block. For each possible response $r$ and fixed $z$, count the compatible pairs of addresses and $y$, obtaining $n_z(r)$. Sum $(-1)^f$ over those pairs, obtaining $p_z(r)$. Use $q_z(r)$ for $(-1)^g$.

The multiset, over $r$, of $(n_0,n_1,p_0,p_1)$ is identical to the one with $q$ in place of $p$, where the last two entries can be negated **together**. If any address bit is missing, the two arrays even agree on each labeled cell with signs intact. Indeed, $f=g$ when $y=1$. At $y=0$ the local answers depend only on $z$ and the sign difference cancels on flipping a missing address bit.

Suppose instead all addresses are purchased. Fix the subset $J$ of membership tests. If any gives one, then $y=1$ and nothing changes. Otherwise the remaining possibilities for $y$ are zero and, when $J\cap D_z=\varnothing$, also one. This statement is made before considering the optional test $y\oplus z$, which then filters the possibilities in the same way in either arm. For $y=0,1$ the signs of $f$ apart from the common $(-1)^h$ are $(1,(-1)^c)$. For $g$ they are $(-1,(-1)^c)$. Thus it suffices to exchange $c=0,1$ at fixed pair of indicators $({\bf1}[J\cap D_0=\varnothing],{\bf1}[J\cap D_1=\varnothing])$. Their joint distribution agrees between these groups. Indeed each of $D_0$, $D_1$ and $D_0\cup D_1$ has the same distribution separately. In the last case its length is uniformly two or three, and its initial position is uniform.

For several blocks use the resulting bijection of response cells independently in each block. Now fix any selected bank measurements and their answers. For underlying bank strings and $u$ compatible with these answers, the ordinary count for a given tuple of block responses is the product of the $n_{z_i}$. Its signed count with respect to $e_A$ is $(-1)^u$ times the product of the $p_{z_i}$. Sum both expressions over all compatible strings and $u$. On the matched tuple of responses in B the ordinary count agrees and the signed count agrees up to one common sign independent of $u$ and the bank. Hence the two extension counts upon buying $e$ agree as an unordered pair. This proves equality for every fixed subset. If $e$ is purchased in a batch of size at most $4R$, every block is missing at least one address bit and the counts agree with their labels too.

## Why B is limited

Write

$$
q_R=2^{1-R}{R-1\choose (R-1)/2}\le R^{-1/2}.
$$

For the inequality, square the product formula for $q_R$ and use $(2j-1)^2/(2j)^2\le(2j-1)/(2j+1)$ on each factor. We prove that the success rate of **any** adaptive B policy is at most

$$
(18L+2)q_R+(1+q_R)^2
   \left(\frac12+\frac32(11/12)^L\right).
$$

Take $R=(2L^2+1)^2$, for example. Both the labeled order and the budget grow. The bound tends to one half. A blind guess of $u$ also achieves nearly one half. In fact, after reading all addresses, the guessed bank, the local $y\oplus z$ tests and $e_B$, a nonconstant bank record proves the guess was correct. The probability of that event with the correct guess is $(1-2^{1-(L+1)R})/2$.

### Accounting for purchases

Call a string's margin the absolute difference between its numbers of zeros and ones. Outside an exceptional set, all address margins are at least five and all bank margins at least three. A single binomial atom has probability at most $q_R$, so the exceptional probability is at most $(4\cdot4L+2(L+1))q_R$.

On each nonexceptional successful path every bit of the correct bank must be purchased. Changing an unbought bit preserves all majorities, the upgraded answer and even all incorrect bank readings. This would give a second row explaining that path.

There are also $4LR$ address bits and $L$ local $y$ bits. Count one omission for each address bit left unread, and one for each block in which no local test is bought. Without $e_B$ even one omission permits an indistinguishable row by flipping that bit. With $e_B$ at most one omission is possible. With two omissions, some one of the two flips or their combination keeps $e_B$ fixed, since the majorities are preserved even by two flips and the remaining formula is affine in those bits. All other purchases on the path give the same answers. This is again a contradiction.

At least $(L+1)R+4LR+L=b-1$ purchases have therefore already been charged, including $e_B$ when needed to offset an omission. At most one incorrect bank test and at most one extra local test beyond the first in any block can occur. Their combined allowance is one. In particular the majority label of the first three bank purchases must equal $u$. A guess of $u$ can be read off just before the third bank answer.

### The first two bank answers

Condition on the private coins of a policy. Reveal to the analyst all addresses and $e_B$ at the beginning. This only exposes variables for the analysis. In a comparison process replace the first two bank answers by independent fair bits, keeping all other answers genuine, and stop just before the third bank answer. Stop also on a path that exceeds one extra local test or ends earlier. Any decision to stop too early or exceed this allowance counts as a failed guess.

For any transcript with the majority guess correct there is at most one incorrect bank among these first two purchases. We can compare the transcript likelihoods conditional on the addresses, $y_i,z_i$ and $u$. In the real process two correct purchases from different strings have joint likelihood at most $(1+q_R)^2/4$. For the same string two distinct positions give at most $(1+2q_R)/4$. Indeed conditional on a majority, a bit expressed as a sign has mean equal to the majority sign times $q_R$, by changing it when the other bits tie. The product of two distinct signs has conditional mean zero by simultaneous complementation. The string $w_0$ has no prescribed majority, so its raw bits are independent and fair. A single incorrect purchase reads its fair majority $t$. If the other purchase reads from $w_0$ it agrees with $t$ with probability $(1+q_R)/2$. Otherwise it is independent of $t$ under this conditioning. Thus the same likelihood bound holds in every case.

On a fixed transcript each chosen coordinate is fixed, so adaptivity does not change this pointwise bound. Summing over transcripts, the true probability of a correct guess within the allowance is at most $(1+q_R)^2$ times its probability in the comparison process. No conditioning on the nonexceptional set is used in this comparison.

### The hidden parity in the comparison process

Given the addresses and $e_B$, the pairs $(y_i,z_i)$ are still independent and uniform, since $u$ was an independent fair bit. Each answer before the guess now constrains just one block or is independent noise. Conditional on a particular transcript the block distributions still factor. The value of $u$ is a known offset XOR the $y_i$ for which $c_i=0$.

In a block with $c=0,\ell=1$, the sets $D_0,D_1$ are disjoint. With at most one local query, the posterior absolute bias $|\mathbb E[(-1)^y\mid\text{record}]|$ is at most $1/3$ whenever the actual $y=0$. The optional parity $y\oplus z$ alone gives zero bias. A membership test is either constant or tests one of $(y,z)=(1,0),(1,1)$. A zero answer in the latter test leaves three equally likely pairs with two zeros for $y$.

Let $X$ count blocks with $c=0,\ell=1,y=0$. On any transcript reaching the guess with the allowed queries the absolute bias of $u$ is at most $3^{1-X}$, by multiplying the conditional biases and allowing one exceptional block. This inequality holds for every hidden assignment compatible with that transcript. Before observations, $X$ is binomial with parameters $L,1/8$. Averaging the bound, and dropping the indicator for reaching the guess, gives expected bias at most $3(11/12)^L$. The probability of a correct guess is at most one half plus half this bias bound. Combining with the bank comparison and the exceptional probability proves the displayed inequality.

## Scope

The construction does not assert that the identifying subsets of a particular named row agree. It is a noiseless result. The error-aware constructions, trials with training and the domain generators in the main benchmark answer separate questions. The large example is specified mathematically by its short rule. It does not require learning or storing a table with exponentially many rows.

## Reproduce the checks

From the repository root, use Python 3.11 or newer. All programs below are local. They need only the standard library and, for `--oracle`, the repository's simulator.

~~~sh
python -BS -m unittest tools.onecolumn.test_onecolumn
python -BS -m tools.onecolumn --check
python -BS -m tools.onecolumn.named --check
~~~

To add the exact planning checks, use

~~~sh
python -BS -m tools.onecolumn --check --oracle
python -BS -m tools.onecolumn.named --check --oracle
~~~

The [perfect-tree checker](audit.py) compares a bit-level implementation to [a separate response program](bank.py). It verifies the local counting identities at lengths one and three, the bank likelihood calculation at odd lengths three through eleven and the A decoder on selected larger rows. At one block and length one it checks all 256 truths and all 16,384 indexed subsets. **Both** arms certify 256 cases at this smallest size. The tiny model tests matching and decoding. Only the analytical bound supports the asymptotic gap. [Complete record](evidence.json)

The [named checker](named.py) evaluates the finite constants with rational arithmetic, checks fallback polynomial positions and runs a reduced example through all 262,144 subsets. It also tests that removing guards can violate the match. See [the named proof](named.md) for the separate model and its assumptions.

To try the perfect-tree model on one implicit row, use

~~~python
from tools.onecolumn import BankPair, bound

pair = BankPair(blocks=3, length=9)
row = 1957739
probes = []


def ask(j):
    probes.append(j)
    return pair.read(row, "A", j)


assert pair.decode_a(ask) == row
assert len(set(probes)) == len(probes) == pair.budget
assert bound(BankPair(128, (10**7 + 1) ** 2)) < 0.501
~~~

The integer row labels and public test order are documented in [bank.py](bank.py). Materialize the smallest table with `BankPair(1, 1).table("A")`. The asymptotic dimensions are far too large to enumerate. The bound calculator does not enumerate these dimensions.
