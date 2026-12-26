# One unknown count and many local messages

Fix a purchase budget $h\ge3$ and a winner resolution $0\le r\le h-2$. Use distinct complete binary response words with a uniform prior. Give the labeled counts on every $(h-1)$-batch, and the counts of winners on each $h$-batch grouped by their readings on every $r$-subset. A local encoder sees this report and its own $h$-batch count table. Fix addresses and lengths from the public report, or require prefix-free local codes.

**Theorem.** There are width-$m$ families for which determining just the optimal adaptive count requires $\Omega_{h,r}(m^{h-r})$ total local bits in the worst case. The families have a common initial report and just **two** possible optimal counts. One bit from a central encoder would suffice under this promise. For $r=0$ this gives a sharp exponent $h$, since each batch always needs at most two bits. For $r=h-2$ the lower bound is quadratic.

In the construction below every individual local bit can be made pivotal by changing a single column by name. Its lower-bound pairs agree on all but a single $h$-batch table. This claim is stronger than adding up separate worst-case examples, since they all have the same initial report and the same first setting.

## Construction

Write $n=r+1$ and $t=h-n$. Choose $p>t$ and $K\ge1$.

* A selector $\alpha$ takes any $t$ of the $p$ option tests. There are $S=\binom{p}{t}$ selectors.
* The context comprises $K$ disjoint blocks of $n$ tests each. Write $y_j$ for block $j$ of a full context word $y$.
* The tag consists of $a=\max(t,\lceil\log_2(S+1)\rceil)$ header bits, $n+1$ private bits and a parity bit. Set $b=a+n+2$ for the total tag width. Assign each selector a distinct nonzero header.

The total width is $m=p+nK+b$. The setting is a matrix $d\in\{0,1\}^{S\times K}$. Let $P$ denote bit parity, and let
$$R_\alpha=\{y:P(y_j)=d_{\alpha j}\text{ for every }j\}.$$

Use the following three disjoint kinds of names.

1. **Background.** Take every context, every option vector with at most $t-1$ ones, and every even-parity tag.
2. **Baseline.** For each $\alpha$, set the options in $\alpha$ to one and all others to zero. Repeat the same word $w\in\{0,1\}^n$ on every context block. Take one name for each $w$. Use a fixed odd tag with zero header.
3. **Variable.** For each $\alpha$ take every possible assignment $\sigma$ to the options in $\alpha$, with all unselected options zero. If $P(\sigma)=P(1^t)$ use all contexts in $R_\alpha$. Otherwise use all contexts in its complement. In either case take all odd tags with the header of $\alpha$.

All response words are distinct. The population is
$$
 N=2^{nK+b-1}\sum_{i=0}^{t-1}\binom{p}{i}
       + S\,2^n + S\,2^{t-1+nK+n+1}.
$$
Indeed each context appears in the variable part at precisely half the assignments $\sigma$. Flipping one digit $d_{\alpha j}$ changes just one column by name. On the variable names of $\alpha$ reverse the first test of block $j$. This sends $R_\alpha$ and its complement to the respective new sets.

## The common report

On the variable names of $\alpha$, omitting any one selected option cancels the dependence on the whole row $d_\alpha$. Pair assignments to the options differing just there. Their context lists are complements. If all $t$ options are measured then at most $n$ more tests remain. On a proper subset of each block the context marginals of $R_\alpha$ are uniform, independently of $d_\alpha$, and the same holds on its complement. Tags and unselected options add no dependence.

Thus a change in digit $d_{\alpha j}$ can affect just one $h$-batch table, on $\alpha$ and all of block $j$. Denote this batch by $J_{\alpha j}$. All labeled counts through order $h-1$ agree.

On $J_{\alpha j}$ the only winning patterns have all options positive and $P(y_j)\ne d_{\alpha j}$. Indeed any pattern with fewer positive options admits many background names. On all-positive readings only the baseline and variable names of $\alpha$ can remain. One baseline word fits any $y_j$, and the variable names add more exactly at parity $d_{\alpha j}$. Every grouping by $r=n-1$ readings omits at least one bit of $y_j$, hence gives the same winner counts. This proves both the common public report and the strict local dependence. A local encoder can read the digit from which of the two parity halves wins.

## Exact adaptive counts

Consider any successful path at budget $h$.

* It must have recorded $t$ positive options. Otherwise the vector setting just the positive options to one, any compatible context, and at least two even tags are compatible background names. Indeed $b\ge h+2$ and at most $h$ tag bits have been read.
* Those options specify a single selector $\alpha$. At most $n$ purchases remain outside them. A variable name can never be isolated, since it has $n+1$ unconstrained private bits and a single determined parity bit. At most $n$ observed tag bits leave at least two such names.
* Isolating a baseline name requires observing all $n$ coordinates of its repeated word. This leaves no purchase for any other option or any tag. If the readings span multiple context blocks, each block is incompletely observed, hence the readings extend to a member of $R_\alpha$ and the baseline name still has competitors.

Consequently a successful path measures exactly $J_{\alpha j}$ for some $\alpha,j$, with all positive options and the indicated winning parity in block $j$. All successful paths use the **same block**. Before any context query their answers can only be positive options. The first context query thus occurs at the same node for every successful path and fixes the block. Two successful paths must diverge on a context bit, so their context words in that block are distinct.

If every column of $d$ is constant, at most $2^{n-1}$ context words can succeed. Buying a fixed block and a fixed selector attains this. If some column is nonconstant, buy that block first and then a selector giving the opposite parity. This attains the upper bound of $2^n$. Randomized policies cannot improve either maximum.

## Communication

Start with all digits zero. Flipping any one digit changes the optimal count and only the corresponding $h$-table. Therefore every one of the $SK$ local encoders for these batches must distinguish two inputs. A prefix-free local code then needs at least one bit on the all-zero setting in each such field. Conversely one bit per field is sufficient on this promise. The same lower bound applies to deterministic adaptive requests for local bits, since on the all-zero transcript every one of those fields must be consulted.

Taking $p=tnL$ and $K=L$ gives $SK=\binom{tnL}{t}L$ and $m=n(t+1)L+O_h(\log L)$. The ratio $SK/m^{h-r}$ tends to $t^t/[n(t+1)^{t+1}t!]$. Extra constant tests allow any sufficiently large width. Such a test merely reduces the number of parity inputs measured in any $h$-batch that includes it. This proves the asymptotic claim. The result concerns exact counts, with the number of successfully diagnosed names bounded at fixed $h$. The fraction of the population they represent tends to zero.


## Polynomial-sized version

The exponential population in the preceding display makes exhaustive small examples simple. It is unnecessary for the lower bound. Restrict to the all-zero matrix and the $SK$ single-digit flips. The same number of local bits is needed under this smaller promise. The following variant has $N=O_h(m^h)$.

First construct a set $R_0$ of at most $O_n(K^{n-1})$ contexts of block parity zero, uniform on every projection of at most $n$ positions containing no full block. For $n=1$ take the all-zero word. For $n\ge2$ assign a vector of binary coefficients of length $D$ to each coordinate. In each new block choose $n-1$ coefficients so **every nonempty sum** differs from every sum of at most $n-1$ individual coordinates in earlier blocks. Greedily selecting one vector at a time rules out at most
$$
 2^{n-2}\sum_{q=0}^{n-1}\binom{nK}{q}
$$
choices, since a forbidden vector is an earlier-block sum plus some subset of the new vectors already chosen. Take $D$ minimal with $2^D$ exceeding this bound. The last coefficient in the block is the sum of its predecessors. Thus any nonempty proper subset sum in this block is a nonempty sum of its first $n-1$ vectors. Taking the last block represented in a putative dependence proves that any allowed collection of at most $n$ coefficients is independent. Evaluate the corresponding binary linear forms on all binary $D$-vectors, keeping distinct output words. This is a linear image, so each output has the same number of preimages. Consequently the required marginals are uniform.

Let $R_j$ reverse the first coordinate in block $j$ of every word of $R_0$, and put $U=\bigcup_{j=0}^K R_j$. These sets are disjoint by parity. For every selector use $R_0$ or $R_j$ according to its row of digits, with complements **relative to $U$** on the opposite option parity. The omitted-option argument gives the same $U$ in all cases. Every allowed proper projection of a block has the same counts in every $R_j$, even jointly with partial readings of other blocks up to total order $n$. The projection onto a single full block contains every pattern of that block's designated parity. Flipping a digit from the all-zero setting swaps $R_0$ with $R_j$ by one coordinate and fixes every word outside $R_0\cup R_j$, even in the complementary lists. The naming thus still needs only one column change.

Finally use $a$ header bits and $h+2$ suffix bits. Assign odd suffixes to the variable names (all choices) and the baseline (one fixed choice), with headers as before. For nonzero header $\alpha$ put background names at every context in $U$, every proper subset of the selected options and every even suffix. At header zero put background names at every repeated context, every option vector of weight less than $t$ and every even suffix. A feasible history with fewer than $t$ positive options admits at least two background names. Start from any survivor, keep its context and header, set the options to just the observed positives, then choose even suffixes consistent with the readings. Once all $t$ positive options have been observed at most $n$ suffix tests remain, so no variable name can be isolated. All other proofs carry over. There are $S=O(m^t)$ selectors and $|U|=O(K^n)$ contexts, giving the asserted population bound.
