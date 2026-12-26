# Many messages with every fixed diagnosis preserved by name

Let $h\ge3$ measurements be affordable and let $0\le r\le h-2$. Give all labeled counts through $h-1$ measurements, and each $h$-batch's winner counts grouped by the readings on any $r$ of its tests. An encoder for a batch can use these common reports and its own count table. Its length is specified by the reports or it uses a prefix-free code. Each full response word occurs once, with uniform prior. An informed reader names the target at submission.

**Theorem.** For fixed $h,r$, computing just the optimal count can force $\Omega_{h,r}(m^{h-r})$ local bits at width $m$. All the instruments can agree on the named diagnoses of every fixed batch, even unaffordable batches. The fixed size profiles agree through $h$. Each individual obstruction pairs instruments differing in one test by name. There is a common first instrument for all obstructions and only two possible optimal counts in the family. Hence one central bit suffices under the same promise. At $r=0$ this proves the sharp worst-case growth rate $\Theta_h(m^h)$ by the two-bits-per-batch upper bound.

## An array with one rare parity per block

Take $n=r+1$, $t=h-n$ and $K\ge3$. Let the context be $K$ disjoint blocks of $n$ bits. Construct a set $R$ of context words with the following properties.

* In any one block every odd word occurs exactly once, and every even word at least twice.
* On any set of at most $n$ coordinates containing no whole block, the counts are uniform and at least two.

For $n=1$ use the $K$ unit vectors. For $n\ge2$, start with the Cartesian product of the even words in each block, of size $M=2^{(n-1)K}$. For each block $j$ take the line in this product where block $j+1$ (cyclically) is the even word 3, all blocks other than $j,j+1$ are zero, and $j$ varies over the even words. The lines are disjoint. Indeed an intersection with the line for $k\ne j$ would require $k=j+1$ and $j=k+1$, impossible for $K\ge3$.

On each line replace the even words in its varying block by the odd ones, reversing one coordinate. The resulting set $R$ has $M$ elements. Each odd word in each block now occurs once, and each even word $2^{(n-1)(K-1)}-1\ge3$ times. Any projection missing at least one position in that block is unaffected by the replacement on that line. Every projection of order $q\le n$ with no entire block therefore has the original uniform multiplicity $2^{(n-1)K-q}\ge2$.

## The instruments

Use $p>t$ option tests. A selector $\alpha$ takes any $t$ of the $p$ options. There are $S=\binom pt$ selectors. The setting is a binary matrix $d$ with one row per selector and one column per block. In a copy $R_\alpha$ of $R$, complement the first coordinate of block $j$ exactly when $d_{\alpha j}=1$.

Add $b\ge h+2$ tag tests. Reserve a distinct odd-parity tag $z_\alpha$ for each selector such that the pairwise Hamming distances are at least four. We can take $b=O_h(\log S)$, as shown below. The instrument has width $m=p+nK+b$.

Use two disjoint kinds of names.

* **Background.** Include every context at every option vector of weight at most $t-1$ and every even tag.
* **Selected.** At $z_\alpha$ the unselected options are zero. For each assignment $\sigma$ to the selected options take the contexts in $R_\alpha$ if its parity agrees with $1^t$, and all contexts outside $R_\alpha$ otherwise.

All complete words are distinct. The number of names is
$$
 N=2^{nK}\left[2^{b-1}\sum_{u=0}^{t-1}\binom pu + S\,2^{t-1}\right].
$$
For a selected tag each context occurs on half the assignments to its options.

## The common report

On the names of one selector, omitting any selected option cancels the dependence on its entire row of digits. Paired assignments differing at that option have complementary context lists. If all $t$ selected options are measured, at most $n$ additional readings remain. A proper subset of each block has uniform joint counts up to this order on both lists. Thus all labeled counts through $h-1$ agree. Flipping one digit $d_{\alpha j}$ can affect only one affordable count table, the $h$-batch $J_{\alpha j}$ comprising $\alpha$ and all of block $j$. The contribution from $z_\alpha$ is then exchanged by reversing a coordinate of that block. Contributions from the other selectors are uniform over the block for each option pattern, because some option of those selectors is omitted. The background is uniform there as well. Consequently the entire table at $J_{\alpha j}$ undergoes the same exchange. This proves matching size profiles through the budget.

Any successful path must read $t$ positive options. Otherwise at least two background names survive. Keep just the observed positive options, take any compatible context, and complete the tag to even parity in at least two ways. Once $t$ positive options have been observed, they specify a unique selector. The only possible tag is now $z_\alpha$, and the possible contexts are $R_\alpha$ before imposing any context readings. A projection onto at most $n$ bits with no complete block has no singleton. Thus every successful path reads exactly $J_{\alpha j}$ for some $\alpha,j$, and the winning patterns are precisely
$$
          \text{all options positive},\qquad
          P(y_j)\ne d_{\alpha j}.
$$
Here $P$ denotes parity and $y_j$ denotes the context answer on block $j$. Any $r=n-1$ readings omit at least one bit of $y_j$, so the winner reports agree.

## Naming and higher-order diagnoses

Identify rows across all settings by a common transport from the zero matrix. At $z_\alpha$ and each adjacent even tag, reverse exactly the context coordinates used to form $R_\alpha$. The distance condition prevents conflicting transports on any even tag. Leave other names unchanged. This maps each setting's words bijectively to the required new words. Flipping one digit changes **only one test by name** under this alignment.

On any batch with $t$ positive options, only one tag can occur and the transformation is common to the whole cell and its preimage. If fewer positive options occur and at least two tag bits are unobserved, every answer has at least two compatible background names in both settings. Otherwise either the tag is fixed or the two possible tags are adjacent. In the latter case any occupied odd tag moves together with its sole even neighbor. With just one occupied tag there is also just one transformation. These cases cover every feasible batch cell. Thus every fixed diagnosis agrees by name at every batch size. The size-profile argument was only through $h$.

## Exact adaptive counts and the communication bound

All successful leaves of a strategy use the **same block**. Before the first context measurement their answers can only be positive option readings. The first context measurement thus occurs at the same node for every successful path and fixes the block. Two successful leaves must diverge on a context reading, so they represent distinct words of this one block.

When every column of $d$ is constant, at most $2^{n-1}$ block words can succeed. A fixed selector and block attain this. Otherwise choose a nonconstant column, read its block and take a selector whose digit differs from the observed parity. This attains $2^n$, the number of possible block words. Randomization cannot improve either maximum.

Starting at the zero matrix, flipping any one digit changes the optimal count but only its own $h$-table. Thus each of the $SK$ local encoders for these tables must distinguish two inputs. Under either length convention it must send at least one bit on the all-zero setting. Conversely each can compute its digit from the winning parity, so $SK$ bits suffice under this promise. The same lower bound applies to deterministic adaptive requests for local bits, since on the zero transcript every such field must be consulted.

Take $p=tnL$ and $K=L$ as $L$ grows. Then $SK=\binom{tnL}{t}L$, $m=n(t+1)L+O_h(\log L)$, and
$$
\lim_{L\to\infty}\frac{SK}{m^{h-r}}=\frac{t^t}{n(t+1)^{t+1}t!}>0.
$$
For an arbitrary sufficiently large width use a smaller construction of comparable size and pad with constant tests. Any batch using a constant test includes fewer than $h$ original variables, so no further local encoder can distinguish the settings. The gap concerns exact counts. At fixed $h$ the success probability vanishes as the populations grow.


## Unequal reporting rules

The proof also gives a packing lower bound when different batches publish different winner marginals. In the construction choose any set $E$ of selector and block pairs. For $(\alpha,j)\in E$ allow arbitrary winner reports on subsets of $J_{\alpha j}$, provided every such subset omits at least one bit of block $j$. Give even the **full** count table for every other $h$-batch. Start at the zero setting and allow as alternatives just the single flips on $E$. Every one of those flips is invisible in the initial report, since at least one parity bit is still free on the affected winners. Each one changes the scalar optimum, since $S>1$. Thus at least $|E|$ local bits remain necessary, and sending just the designated digits suffices on this promise. This is a lower bound for this placement of blocks and selector positions, with no assertion that it maximizes the communication cost under a given reporting rule.

## Short tags

Color the odd $b$-bit words by the bitwise exclusive or of the indices of their one bits. A color class has pairwise distance at least four, since two differing bits have distinct indices. There are at most $2^{\lceil\log_2 b\rceil}$ colors. Thus any
$$
  2^{b-1}\ge S\,2^{\lceil\log_2 b\rceil}
$$
permits $S$ tags by taking a largest color class. One may take $b=\log_2 S+\log_2\log_2 S+O_h(1)$. The order including the second term is necessary for this distance condition. Every selected odd label has $b$ adjacent even labels with disjoint neighborhoods, so $Sb\le2^{b-1}$.

The [finite checks](named.py) enumerate small supports and solve the adaptive trees directly. A [related construction](PRODUCT.md) achieves the same cardinality bound with a population only polynomial in width when full named agreement is dropped. The [common-column version](CONFLICT.md) keeps a single designated changed test for all settings.
