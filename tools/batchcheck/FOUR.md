# All four local tables can have different global optima

The [narrower construction](NARROW.md) now settles the threshold at three spare tests and budget four. This alternative construction gives a direct counting formula for larger budgets.

At each budget $h\ge6$ the four alternatives in the two-bit regime of [the threshold](THRESHOLD.md) can even have **four distinct optimal adaptive success counts**. This second construction has width $2h-1$ and a larger population. The simpler three-value example suffices for the lower bound of two bits and has a larger probability separation.

Let $a=\lfloor h/2\rfloor$, $b=h-a$, so $b\ge a\ge3$. Split the $h$ primary bits into words $u,v$ of lengths $a,b$. Write $P$ for parity valued in zero and one. There are two groups of auxiliary tests, called tags, of lengths $b$ and $a-1$. Tags below are integers encoded least significant bit first in the stated lengths.

## Four tables with common reports

The core label set comprises all $T=2^{h-3}$ pairs of even-parity tags. Fix any one ordering of these labels. For $d\in\{0,1,T-1,T\}$ include the first $d$ labels at every primary word with $P(u)=P(v)$ and all remaining labels at words with the opposite relation. Each label occurs on exactly one full parity half of the primary cube.

For every word with $P(u)=1$ add exactly one row with the following label, independent of $d$.

| Type | Condition | First tag | Second tag |
| --- | --- | ---: | ---: |
| L | $u=1,v=0$ | 2 | 0 |
| R | $u=2,P(v)=0$ | 2 | 1 |
| Default | Every other such word | 1 | 0 |

All words are distinct. There are $N=(T+1)2^{h-1}$ rows. Name core rows by the label and all primary bits except one designated bit of $v$. Additions use the same names throughout. Only the designated bit can change.

Every projection missing any one primary bit gives the same counts, since each core label fills the omitted bit uniquely and all other rows agree. Thus all $(h-1)$-set counts agree, and only the all-primary $h$-batch can have different counts. Its counts at $(u,v)$ are
$$
 P(u)+d\,1_{\{P(u)=P(v)\}}+(T-d)\,1_{\{P(u)\ne P(v)\}} .
$$
For the four values of $d$ in increasing order, the winners have $(P(u),P(v))=(\alpha,\beta)$ equal to $(1,1),(0,0),(0,1),(1,0)$ respectively. Each set of $F=2^{h-2}$ winners has identical counts upon fixing any fewer than $a$ primary bits. All requested reports for $r\le a-1$ agree.

## Exact scores

The optimal count is
$$
 F+1_{\{\alpha=0\}}+2^{b-1}1_{\{\beta=1\}} .
$$
In particular, with six primary tests the four counts are $20,17,21,16$ out of 288 names. With seven they are $40,33,41,32$ out of 1,088.

For a lower bound start with the low bit of $u$. On its positive answer, learn all of $u$. At $u=1$ when $\alpha=0$, buy the entire first tag. This identifies L because every core first tag is even, all defaults have first tag 1 and R cannot be present. In every other case complete the primary words. On the negative answer, learn all of $v$. When $\beta=1$ and $P(v)=0$ read the whole second tag. This identifies the R name with that $v$. Otherwise complete the primary words. A switch from primary readings to tags never loses a primary winner, and the switching branches collect the stated additions.

## Why no policy can do better

Any path using a tag fails to isolate a core name. With at least two primary bits unmeasured, two primary completions have the given core label. With just one primary bit unmeasured, at most one tag bit is read and $T/2\ge 2$ core labels fit that bit.

For an added row to be identified it must be inconsistent with every core label on the tag tests alone. Any compatible core label would allow a primary completion, since at least one primary test remains unasked on a path using a tag. Excluding all core labels requires reading a whole tag of odd parity. In particular a default or L row needs all $b$ first-tag tests. An R row needs at least $a-1$ tag tests. It also needs at least $b-1$ of the $v$ coordinates to distinguish itself among the R rows, so it can have read at most two coordinates of $u$.

No default can be isolated. For any path compatible with a default, let $p,q$ denote the counts read from $u,v$. To isolate the default requires $p+q\le a$. The number of candidate additions before tag filtering is
$$
 H=2^{\max(0,a-p-1)}\,2^{b-q}\ge2^{b-1}\ge4 .
$$
When $q=b$, there can be just one R and one L to exclude. When $q<b$, at most half the $H$ additions are R. If both L and some R remain possible then $p\le a-2$ as $u=1$ and $u=2$ differ in two positions, so at most a quarter are R. In all cases at least two defaults fit, and their tag answers are identical.

Compare any tree to the policy measuring all primary bits. Pad primary-only early stops. At each first switch to a tag, account for the lost primary winners and all possible tag successes separately in that subtree. These subtrees are disjoint.

If any completely learned parity disagrees with its target, no primary winners are lost. With all $u$ read this prefix cannot yield R. It can only add L if $\alpha=0$ when the $u$ parity is the mismatched one. With all $v$ read a switch cannot isolate L. Indeed it would need $b$ first-tag tests too, which only fit if $a=b$ and no $u$ bits have been bought. In that case at $v=0$ the corresponding R row has the same first tag and survives with L. So a mismatch in $v$ can only add R rows, and only when $\beta=1$. If both groups were completely read there would be no budget to switch.

If there is no mismatch, the number of lost primary winners equals
$$
 2^{\max(0,a-p-1)} M,\qquad M=2^{\max(0,b-q-1)}.
$$
The number of R names compatible with the primary prefix is at most $M$. If $p>2$, none can be isolated and there is at most one L. If $p\le a-2$ the loss is at least $2M$, sufficient to cover all R rows and L together. The remaining case is $a=3,p=2$. An L row and an R row cannot both agree on those two positions since their $u$ words differ in two of the three. Again there is no net gain.

Thus every net gain comes from a mismatched parity prefix. These switches can earn at most the one L name when $\alpha=0$ and the $2^{b-1}$ R names when $\beta=1$. This proves the formula. The [finite independent checker](sharp.py) verifies the report equalities and optima at $h=6,7$. Run `python -BS sharp.py --check` in this directory to reproduce the [receipt](sharp.json).
