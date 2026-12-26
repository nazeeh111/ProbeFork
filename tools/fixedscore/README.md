# Identical scores in training, opposite decisions in deployment

[Four-sign theorem](../leafproof/README.md) · [Hidden-setting experiment](../../docs/placement.md) · [Training controls](../../experiments/structure/PROTOCOL.md)

A terminal score can be completely specified on every training task and give the correct yes-or-no verdict on **every** deployment cell, yet fail to identify a good experiment. Here two such scores recover all versus none of the public diagnoses available within the budget.

## Statement

An instrument samples one of two settings and one name, independently and uniformly. A public identity requires that all worlds consistent with the transcript have the same name. At most one binary measurement can vary across settings. Write $s$ for the number of consistent worlds and $n$ for the number of their distinct names. In this note divide the smooth score by three throughout, which leaves the maximizing trees unchanged. A leaf's total contribution is

$$
 F_b(s,n)=s\tanh\left(4\left[\frac3s+\frac{2b(s-n)}s-1-b\right]\right).
$$

Take **A** with $b=1$ and **B** with $b=7/4$. These two analytic controls were specified directly.

1. On every experiment where both setting labels have identical response tables, the two scores agree on every possible nonempty cell. This includes arbitrary counterfactual paths and all budgets.
2. Even when the response tables differ, the sign of either score is positive exactly when only one name survives.
3. For every budget $h\ge4$ a matched instrument with $h+2$ tests and $4p+4$ names, $p=2^{h-1}$, has public optimum $p-4$ wins out of $8p+8$ worlds. Every maximizing tree for A achieves this optimum. Every maximizing tree for B achieves **zero**. The difference tends to one eighth in probability. This is an existence result, without a claim that one eighth is an upper bound on arbitrary instruments.

The statement is about maximizing the sums in real arithmetic, including all ties and optional early stops. It also applies to the optimum when forced to split while possible, since the attaining trees do so. It makes no assertion about the trained weights, random exploration or the numerical behavior of extremely large rounded logits.

## A general limit on the loss

Suppose a per-world utility lies strictly between $-1$ and $1$, is at least $\delta>0$ on every successful report and at most $-\delta$ on every failure. Let $P$ be the probability of success of a utility-maximizing tree and $P^*$ the best possible probability, using the same menu and budget. Then

$$
 P^*-P < \frac{1-\delta}{1+\delta}.
$$

Indeed the success-optimal tree earns at least $(1+\delta)P^*-1$ and the utility optimizer earns at most $(1+\delta)P-\delta$. Their order gives the inequality. At least one comparison is strict, since $P^*=1$ and $P=0$ cannot occur together. The argument works for arbitrary prior probabilities and action spaces whenever the optima exist. Head B here has $\delta=\tanh(1)$, so the loss is less than $e^{-2}\simeq 0.13534$. Our two rules differ by nearly 0.125. The last part of this note shows that **the constant factor one in this bound cannot be improved uniformly in the margin**, even with both scores fixed by their values on the training histories up to a single direction.

## Why the scores agree

In training $s=2n$ throughout, leaving only $3/s-1$ inside the square brackets. More generally the features of a Fixed training population identify at most $a$ and $b+c$ in the original three-parameter score, even given every terminal value. At deployment the two signed numerators are $3-2n$ and $3-2n+(3/4)(s-2n)$. A cell with one name has $s=1$ or 2, so even the smaller numerator is positive. For $n\ge2$ both are negative.

## The instrument

An ordinary code is a binary address $i$ of length $h-1$ and a two-bit suffix $j$. There is one name for each code. Mark the **four** addresses with the first $h-3$ bits equal to one. At each marked address add a second name at suffix 11. The $h+1$ ordinary tests read individual code bits. The remaining test $e$ works as follows.

* At an unmarked address, one world reads one, the name at suffix 00 with setting equal to the parity of the address.
* At a marked address, each of the two names at 11 reads one in its own setting and zero in the other.
* Every other response to $e$ is zero.

Each setting splits the same four duplicate pairs. The one counts for $e$ agree and its two-way tables with every ordinary test agree. Indeed parity balances even after fixing any one bit on the full address space and on the four marked addresses. Each setting contributes the same suffix 11 codes. All refined classes are singletons, so stratification by class size also holds. A nontrivial setting change occurs on unmarked singletons. A control that selects only suffix 01 at the first $p/2+2$ addresses has the required one count without splitting any old class.

A path omitting $e$ must leave at least two ordinary codes. A path including $e$ leaves at least four codes before interpreting its answer, since at most $h-1$ ordinary bits were read. All those codes are possible after zero. A one at a marked address can never resolve its two names. Thus the only possible wins are the $p-4$ ones at unmarked addresses. Reading $e$ and the whole address attains all of them.

## Proof for every tree

Write $c=\tanh 1$, $v=\tanh 2$, $r=\tanh(5/2)$, $u=\tanh 4$, and $w=\tanh 5$. The only numerical inequalities needed below follow from the respective strict intervals
$(.761,.762)$, $(.964,.965)$, $(.986,.987)$, $(.999,1)$ and $(.999,1)$. The [checker](bounds.py) verifies these with rational bounds on exponentials.

Give every ordinary code an allowance $-2c$, plus $2c-4r$ if duplicated. Define

$$
 L(q,d)=-2cq+(2c-4r)d,\qquad g=8c+u-w-6r>0 .
$$

The allowances add over disjoint sets of codes. We show that B can attain the total allowance and A can attain the same allowance plus $g$ for every unmarked address. Missing a possible win makes A's bound strict. Obtaining any win makes B's bound strict.

### Leaves without the variable test

There are $q\ge2$ codes, $d$ of them duplicated. The cell has $n=q+d$ names and $s=2n$ worlds. Its contribution is at most $L(q,d)$. For $n=2$ this is equality. For $n=3$ the score is $-6v$, at most both $L(3,0)$ and $L(2,1)$. For $n\ge4$ the score is at most $-2nr$, which is at most $L(q,d)$ since $d\le q$. The bound is attained with $q=2,d=0$ and with $q=d=2$.

### The zero branch

Consider a node that buys $e$. At each terminal leaf below its zero answer let $q$ count the ordinary codes compatible with the ordinary bits on that path. Let $a$ count unmarked 00 codes among them. Then $q\ge4$, $s=2q-a$ and $n\ge q$. Duplicated codes contribute two worlds even on this branch. B is no larger than A, which is bounded above by

$$
 f_q(s)=-s\tanh(4(2q-3)/s).
$$

This function is convex for positive $s$. For $x=4(2q-3)/s$ its second derivative is $2x^2 \operatorname{sech}^2(x)\tanh(x)/s>0$. The chord on $[q,2q]$ gives the upper bound

$$
 f_q(2q-a)\le -2r q+(2r-w)a .
$$

The right side is additive over ordinary codes. The zero subtree partitions **all** codes of the incoming node since every code admits zero.

### The one branch

Complete its ordinary decision tree on missing answers with empty leaves, stopping at an empty child. Its sets of compatible **ordinary** codes also partition the incoming codes, although the partitions on the two branches may differ. Reallocate the zero bound along this partition. Each resulting group has $q\ge4$ codes, $d$ duplicated and $a$ unmarked 00 codes. Its one leaf has $s=n=a+2d$ and score $H$, with $H=0$ if empty. The excess of the combined bound over the allowance on this group is

$$
 E=-2(r-c)q+(2r-w)a+(4r-2c)d+H.
$$

* If $s=1$, then $a=1,d=0$. Head A has $H=u$, so $E\le g$. Head B has $H=c$, hence $E\le 9c-w-6r<0$.
* If $s\ge4$, both heads have $H\le-rs$. Thus $E\le -2(r-c)(q-d)+(r-w)a\le0$.
* If $s=2$ or 3, then $H\le-vs$ for both, $d\le1$ and $a\le3$. Consequently $E\le -8(r-c)+3\max(0,2r-w-v)+(4r-2c-2v)<0$.
* If $s=0$, then $a=d=0$ and $E<0$.

Thus A receives at most $g$ extra per unmarked 00 code, strictly less if any of those worlds remains unproved. The same strictness holds if such a code ends at a leaf without $e$. For B any successful identification falls in the first case and gives a strict loss. The argument also covers querying $e$ at different depths in disjoint branches.

### Attainment

First buy the $h-3$ high address bits, leaving four addresses and three purchases. For B, read the two suffix bits and one remaining address bit. At each terminal leaf there are two ordinary codes, both duplicated or both single, attaining the allowance without using $e$. A does this too on the marked group.

On any four unmarked addresses, A reads $e$. After one, buy both remaining address bits, winning all four corresponding trials. After zero, read both suffix bits. The 00 leaf has four worlds and four names. Each other leaf has eight worlds and four names. The combined score is $4(u-w-6r)$, exactly $4g$ above the allowance for those sixteen codes. This establishes both extrema.

### Rounding and approximate planning

For these two **fixed** heads, every tree strictly below the optimum falls short by more than $10^{-4}$ in the normalization of this note, uniformly over budgets. Here are all the places where a strict inequality can enter the proof.

* A missed win for A costs at least $g>0.160$. A win for B costs at least $w+6r-9c>0.055$.
* At a leaf without $e$ and with three names, use the strict inequality above. With $n\ge4$ and $q>d$, the allowance exceeds the score by at least $2(r-c)$. If $q=d$ and $n\ge6$, the per-world magnitude is at least $\tanh 3>r+0.008$. All other such leaves attain the allowance.
* In the one-branch comparison, $s=0,2,3$ has slack exceeding one half. For $s\ge4$ strengthen $H\le-rs$ to $H\le-ws$, gaining at least $4(w-r)>0.048$. For $s=1$ the only remaining case is A, where $q>4$ costs at least $2(r-c)$ and $q=4$ is exact.
* Thus a tree close enough to require a finer check has only A's one-branch groups with $q=4,a=1,d=0$ at any node that buys $e$. Those groups partition its incoming codes, so the zero branch also has no duplicated codes. In the chord argument for $q\ge5$, the two endpoint magnitudes per world increase by at least $\tanh(14/5)-r$ and $\tanh(28/5)-w$, respectively. Both exceed $0.00005$ and there are at least five worlds. For $q=4$ the endpoints attain their bounds. The other cases $a=1,2,3$ each have slack $-8r+(2r-w)a+(8-a)\tanh(20/(8-a))>0.023$.

These constants are checked in [bounds.py](bounds.py). Consider rounding only the current action totals to millionths with exact unrounded future values. A rounded maximizer costs at most $10^{-6}$ in the original, tripled objective. If a rounded strategy ever chose a strictly inferior action, follow a path to its first such choice. Keep the preceding decisions and this choice. Fill every other branch and all subsequent decisions optimally. This full tree would be strictly inferior by at most $10^{-6}$, since the comparison uses **sums** over the remaining worlds. That contradicts the uniform gap. Thus the results hold at all budgets under this rounding convention. Floating-point errors inside the search remain outside the proof.

## Why the margin bound is asymptotically sharp

Use the same devices. For $K=h$ and $d=\frac12\log(8-1/h)$ take $a=4K-d$, $b+c_{\rm bias}=-K$ for both heads. Let $b=K$ for A and $b=3K-5d/4$ for B. Then $1<d<1.1$ and $K\ge d$. The change from A to B adds a nonpositive multiple of $2n-s$ to the signed numerator, which was $a-2Kn$. On a one-world success the two per-world scores are $\tanh(8K-4d)$ and $\tanh d$. On a two-world success both are $\tanh(4K-2d)$. On every failure they are at most $- \tanh d$, with equality at two names and four worlds. Thus they both satisfy the common margin $\delta=\tanh d=(7h-1)/(9h-1)$.

In the proof above use

$$
 c=\tanh d,\quad v=\tanh(2d),\quad r=\tanh(2K+d/2),
 \qquad u=\tanh(8K-4d),\quad w=\tanh(4K+d).
$$

At three names and six worlds the argument magnitude is $(4K+2d)/3\ge 2d$, so $-6v$ is now an upper bound. For $s=n=2$ it is $2d$ for A, and for larger $s=n$ it increases. The chord uses $4(2Kq-4K+d)$ in place of $4(2q-3)$. The bounds $.761<c<.778$, $v>.964$, $r>.986$, $u,w>.999$ suffice for all the comparisons except the strict loss for B. For that comparison use
$$
  7-w-6r<14e^{-4h}<\frac{2}{9h-1}=7-9c,
$$
since $e^{4h}>(4h)^3/6>63h$ for $h\ge4$. All attainments survive. The loss on B tends to $1/8$ while the universal upper bound is $1/(8-1/h)$. This proves asymptotic sharpness along these margins. It does not give the exact supremum for every prescribed margin.

## Execute and inspect

From the repository root with Python 3.11 or later, run

~~~sh
python -BS -m tools.fixedscore
python -BS -m tools.fixedscore --budget 4 --device grating > grating-36.json
python -BS -m probefork unknown grating-36.json --target specimen --plan specimen --budget 4 --setting 0 --row 0
~~~

Use a fresh output path for the export. The CLI example plays one exact public tree. [The checker](./__main__.py) instead compares both analytic heads, the package planner and public verification. It encloses the fixed pair's scores by rational bounds, optimizing over every legal split in each reachable cell at budgets four through seven. It includes all ties and checks both optional and forced continuation. The [receipt](evidence.json) includes the enclosures and counts. Gate and diffraction compilations run through the complete generator checks at budgets four and five. These are general realizations of binary responses. They are separate from the sampled apparatus populations.

## Scope

The two rules have identical scores on all Fixed inputs and agree on the conclusion warranted by every two-setting measurement record. Their different magnitudes suffice for opposite deployment outcomes. The mechanism concerns an unobserved feature direction. The [earlier smooth failure](../smoothgap/README.md) has a larger absolute loss and a different constraint, agreement of the terminal sign alone. The [new source comparison](../../experiments/structure/PROTOCOL.md) measures how actual fitted scores behave. Neither theorem predicts how the optimizer will extrapolate.
