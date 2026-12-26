# The best score at every feasible population

Consider the [single-purchase problem](README.md) with $m$ tests, one
changed test $e$, a class cap $W$ on one or both instruments and $N$
names on each. The controller sees either a split mask or branch
counts. The goal is to measure the largest possible increase in
pooled certificates when counts replace the mask.

The exact **maximum** $G$ of $C-M$ can fall below $W$ even though
the population fits. In this section take $1\le N\le W2^m$, so a
table satisfying the cap exists. A polarity reversal of $e$ always
makes zero gain achievable. For $m\ge3$ write $[L,U]$ for the
[relevant saturation interval](README.md#the-exact-range).
Then

$$
G =
\begin{cases}
0 & \text{if the interval is empty or } N>U,\\
W & L\le N\le U,\\
\max(0,\min(W-1,N-3)) & N<L.
\end{cases}
$$

For a positive gain the masks agree and each setting needs at least
three classes. Each must have a test that resolves a class, and the
optimal actions must differ. A capped setting has at most $W$ names
in the pure branch and $W2^{m-1}$ in the other. With both caps, take
one optimal test on each side. At least one is ordinary. Its pure
branch on its preferred side has at most $W$ names. The same branch
has the same size on the other side. The other test has a pure branch
there also covering at most $W$ names. Outside the union of these
two branches every remaining name has two bits fixed. This gives
$N\le W(2+2^{m-2})$. When $W=1$ on both sides, every ordinary test's
payoff agrees across settings. The only action whose payoff can
differ is $e$. To gain by switching, $e$ would have to beat every
ordinary choice on one setting and lose to one on the other.
For distinct words at a one-purchase horizon all productive splitters
have the same payoff. Such a strict crossing is impossible.

Below $L$ any positive loss from copying a splitter is at most $N-3$.
With three classes the best split earns at most $N-2$ and the
copied split at least one. With more classes the best split
isolates at most $N-3$ names. The saturation theorem also rules out
$W$. To attain the resulting positive gain $g<W$ use the first
[one-cap construction](README.md#constructions) with $g$ in place of $W$, $u=1$ and $v=N-g-2$.
Here $1\le v\le g$. The largest class is $g$ on A and $g+1$
on B, so both respect $W$. The common optimum is $g+1$ and the
informed one $2g+1$.

## A larger count can give a smaller rate

With both caps imposed, even allowing arbitrary widths, the largest
probability increase $G/(2N)$ is zero at $W=1$. For $W\ge2$ it is

$$
\max\left\{\frac{W}{2(2W+1)},\frac{W-1}{2(W+2)}\right\}.
$$

Indeed, a gain of $W$ requires $N\ge2W+1$. A smaller positive gain
$g$ requires $N\ge g+3$, and $g/(g+3)$ increases with $g$. Both
terms are attained already at width three. The first wins at $W=2,3$.
For $W\ge4$ the best rate comes from **one fewer** net success at
$N=W+2$.

## Width one or two

Buying the only test gives full credit at width one. At width two
a positive gain requires exactly three classes per setting. Two or
fewer admit a common optimal choice, and four fill the square, so
every action has payoff zero on that setting.

For three classes the ordinary test isolates a class of size $a$,
and the changed test a different class of size $u$. The remaining
class has size $N-a-u$. In the second setting write the corresponding
sizes as $b,v,N-b-v$. The ordinary test is unchanged, so $b$ must
equal $a$ or $N-a$. Conversely, these constraints and the class
caps suffice. Put each setting's pure ordinary group at $e=0$ and
give $e=1$ to $u$ or $v$ names in the opposite group. The gain is

$$
\max(a,u)+\max(b,v)-\max(a+b,u+v).
$$

If this is positive, the two settings strictly prefer different
actions. Then $u\ne v$, since equality when $a=b$ gives identical
payoffs, and when $b=N-a$ would give $u=v<\min(a,b)$. Thus the
count display really does separate the settings. The gain equals
the smaller of the two losses from using the wrong test.

### A cap on one setting

The answer is
$$
G=\max(0,\min(W-2,N-5,3W-N)).
$$
Let the positive gain be $g$. The three classes on A total at most
$3W-g$ since two sizes differ by at least $g$. With opposite pure
ordinary branches, the smaller one has at least two names, and the
larger one exceeds it by at least $g+1$. This gives $N\ge g+5$.
If A prefers $e$ it requires $u\ge a+g\ge g+2$. If B prefers $e$,
then $a\ge v+1\ge b+g+1$, so again $W\ge g+2$.

With the same pure ordinary branch $a=b$ we must have $a\ge g+1$.
One of the other isolated sizes is at least $a+g$, giving
$N\ge 3g+3\ge g+5$. If A prefers $e$ then $u\ge2g+1$. If B prefers
$e$ the third class in A has size at least $v+1-u\ge2g+1$. Either
way $W\ge g+2$. For attainment when the formula is positive, take
$a=\max(2,N-2W)$, $b=N-a$, $u=\min(W,b-1)$ and $v=1$.
The third class in A has size $b-u\le W$. Here $u-a$ equals the
claimed bound, and $b-v$ is at least as large.

### Caps on both settings

Now the answer is
$$
G=\max\left(0,\min(N-5,2W-N-1),
 \min\left(\lfloor N/3\rfloor-1,W-\lceil N/3\rceil\right)\right).
$$

With opposite pure ordinary branches suppose $a<b$. The gain is
at most $b-a-1$, where $a\ge\max(2,N-W)$. This gives the first
minimum, attained when positive at $a=\max(2,N-W)$, $b=N-a$,
$u=b-1$, $v=1$.

With the same pure ordinary branch, suppose $u\ge a+g$ and
$v\le a-g$. Then $a\ge g+1$ and $a\le W-g$, so
$3g+3\le N\le 3W-3g$. This gives the second minimum. When it
is positive, take that value for $g$ and let
$a=b=\lfloor(N+1)/3\rfloor$, $u=a+g$ and $v=a-g$.
All sizes are in $[1,W]$ since both $a$ and $N-2a$ are between
$\lfloor N/3\rfloor$ and $\lceil N/3\rceil$.

For an independent construction the code scans all $a$ and the
two possible $b$ values. Once $a,b$ are fixed, a positive optimum
uses opposite ends of the two admissible size intervals for $u,v$.
Moving toward those ends can only increase the two losses from
sharing a test. This checks the formulas in linear time in $N$.

## Check the maximum

~~~sh
python -BS -m tools.feedbackbound.edge --best 3 4 6 --both
python -BS -m tools.feedbackbound.edge --best 3 4 9 --both
python -BS -m tools.feedbackbound.edge --best 2 3 6 --both
~~~

With two caps of four, six names per setting permit a gain of three
out of twelve. Nine names permit four out of eighteen. At width two
the last command gives one additional certificate out of twelve.
The [implementation](__init__.py) exposes `maximum` and `best_pair`
for these cases. The [independent census](census.py) checks every
admissible pair of cap and cap convention for $W=1,\ldots,N$ in
its finite grid. Each `maxima` row in [the receipt](verified.json)
gives the cap, one-cap optimum and two-cap optimum. Rows with both
optima zero are omitted.
