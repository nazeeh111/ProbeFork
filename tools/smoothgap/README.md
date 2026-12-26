# A correct sign can lose every discovery

[Four-sign theorem](../leafproof/README.md) · [Smooth policy](../../probefork/acquisition.py) · [Interval bounds](bounds.py) · [Scores](exact.json) · [Device replay](physical.json)

The leaf rule passes its sign test on every possible cell. Can the
magnitudes of those same logits still lead a planner to buy the wrong
test? Yes. Even with full search, the first purchase can cost almost
half the trials. Completing the smooth plan can leave every trial
unresolved.

Here a world consists of a specimen name and a fixed sensor setting.
Draw one of two settings and one name independently and uniformly.
The goal is to identify the name from public measurements alone.
The planner knows both tables and can buy at most $h$ binary tests.
Only one test $e$ can depend on the setting. Every answer is deterministic.

For $s$ surviving worlds with $n$ distinct names, the repeat count is
$r=s-n$. Give the [utility head](../../probefork/acquisition.py) the three
coefficients $(a,1,-2)$. Its sign is the sign of $a-2n$. For $2<a\le4$
a positive sign therefore identifies exactly the cells with one name,
for any number of settings. Thresholding assigns those cells $s$
wins and the others zero. The smooth planner adds
$3s\tanh(4(a-2n)/s)$ over leaves. We compare these rules using
analytical weights only. No trained policy or evaluation bank enters
the checks.

| Instrument | Budget | Names | Thresholded wins | Best after smooth opening | Smooth wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight-name example | 2 | 8 | 4 | 2 | 0 |
| Selected generated circuit | 3 | 16 | 12 | 10 | 10 |
| Growing construction | $h\ge3$ | $2K$ | $2K-2$ | 4 | 0 |

Here $K=2^h$. Each count is out of twice the number of names. The middle
score forces only the smooth first purchase and permits an optimal
public continuation.

## The growing construction

Take a budget $h\ge3$, $K=2^h$, $N=2K$ names and two uniform independent
settings. There is a matched family with $2h+2$ available tests and distinct
complete words within each setting. The thresholded planner attains the
largest possible public count $2K-2$. Every tree maximizing the smooth
objective publicly identifies **zero** worlds. All such trees make the
same first purchase, after which an exact public planner can rescue just
four of the $4K$ worlds.

A single rule $(a,b,c)=(4,1,-2)$ works for all budgets. If strict
separation on both sides of the threshold is required, take
$a=4-1/(4K)$ with the same $b,c$. Its numerator is $a-2n$, strictly positive
for one name and strictly negative for every larger number at every
setting cap. This second choice depends on the budget.

### Why the smooth optimum splits into pairs

At a nonempty leaf with $s$ worlds and $n$ names the unnormalized score
is $F_a(s,n)=3s\tanh(4(a-2n)/s)$. We have $s\le2n$.
Write $\lambda=3\tanh(4)$. At $a=4$ every leaf satisfies
$F_4(s,n)\le\lambda(4-s)$. At $s=1$ the score is smaller than 3,
at $s=2$ it is at most $2\lambda$, at $s=3$ it is nonpositive and
at $s=4$ equality requires $n=2$. A four-world leaf with more than
two names has score at most $-12\tanh(2)<-6$.

For $s\ge5$, let $x=(s-4)/s\in[1/5,1)$. Then
$F_4(s,n)\le-3s\tanh(4x)$. Concavity gives

$$
 \tanh(4x)-x\tanh(4)\ \ge\
 \frac{5(1-x)}4\big(\tanh(4/5)-\tfrac15\tanh(4)\big)
 \ >\ \frac{1-x}2=\frac2s.
$$

Here $\tanh(4/5)>3/5$ follows from $\exp(8/5)>4$. This leaf thus
loses more than 6 relative to the affine upper bound.

Summing that bound over at most $K$ occupied leaves gives at most
zero because total mass is $4K$. Unless every leaf has $(s,n)=(4,2)$,
one has $s\ge5$ or $s=4$ with $n>2$. The tree then scores below
$-6$. The same upper bound holds when $a$ is decreased.
When all $K$ leaves have $(s,n)=(4,2)$ the score is
$-12K\tanh(4-a)>-3$ for either choice of $a$. This uses
$\tanh(z)\le z$ for $z\ge0$, strictly for $z>0$. Whenever such a
tree exists, *every* smooth optimizer has $K$ pairs and zero public
successes, even allowing early stops.

### Matched instrument

Put $k=K/2$. Use $X_i,Y_i$ for $0\le i<k$ and $U_j$ for $0\le j<K$.
Measure each of the $h-1$ bits of $i$ on $X,Y$ and each of the $h$
bits of $j$ on $U$, returning zero outside the indicated group.
Add $t$ indicating membership in $U$ and a mark indicating membership
in $\{X_1,Y_2\}$. Test $e$ indicates $X$ under
one setting and $Y$ under the other. Its control is the exclusive-or of
the two lowest $j$ bits on $U$, zero elsewhere.

Each address bit gives the same number of positives on $X$ and $Y$.
The mark includes one of each, and $t$ includes neither. All ordinary
intersections with $e$ therefore match across settings. The control
has the same weight $k$, preserves all ordinary ties and is distinct
from the other cuts. Only ordinary pairs $X_i,Y_i$ for $i\notin\{1,2\}$
are tied. Both versions separate every such pair, and they disagree on
the ordinary singletons at indices 1 and 2. The complete classes are
all singletons, so matching by class size follows. This is the tie
construction in [the reader comparison](../readergap/CAPACITY.md) with
the mark simplified and the extra ordinary test $t$.

Reading all $h$ bits of $j$ identifies every $U_j$ except $U_0$ on
both settings. This attains $2K-2$, the upper bound since each setting
has too many names for the available leaves.

Read $t$ first. On $X,Y$ read all $h-1$ bits of $i$ and on $U$ read the
low $h-1$ bits of $j$. This gives the required $K$ leaves with both copies
of two names each. Any such tree must split $4K$ worlds equally at its root.
Only $t$ does so, since all other installed cuts are positive on either
$k$ or two names in each setting.

When $t$ comes first no $U$ name can be publicly identified. At least
one of its $h$ address bits is missing. In the other branch, $e$ cannot
rule out any name since every $X,Y$ name realizes either answer in
some setting. Without the mark an address has two names. After a
negative mark at least one address bit is missing and every address
has an unmarked name. Thus only the two marked names can succeed.
Reading the mark and the low bit of $i$ distinguishes both, giving
exactly four public wins after the forced first test. The loss on the
first purchase alone is $(2K-6)/(4K)$ in probability.

## Smaller examples with strict signs

Use $(a,b,c)=(15/4,1,-2)$, with numerator $15/4-2n$.

* A matched eight-name example has ordinary masks $(5,10,22,85)$,
  versions $51,60$ and control $15$. At budget two the best public
  counts after each opening are $(4,4,4,2,0)$. The smooth totals are
  $(-14.286,-14.286,-14.286,-11.756,-41.297)$ to three decimals.
  The unique smooth opening is test 3 using zero-based indices.
  Continuing smoothly leaves four pairs and zero successes.
  `realize` and `Family.check` pass in both circuit and grating modes.
* The generated circuit
  `generate(23, domain="circuit", n=16, m=6)` gives at budget three
  public counts $(10,10,10,10,12,10,7)$. Test 3 uniquely maximizes the
  smooth total at $-17.693206$ versus $-20.567752$ for each closest
  competitor. Its complete smooth policy scores 10 of 32 worlds.
  Thresholding the very same weights chooses 4 and scores 12.
  We selected this seed by searching synthetic circuits for a separation.
  Its installed tables have 14 complete words on 16 names. The distinct-word
  claim concerns the growing construction and the eight-name example.

## Reproduce

From the repository root with Python 3.11 or later, run

~~~sh
python -BS -m tools.smoothgap
python -BS -m tools.smoothgap --devices
~~~

The first command uses the standard library and the project. The second
also requires Icarus Verilog. Both compare fresh output byte for byte
against the checked-in receipts. Add `--print` to emit reconstructed JSON.

The [construction](./__init__.py) lists the ordinary masks, the two
versions of $e$ and the control in that order. Bit $i$ encodes name $i$.
The control is never offered to the unknown-setting planner.
The [driver](./__main__.py) regenerates the selected circuit, checks its
masks, verifies the sign certificate at every cap via `LeafRule.limit`
and compares every thresholded opening's count and cost with
`UnknownOracle`. Both controllers execute on every world, submit their
evidence and receive the public verifier's score.

The [independent recursion](bounds.py) uses one integer survivor set
per setting. It evaluates all informative actions until no split remains
or the budget is exhausted, as in `UtilityPlanner`. A public success
cannot be lost by splitting a leaf, so the public maximum counts here
also apply when early stops are allowed. The proof for arbitrary budgets above
allows early stops on both objectives.

To bound a leaf with argument $z$, the recursion sums the degree-64
Taylor polynomial for $\exp(x)$ at $x=2|z|$. This is a lower bound.
The first omitted term divided by $1-x/66$ bounds the tail because
each succeeding ratio is at most $x/66<1$. The map
$y\mapsto(y-1)/(y+1)$ is increasing. Applying it to the endpoints
and accounting for sign gives a rational interval for $\tanh(z)$.
After multiplication by $3s$, round outward to multiples of $10^{-12}$.

Bounds add for a split. At a choice, take the largest lower bound
and largest upper bound. Every genuine smooth maximizer is among the
actions whose upper bound meets the largest lower bound. Keep the
smallest and largest public counts among all such remaining choices
recursively. In every reported case the root bounds on public wins
coincide and exactly one smooth opening survives. This checks the
mathematical objective independently of floating-point tie breaks.
The executable planner is checked separately.

The [score receipt](exact.json) includes both small controls and both
offsets at budgets three through six. `public` gives exact counts after
each forced opening. The intervals in `smooth` bound its optimized
smooth total in units of $10^{-12}$. Each `smooth_leaves` entry gives
the number of worlds, the number of names and the number of leaves of
that type. Indices start at zero.

The [device receipt](physical.json) covers the generated circuit,
the eight-name example and the first two growing examples. The latter
three each have circuit and grating realizations. In total we check
744 circuit and 600 grating responses, counting the shared tests just
once per specimen and instrument.
[Gate simulation](../verilog_replay.py) and [direct complex sums](../optical_replay.py)
recompute all four panels of each family from the apparatus.
These simulations establish realizability of the finite tables.
The selected examples give no prevalence estimate for learned policies.
