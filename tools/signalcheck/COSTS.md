# Purchase costs for the last noisy bit

In the [routing experiment](../../paper/feedback.tex), a policy maximizes
the expected number of certificates. Among those optima it minimizes
expected purchases, including failures. The formulas below sum over the
two settings and the $N$ names in each. Divide by $2N$ to get the mean.
The only free message is the one just before purchase $k+1$.

For **every positive strength**, the prescribed context prefix in
`signal_value` preserves the minimum cost of an unrestricted policy.
At zero strength it can cost extra. Flips and erasures give the same
costs on this family. The [38-name example](README.md) illustrates
how that agreement can fail on other pairs.

## Exact minimum costs

Let $D=2N(k+1)$ be the cost of using every purchase. For the core,
$N=2^{k+1}$, and the cost is $D$ at every positive strength. For
the guarded family, $N=2^{k+1}+8$. The table gives the **saving**
from $D$ at each positive strength.

| Strength $\lambda$ | $k=3$ | $k=4$ | $k\ge5$ |
| --- | ---: | ---: | ---: |
| $(0,1/6]$ | 0 | 34 | 100 |
| $(1/6,1/4]$ | 0 | 34 | 44 |
| $(1/4,1/3]$ | 0 | 20 | 20 |
| $(1/3,1)$ | 0 | 0 | 0 |
| $1$ | 2 | 2 | 2 |

The endpoints matter. At a change of slope both neighboring policies
can attain the optimal count. The lower cost wins. A policy optimal
only at the endpoint is also eligible. At order six with strength
$1/4$, the optimum certifies 165 cases and spends $1904-44=1860$
purchases. An arbitrarily small increase in strength raises the
minimum to 1,884.

At zero strength the message is independent of the setting and can
be simulated privately. The [raw cost calculation](../forecastcheck/COSTS.md)
gives the unrestricted optimum and the price of requiring the prefix.
For example at order seven, preloading the first high tag costs 256
extra purchases on the core and 140 extra with guards. Both differences
vanish at any strictly positive strength.

On the core this gives a growing discontinuity. At zero strength the
minimum expected cost per case is $(2k+5)/4$. At any positive strength
it is $k+1$. A success improvement as small as $\lambda/2$ can require
$(2k-1)/4$ extra readings per trial. This uses strict priority for
success over cost. For a scalar reward of success minus $c$ per
reading, the cheaper raw policy already beats every count-optimal
policy when $c>2\lambda/(2k-1)$.

## All finite channels on the same bit

Assume the same finite channel is used whenever the public question
is asked. Let $P$ be its reply law when the answer is yes and $Q$
its reply law when the answer is no. Two numbers determine the optimal
count and cost.

$$
\lambda=\tfrac12\sum_z |P(z)-Q(z)|,\qquad
\eta=\sum_{z:P(z)=0}Q(z).
$$

Consider any pair with distinct complete words, equal labeled laws
through $k$, the same uniform priors and one final question at depth
$k$. For each prefix policy $T$, allow earlier stops and maximize the
count on the final decision. Its count has the form
$R_T+\lambda D_T$ by the [last-choice calculation](../../paper/feedback.tex).
At each conflict both settings have a productive test. Regardless of
the reply, a purchase is necessary to maximize success. If a test works
on both, or if neither setting has a productive test, no question is
asked. The only remaining case is a history where one setting alone
has a productive test. The correct answer to the public question is
yes in that setting. The controller may stop without a loss in success
precisely on replies of zero probability under $P$. With $n$ names
surviving in each setting, the saving is exactly $n\eta$.

Consequently, if $A_T$ is the purchase total before these savings
and $B_T$ the sum of the one-sided $n$ values, the minimum total is

$$
\min_{T:\ R_T+\lambda D_T=W(\lambda)} (A_T-\eta B_T).
$$

At a fixed strength it is nonincreasing, concave and piecewise affine
in $\eta$. By total variation, $0\le\eta\le\lambda$. Below strength
one both limits are sharp. A flip gives zero and an erasure gives
$\lambda$. Even every intermediate value occurs. For instance take
$P=(1-\lambda,\lambda,0)$ and $Q=(1-\eta,0,\eta)$. At strength one
the supports are disjoint, so $\eta=1$.

Thus the equal flip and erasure costs above hold for **every** such
channel on the routing family. In the 38-name example the minimum
instead equals $228-17\eta$ for $\lambda<1$, and 188 at one. To see
this, the optimum count is constant at six through both endpoints.
By affinity any prefix optimal below strength one must attain six
at zero. Its slope is nonnegative, so it also attains six at one.
Such prefixes all cost 228 without savings, since this is both the
minimum and the full cost at zero. The erasure curve therefore
identifies the largest $B_T$ as 17. At perfect strength additional prefixes qualify.

### Check the discontinuity by hand

Number the seven tests from zero in the [38-name construction](direct.py).
A two-choice prefix $(i,j_0,j_1)$ buys $i$ and then $j_b$ after answer
$b$. The table lists the survivors in each setting at the four possible
histories. Each pair of entries gives the productive test in A and B.
A dash means no test can certify a case.

| Prefix | History | Survivors per setting | Productive tests in A, B |
| --- | --- | ---: | --- |
| $(6,5,3)$ | 00 | 11 | 1, 1 |
| | 01 | 9 | —, 4 |
| | 10 | 8 | —, 4 |
| | 11 | 10 | 1, 1 |
| $(4,1,6)$ | 00 | 8 | 5, 5 |
| | 01 | 20 | —, — |
| | 10 | 5 | 3, 5 |
| | 11 | 5 | 5, 3 |

The first prefix always earns six. The two one-sided histories save
$(9+8)\eta$ purchases. The second prefix earns $4+2\lambda$, saving
$2\cdot20$ purchases by stopping at history 01. To check optimality
directly, enumerate $1+7^3=344$ prefixes, allowing immediate stopping
or either second purchase to be replaced by a stop. The first prefix
is the only one attaining six without a message. Three prefixes
attain six with a perfect reply. Their minimum costs are 188, 200
and 211.

At imperfect strength any charge $c>(2-2\lambda)/(40-17\eta)$ per
purchase makes the second prefix preferable to the first under a
scalar penalty. This comparison gives a sufficient condition, without
claiming that either prefix is optimal for the penalized problem.

## Saturation on the core

Consider a flip or an erasure. Fix a deterministic rule, including
what to do with each possible message. Its expected success count is
affine in $\lambda$ because one message is drawn from an affine
family of laws. Internal randomization cannot improve
the ordered objective. The core optimum is $N(1+\lambda)$, the
line joining the raw optimum to perfect resolution.

Any rule attaining this line at a positive strength must also attain
it at one. At an interior strength this follows because the rule's
line is bounded above by the optimum at both endpoints. At one the
statement is immediate. Fix a setting at strength one. The reply is
deterministic given the history, so the policy is a binary tree with
at most $2^{k+1}$ terminal slots. It must resolve exactly that many
names. Every slot contains one name. There can be no early stop,
constant test, or unreachable branch. In particular each history just
before the message has two survivors in each setting.

Until the message the path is independent of its strength. At any
positive strength every message of positive probability at such a
history must induce a purchase. Stopping earns zero, and a test can
resolve at least one possible setting by the perfect tree argument.
This proves the full cost $D$ for the core. At any fixed strength,
monotonicity in $\eta$ then extends the result from these two
channels to every finite channel on the same bit. An arbitrary
channel need not vary affinely with strength.

## Why preloading preserves cost with guards

Only $k>6$ requires an argument beyond the finite calculation. Call
the $k-3$ context bits other than the first two tags. The seven
permanent tests are the first two context bits, $x,y,z,w,e$.
Set $p=k-6$. As in the [prefix reduction](../forecastcheck/README.md#higher-orders),
rename successive requests for tags in a common order. The answer
laws and the success and purchase totals are invariant under this
renaming. The public question can be translated as well. Whenever
it is asked, the selected test is productive only in the first
setting with a productive test. Its truth value therefore survives
a permutation even if a different test wins the index tie.

Start with an unrestricted optimal tree at a fixed positive strength.
For the moment pad stops to depth $k+1$, buying unused permanent
tests before any additional tags. This preserves the maximum count
because additional readings cannot invalidate a singleton. The
unmodified policy, including any early stops, will be recovered below.

Preload the first $p$ tags and simulate the padded tree, supplying
saved answers when requested. If a tag from this prefix is still
pending after $k$ virtual purchases, all seven permanent tests have
been bought. The last virtual purchase must be a tag. These remaining
tags are interchangeable in both settings, so the simulator can
return the last saved answer. It already spent its last actual purchase
on a virtual decision made before the message. In particular it ignored
the message on that path. On every other path all preloaded tags are
consumed by virtual depth $k$ and the message arrives at the original
decision. This transformation preserves the optimal count.

The all-zero preload leaves the order-six guarded problem. Each of
the other $2^p-1$ preloads leaves the order-six core with 128 names
per setting, a known parity correction and two constant guard tests.
Each residual policy must maximize its own count. Replacing a
suboptimal one would improve the original optimum. Consequently
every nonzero preload saturates the core line at this strength.
The same fixed residual rule must be perfect at strength one.

Suppose the original tree ever stops before consuming all $p$ tags
or reaches virtual depth $k$ with a preloaded tag still pending.
By the padding order this gives a path at virtual depth $k$ with
all seven permanent tests and precisely $p-1$ tags. Choose the
preload agreeing with these $p-1$ tag answers and set its last tag
to one. On this nonzero preload the simulated tree has a path
buying all seven permanent tests. The final actual purchase on this
path is a pre-message virtual choice. Thus the path remains in
the binary decision tree at strength one. Even if the stipulated
readings would be impossible on the core, that would create an
empty slot. Indeed the two guard tests are constant there. This
contradicts the necessary fullness of the perfect depth-seven tree.

Hence the original, unpadded tree spends all $p$ tag purchases by
the time it stops or reaches the message. Moving those purchases to
the beginning leaves the number of purchases on each path unchanged.
This proves equality of the unrestricted minimum and the minimum with
preloading. The residual cores cost $2\cdot128\cdot7$ each, so the
entire saving from $D$ comes from the single order-six guarded part.

## Finite checks

Run `python -BS -m tools.signalcheck --check` from the repository root.
The [independent solver](direct.py) uses the unrestricted tests at
every history and includes stopping. It computes the joint success and
cost lines on every open interval and optimizes again at their
boundaries. The [receipt](verified.json) gives the guarded costs for
orders three through six used above and a direct check at order seven.
The order-seven check also forces the prescribed first test in a
separate run. The extension beyond seven uses the argument above.
