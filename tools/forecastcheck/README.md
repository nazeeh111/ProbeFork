# Can seeing next-answer counts change the best diagnosis rate?

Yes. In this family the arm can be concealed until the last decision,
and the two arms can require different final tests. The core attains
the largest possible rate difference, $1/2$. In the guarded example even
permuting and complementing arbitrary columns cannot match the two
response multisets. Its difference tends to $1/2$.

[Minimum purchase costs](COSTS.md) gives the unrestricted optima and the
extra cost of requiring a tag prefix, with a tree argument and a separate
integer induction.

## Information and score

There is a uniform prior on the $2N$ arm and name pairs for one specimen.
The reader knows the two models and the indexed test menu. Each purchase
reveals one noiseless bit. A raw reader sees only its choices and answers.
A reader with counts also sees the sizes of both answer branches of each
unused test at the current history, under the actual arm. A known-arm
reader learns the arm at the start.

An arm-aware verifier awards one success when exactly one name survives
on that arm at stopping. There is no feedback from this verifier before
submission, including when a singleton is reached. There is no guessing.
The primary value is the sum of successes over the $2N$ possibilities.
Among maximizing trees we minimize the sum of purchases over the same
possibilities, including failures. Divide either total by $2N$ for its
expectation. Randomization cannot increase expected successes beyond
the best deterministic policy.

At order $k$ the deadline is $k+1$. The labeled matches through $k$
mean that forecasts before the first $k$ purchases are identical on the
two arms. At depth $k$ a distinguishing menu discloses the arm. If the
menus agree then both arms assign the same values and costs to every
last choice, including stopping. Thus a common first $k$ purchases with
an arm-aware last decision give the exact forecast optimum. This
reasoning is specific to this deadline and observation channel.

## Construction and fixed batches

Let $k\ge3$, $L=2^{k-1}$ and $K=2^k$. Ordinary tests give a context
$c$ of $k-1$ bits in increasing significance order, then $x,y$ and,
when guarded, $z,w$. The final test $e$ is the only replacement.
Use the following sites with all unspecified bits zero. The readings
of $e$ on a doubleton are zero and one on each arm. A changed name
reverses its reading between arms.

* At each $c$ the core has one changed doubleton at $x=y=0$ and
  two changed singletons. One has $x=1$ and left reading equal to
  the parity of $c$. The other has $y=1$ and the opposite left reading.
* At $c=0,1$ add an unchanged doubleton with $z=1$ and an unchanged
  singleton with $z=w=1$ and $e=0$.
* At $c=2$ add one changed doubleton with $x=z=1$.

The last two steps are the guards. They increase $N$ from $4L$ to
$4L+8$ and the width from $k+2$ to $k+4$.

Only the two changed singleton sites per context contribute to differences
in labeled counts. Any batch of at most $k$ tests either omits $e$, omits
a context bit so parity cancels, or observes neither $x$ nor $y$.
For profiles at higher orders, a cell with only changed singletons and
doubletons interchanges its two counts under $e$. A cell without changed
singletons is unchanged. The only further case with nonzero discrepancy
fixes $c$, observes just one of $x,y$, and omits both $z,w$. At the zero
answer of the observed marker, the cells at $c=0,1$ each have two
doubletons, one unchanged singleton and one changed singleton. The latter
have opposite readings so the two cells exchange their count pairs.

For the named match, any ordinary cell with both changed and unchanged
sites contains both types of doubleton. For a changed core singleton
and an unchanged site the core doubleton at the singleton's context
agrees on every common bit. For any changed site and an unchanged
singleton the unchanged doubleton at the latter's context works, as all
changed sites have $w=0$. A doubleton endpoint itself supplies its type.
Thus in a mixed cell no name can be isolated by adding $e$. In a
single-status cell the $e$ groups are unchanged or interchanged as sets.

For the guarded pair the one-counts in the context columns are $2L+3$,
$2L+2$ and $2L$ in all remaining positions. The counts on $x,y,z,w,e$
are $L+2,L,8,2,2L+3$. All are below $N/2$. No column can be
complemented by a matching signed permutation, and $x$ has a unique
count even for $k=3,4$. The complete word with just $x$ positive exists
only on A, ruling out all such permutations.

## Why the core is extremal

More generally, for any pair of matched binary menus in this model,
write $F$ for the number of names whose distinguished answer changes.
At a common $k$-history the two surviving sizes are equal. For size two
a successful split identifies both names. For any larger size every
positive last-test score is one. Thus there is a loss from requiring a
common last test only if both arms admit a positive score but no test
achieves it on both arms.

In such a conflict the earlier purchases must include $e$, since
otherwise the named match gives the same local successes for each test.
Furthermore, every last-test success must be changed. An unchanged name
would reach the same history and be isolated there on both arms by the
same fixed batch. Follow an optimal forecast policy with a raw reader up
to its last decision, padding early stops for this count comparison.
Losses at conflicting histories are at most the A successes there.
They charge distinct changed names, so the pooled advantage is at most
$F\le N$. The rate difference is at most $1/2$ and attaining it requires
changing every name.

In the core, purchase the context and $e$. Two names remain. The
forecasts indicate whether $x$ or $y$ separates them. All names are
resolved on both arms. To see the raw limitation, group the underlying
arm and name pairs by context and the value $e$ would return. Each
group has four possibilities, indexed by bits $p,b$ with
$x=b(1-p)$ and $y=bp$. Raw answers apart from the markers are
identical throughout that quartet.

The two $b=0$ possibilities take the same path. Each would need all
context bits and $e$ for certification. Omitting $e$ permits changing
$p$, and omitting a context bit permits changing both that bit and
$p$. Each would also need its own marker to distinguish $b=1$. Thus
if both markers are read on the zero path neither $b=0$ name succeeds.
If one marker is omitted, the corresponding $p$ cannot be resolved at
either value of $b$. In all cases the raw score is at most two out
of four. Reading both markers and the context certifies the two
$b=1$ possibilities, meeting this bound.

## Exact finite optima

The table gives the population on each arm and the pooled successes and
minimum pooled costs. The forecasts and known-arm views attain identical
values in these calculations. **All costs in this table are unrestricted.**

| Family | $k$ | $N$ | Raw successes | Forecast successes | Raw cost | Forecast cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Core | 3 | 16 | 16 | 32 | 88 | 128 |
| Core | 4 | 32 | 32 | 64 | 208 | 320 |
| Core | 5 | 64 | 64 | 128 | 480 | 768 |
| Core | 6 | 128 | 128 | 256 | 1,088 | 1,792 |
| Guarded | 3 | 24 | 24 | 26 | 164 | 190 |
| Guarded | 4 | 40 | 44 | 58 | 352 | 398 |
| Guarded | 5 | 72 | 80 | 122 | 640 | 862 |
| Guarded | 6 | 136 | 144 | 250 | 1,316 | 1,902 |

For a concrete guarded conflict at order 3, read context bits 1,1 and
$e=0$. There are two names on each arm. Tests $z,w$ are constant.
On A only $x$ splits the two names and on B only $y$ does. The same
three readings therefore allow a forecast reader to make two different
optimal final choices.

## Higher orders

In the guarded construction the $t=k-3$ context bits apart from the
two least significant ones can be permuted freely. The seven other tests
are permanent positions. For $k\ge6$ a prescribed $k-6=t-3$ of these
high bits may be bought first without affecting any of the three
optimal success counts.

To prove this, pad paths to $k+1$ distinct purchases. Further readings
cannot invalidate a singleton. A padded path leaves only three positions
unread. Give successive requests for high bits the labels of a common
fixed order, using the original choices and answers in the simulated
history. At every leaf the old and new constraints are related by a
permutation of high bits, possibly a different permutation at each leaf.
Both arm populations are preserved separately. Purchase the first $t-3$
high bits in advance, supplying saved answers as requested. This works
immediately for raw trees and separately for each known arm.

For forecast control, consider an arm-aware decision only on the last
purchase, as justified above. If all prefetched bits were consumed by
then, the controller can make the corresponding last choice with the
actual forecast or use the common optimum when forecasts agree.
If one prefetched bit is still unconsumed, all seven permanent positions
have already been read in the simulated tree. The final purchase would
have to be a high bit. The remaining high bits are interchangeable on
each arm, so the same last bit can be used for both. Its saved answer is
already available. This proves the count reduction including adaptive
query order. The core admits the same prefix with the two constant
guard positions omitted.

A zero prefix leaves the order-six family. Any other prefix excludes
all eight extra names. Its known parity can be removed from the
distinguished reading and its forecast, leaving the order-six core,
with constant guard bits ignored. The controller knows which case
applies. Thus each guarded pooled success count is its order-six value
plus $(2^{k-6}-1)$ times the corresponding order-six core value. In
particular for every guarded $k\ge5$, including $k=5$ by direct search,

$$
S_{\rm raw}=2K+16,\qquad
S_{\rm counts}=S_{\rm known}=4K-6,\qquad
\frac{S_{\rm counts}-S_{\rm raw}}{2N}=\frac12-\frac{15}{N}.
$$

The same reduction gives the cost **under the prescribed prefix** by
adding $2N(k-6)$ initial purchases to the residual cost sum. The prefix
need not minimize cost. At guarded order 7 the raw success count is 272
both ways, but unrestricted cost is 2,792 and the prefix costs 2,932.

## Independent verification

Run from the repository root with Python 3.11 or later. The checks use
the standard library.

~~~sh
python -BS -m tools.forecastcheck --only guarded-3
python -BS -m tools.forecastcheck --only wide
python -BS -m tools.forecastcheck --only unrestricted
python -BS -m tools.forecastcheck
~~~

The default compares with [verified.json](verified.json). Use `--print`
to emit fresh JSON. The receipt stores each value as a two-element list
of successes and total purchases. For the large examples it gives the
prefix-conditioned values and, at order seven, the unrestricted values
as a separate control.

* [The finite constructor](./__init__.py) builds complete response words
  from the site description, projects every fixed subset and checks
  labeled counts, profiles, identified names and the guarded column
  invariant.
* [The independent search](tree.py) tracks the two live name sets at a
  common history. It compares stopping with each informative test,
  adding the two child values and charging every live name on each arm
  one purchase. The order of preference is more successes, then fewer
  total purchases. It permits separate decisions only when the forecast
  vectors actually differ and checks that the first possible disclosure
  is at the last choice. The receipt counts distinct pairs of live sets
  with a final conflict, regardless of whether a particular optimum
  visits them.
* [Finite replay](verify.py) compares the separate solver against the
  public policies through order six. It checks every candidate name,
  every decision and every displayed count along the chosen policies,
  including their realized costs and terminal certificates. The base
  instrument is checked separately for ranking and responses.
* [Larger checks](wide.py) compare a full order-seven search with the
  prefix rule. At orders 7, 34 and 68, selected ranks are computed
  directly from the site lists. Episodes check the observations before
  the prescribed prefix is complete and the subsequent decisions on
  the residual tables. This does not enumerate every large name.
* [Exact induction](recurrence.py) proves the unrestricted purchase
  formulas over the infinite family by checking the conditional Bellman
  identities and all competing actions on the entire induction range.
* [Controls](controls.py) check a decisive history, deliberate invalid
  inputs, the absence of premature singleton feedback and command-line
  replay in both the symbolic and optical modes. Optical checks exercise
  the discrete simulator. They do not test a physical apparatus.
