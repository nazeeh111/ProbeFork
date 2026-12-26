# Equality and the smallest test menu at minimum support

[Depth bound](README.md) · [Instruments and verifier](compact.py) · [Decision and device checks](compact.json)

Write $L=2^k$. In the [two-arrangement model](README.md), a common first
purchase can cost at most $mL$ public wins. If it costs that much, the
separate optima **must both equal $3mL/2$**. This forces a particular
structure in every optimal tree. It also limits how small an example
can be.

* At least $5L/2$ names and $\lceil3(k+1)/2\rceil$ tests are needed.
* If the number of affected ordinary words is the minimum possible $L$,
  at least **$2k+1$ tests** are needed. We attain this width for every
  $k\ge2$ with distinct complete words within each setting.
* With this support and width, a fixed set of first $k$ tests on one
  optimal tree forces at least $7L/2$ names. We give equality examples
  at orders two and four. Population minimality in general remains open.

| Order $k$ | Budget | Tests | Names | Wins in each arrangement at $m=2$ | Loss on a common opening |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 5 | 14 | 12 | 8 |
| 3 | 4 | 7 | 36 | 24 | 16 |
| 4 | 5 | 9 | 56 | 48 | 32 |
| 5 | 6 | 11 | 144 | 96 | 64 |

The loss uses $2mN$ worlds across both arrangements. The examples
here are separate from the [marker construction](README.md). At orders
two and three some additional matching rules used by the generator
matter. We give a balanced 40-name version at order three below.

## What equality forces

Draw one of $N$ names and one of $m\ge2$ settings independently and
uniformly. Both stay fixed. All binary tests are ordinary, hence
determined by the name alone, except possibly test $e$. The arrangements
have identical full reading distributions and, for each batch of at
most $k$ tests and each outcome, identical counts of compatible names.
The budget is $k+1$. A win requires one name in the public evidence.

An ordinary word is the full list of ordinary answers. At such a word
$x$, let $f_r(x)$ count names capable of giving $e=r$ on A minus the
corresponding count on B. Call a word affected if either $f_0$ or $f_1$
is nonzero there. Equality of the complete reading laws fixes the
number of names per ordinary word and the mass at each answer.
An affected word must contain at least two names and support both
answers.

Let $U,W$ be the separate optimal win counts. Write $J$ for the loss
from $U+W$ when only the first action must agree. Suppose $J=mL$.
The [common-tree bound](README.md) gives $U=W$, and on **every**
A-optimal tree the A count exceeds the B count by exactly $mL$.
Indeed, reusing that tree on both sides is feasible with a shared
opening. The reverse statement holds for every B-optimal tree.

### The last two purchases

Fix an A-optimal tree. Call a leaf a gain if A wins there and B fails.
At each active history of length $k-1$, at most two leaves can be gains,
each of mass at most $m$. This follows by the two cases in the
[depth proof](README.md). Equality requires all $L/2$ such histories,
each with two gains of mass $m$, and no reverse gain.

If $e$ has already been bought or is bought next, the final tests
are ordinary. A gain has a sibling with more names on A than on B,
because the two child counts add to the same parent count. That sibling
must fail on A. It has positive mass in both arrangements, so B has at
least one name there. Thus these histories earn just $2m$ wins on A.

Otherwise the penultimate test is ordinary. Group the four possible
outcomes by the answer to $e$, considering the hypothetical split even
when a branch buys a different last test. For each answer to $e$, the
name counts summed over the penultimate bit agree between A and B.
A gain again forces strictly more names on A at the opposite bit.
If both branches buy $e$, only the two gains win on A.

If exactly one branch buys $e$, both gains occur there. The other
branch contains an affected ordinary word, by the strict count
difference at its hypothetical $e$ outcome. At least two names there
remain tied under **every** ordinary test. So at most one additional
leaf can win, contributing at most $m$. This gives $U\le3mL/2$.

Conversely, moving $e$ to the root preserves all $mL$ gain worlds on
A. Follow the original policy, reusing the known answer at its old
purchase and stopping at the cap on paths that would overrun. All
gain paths originally bought $e$. The same reasoning on B permits
at least $2mL$ wins across the two arrangements with this common
opening. Hence $2U-mL\ge2mL$, forcing $U=W=3mL/2$.

Consequently every one of the $L/2$ histories has the final form above.
Its first $k$ tests are ordinary. At one outcome of the last of these,
test $e$ gives two full gains. At the other, a final ordinary test gives
one full win. The latter wins involve $L/2$ different names, each alone
at its complete ordinary word. The [support bound](README.md) requires
at least $L$ affected words, each with at least two names. These two
sets are disjoint, proving $N\ge5L/2$.

### Width

Let $w$ be the number of available tests, including $e$. In an optimal
tree every successful path uses $k+1$ distinct tests. Moving a test to
the root preserves every success whose path used it. Summed over all
possible first tests, the forced optimal counts on the two arrangements
therefore total at least $(k+1)(U+W)$. Each common first test gives at
most $U+W-J$. Substitution yields $w\ge3(k+1)/2$.

A stronger conclusion holds if exactly $L$ ordinary words are affected.
Here is the elementary equality case of the support argument.

**Lemma.** Suppose a nonzero real array on binary words has zero sums
on every fixed assignment of at most $k-1$ coordinates. If its support
has $2^k$ words, there are $k$ coordinates realizing the whole binary
cube once. On those words every other coordinate is either constant,
a copy of a chosen coordinate or its complement.

**Proof.** This is immediate for $k=1$. Split on a nonconstant
coordinate. Each side has zero sums through order $k-2$, so each has
at least $2^{k-1}$ words and hence exactly that many. Use induction
to choose $k-1$ basis coordinates on side zero. Projecting the original
array to this basis gives zero. Side one must realize each address
exactly once, with opposite coefficient. By induction it too is a
cube, and these same basis coordinates form a choice of its independent
bits since they realize every address.

On either side the coefficients change sign across any basis bit
by the zero sums through order $k-2$. If another coordinate copies or
complements a basis bit on side zero, project onto that coordinate
and the other $k-2$ basis bits. Each cell has nonzero contribution
from side zero. Side one must use the same bit and polarity to cancel
it. Any other dependence gives zero or the wrong sign. Interchanging
sides gives the converse. A coordinate constant on both sides
separately is constant overall or a copy or complement of the splitting
coordinate. This proves the lemma.

Apply the lemma to a nonzero $f_r$. Its projections through $k-1$
vanish by batch matching with $e$ included. Its support must be all
$L$ affected words by minimality. A gain occurs at an affected word
and must separate it from every other affected word, since each
supports either answer to $e$. Thus its ordinary purchases must read
one coordinate from each of the $k$ classes of copies and complements.
The other success in the same two-step continuation shares all $k$
ordinary tests of the gains, with only the last ordinary outcome
different. This holds in both arrangements. If a class had just one
test, moving it to the root would preserve all wins on both sides.
Hence every class has at least two tests, and $w\ge2k+1$ including $e$.

### Population when the first $k$ tests form a fixed set

Here is a sharper bound with an extra hypothesis. Suppose the support
has size $L$, the width is $2k+1$, and **one** optimal tree on A uses
the same set of $k$ ordinary tests before its last decision on every
path. Then $N\ge7L/2$. The compact examples at orders two and four
attain this bound within that class.

First, each node buying $e$ in the last step of the A-optimal tree
contains exactly two names, since its two gains have total mass $2m$.
The two names have the same complete ordinary word. Otherwise they
would occupy singleton words whose full reading counts force the same
public verdicts on B. On A each name gives a fixed, different answer
to $e$. On B both names at that word can give either answer.
The $L/2$ such words are distinct. The B-optimal tree likewise gives
$L/2$ words, disjoint from the first set. Thus every affected word
holds exactly two names and wins for one arrangement.

Use the fixed tests as the $k$ address bits. At this width each has
one alternative test agreeing on all affected words after choosing
polarity. Neighboring addresses win for different arrangements, since
$f_0$ changes sign across a cube edge. Every A-winning address contains
just its affected pair, as its final $e$ split has total mass $2m$.
At every B-winning address $q$ there must be at least one extra name
for the additional ordinary win of the A-optimal tree.

Suppose such a $q$ has just one or two extras. Choose a bit $i$ whose
alternative differs from the address on an extra. Such a bit exists,
or that name would belong to the affected pair. Read the other $k-1$
address bits first. This opening still allows the optimum on A by
reordering. On B follow that reordered tree except at the node
containing $q$ and its A-winning neighbor. There use the alternative
test for $i$.

If all extras move to the neighbor, $e$ wins both names at $q$. If one
moves and one stays, each child now has one extra name and one affected
pair. A remaining ordinary test in each child separates its extra from
the pair, since their complete ordinary words differ. Either way, B
earns at least $2m$ at this node instead of $m$ in the shared tree.
That strictly improves the shared opening, a contradiction. There
must be at least three extras at each of the $L/2$ B-winning addresses,
giving $N\ge2L+3L/2$.

## A construction attaining the width bound

Use $2k$ ordinary tests, the bits of addresses $u,v$, and the single
variable test $e$. Bit zero comes first. Let $X$ be the response in
the first setting. The other $m-1$ settings use $Y$ on A and $Z$ on B.
We give the two versions explicitly. The argument allows any positive
multiplicities of the two settings.

### Which addresses to use

For each odd-parity $k$-bit word $q$, produce a list of even-parity
partners $p$. Partition the positions in order into blocks of four
and treat leftover bits as singleton blocks. For each four-bit block,
change only that block of $q$ in two ways, using

$$
 \rho(a,b,c,d)=(1-a,c,d,b)
$$

and its bitwise complement. For a singleton block, flip only that bit.
These give $g=2\lfloor k/4\rfloor+(k\bmod4)$ different partners. Call
the first one $p_0(q)$, using $\rho$ on the first block or flipping
bit zero if $k<4$. This is a bijection to the even words. Exactly the
first partner differs from $q$ at bit zero.

**Coverage.** Take exactly one address bit per position, choosing some
from $u$ and some from $v$. On rows $(q,p)$ all $L$ outcomes occur.
To see this, fix a desired outcome.

* If entire blocks are taken from one address or the other, use a
  changed block taken from $v$ for an even outcome. Inverting that
  block's parity-changing map gives an odd $q$. For an odd outcome
  take $q$ equal to the outcome and change a block taken from $u$.
* Otherwise change a block that uses both addresses. On its last
  three positions, $\rho$ cycles the inputs. If some but not all
  three positions come from $v$, exactly one input is used twice
  and one is missing. Choosing $\rho$ or its complement reconciles
  the two observations of the repeated input. Choose the missing
  bit to make $q$ odd. If all three or none come from $v$, there are
  no repetitions. The two choices of map change one or three selected
  bits, so one inverse has the required parity.

### Names and readings

For each site pair or guard pair take both $i=0,1$. For the reward
name put $x=q_0\oplus q_1$.

| Names | $(u,v)$ | $X$ | $Y$ | $Z$ |
| --- | --- | ---: | ---: | ---: |
| Site pair at every word $a$ | $(a,a)$ | $i$ | $i\oplus\mathrm{parity}(a)$ | $1-Y$ |
| Guard pair for each partner other than the first | $(q,p)$ | $i$ | $1-i$ | $1-i$ |
| One reward name for each odd $q$ | $(q,p_0(q))$ | $x$ | $1-x$ | $1-x$ |

The $L$ site pairs, $(g-1)L/2$ guard pairs and $L/2$ reward names give
$N=(g+3/2)L$. Ordinary words distinguish the groups in the table. Every
setting separates each pair. Only site pairs change between arrangements,
by swapping their two names in the alternative setting. Thus full
reading laws coincide even within each setting.

A batch containing $e$ and at most $k-1$ ordinary tests leaves a free
site bit whenever it contains any sites. Even and odd sites therefore
contribute equally many addresses, so the total name counts agree.
A batch omitting $e$ has the same names outright. Both answers at
each site have different name counts across arrangements. Exactly
$L$ ordinary words are affected.

### Why the first purchase matters

Guard pairs and reversed site pairs are always ambiguous. At an
aligned site, a successful path must buy $e$ and read all $k$ address
positions to exclude the other sites. Reading a mixture of the two
addresses fails by coverage, since every guard or reward name admits
both readings of $e$. Reading all of $u$ works on A at even sites,
and reading all of $v$ works on B at odd sites. The opposite choice
fails since every odd $q$ and every even partner occur on nonsite
rows.

On A buy all bits of $u$. At even addresses buy $e$. At odd addresses
buy bit zero of $v$. Its disagreement with bit zero of $u$ certifies
the reward name. On B start with $v$ and interchange the parity choices.
These trees win every attainable world, giving $3mL/2$ each. Starting
with any bit of the wrong address precludes all site wins, and the
tree for the other arrangement still identifies all reward names.

If $e$ comes first, fix its answer. After $j<k$ correct address bits,
at most $2^{k-j-1}$ reward names remain, by parity and the bijection
$q\mapsto p_0(q)$. Buying a wrong bit now precludes site wins, so at
most $m2^{k-j-1}$ worlds can win. The same bound holds for continuing
with correct bits by backward induction. At the last bit only one
parity can give a site win and a reward cannot be separated from the
site at its address. Stopping earlier cannot certify a name. Summing
over the two initial answers gives a ceiling of $mL$, attained by
finishing the correct address.

Thus starting with $u$, $v$ or $e$ permits exactly $2mL$ wins in
aggregate with separate continuations. A whole common tree also
attains this by using the optimum for A. Both losses are $mL$.

## Extra matching conditions and physical realization

The depth theorem compares A with B. The generator's
[family check](../../probefork/generate.py) also compares $X$ to
each alternative, including their intersections with each ordinary
test. The compact tables meet these additional conditions for $k\ge4$.
On the odd cube $q_0\oplus q_1$ is balanced and independent of every
individual bit, since at least two other bits remain. The first partner
just permutes and complements bits. Thus the reward names match all
required intersections. Every pair splits under each version. All
final classes have size one, and a reward changes inside its singleton
ordinary class. For a control select the first $N/2$ names in the
[listed order](compact.py), with all reward names last. This selects
whole pairs. Each address bit varies among rewards, so cannot agree
with the control up to polarity. Site and partner words distinguish
the address tests. Only the offered versions split site pairs.

In the compact 14-name and 36-name cases the stronger test fails.
At order two $q_0\oplus q_1$ is constant, and at order three it is
the complement of the remaining bit. A control alone cannot repair
these intersections. Both cases still meet the depth theorem's
assumptions and can be executed on the simulated devices. For a
fully matched order-two example see the [18-name design](README.md).

**A balanced order-three variant.** Keep all eight site pairs and
the same assignments of partners. For each odd $q$ use the following
names, always taking $Y=Z=1-X$.

| Partner | Values of $X$ for the names at this word |
| --- | --- |
| $q\oplus1$ | $1$ |
| $q\oplus2$ | $0,1,1$ |
| $q\oplus4$ | $0,0$ |

This gives 40 names and seven tests. In the final singleton classes,
the reward and the first member of each triple balance. In classes
of size two the remaining two members of each triple balance the
last pair. Each partner map is a bijection to the even words, so
cancellation holds for every address bit. Select the site and reward
names for a control with 20 positives. The argument for both losses
is unchanged. This variant has 32 distinct complete words per setting.

### Why five tests cannot pass the shared-apparatus check at order two

Here the assumptions are **two settings, four affected words,
maximal opening loss and a common first version $X$ on the same
ordinary apparatus**. If both $(X,Y)$ and $(X,Z)$ must pass the
generator's full family check, five tests are impossible. The
[marker construction](README.md) uses six, so six suffice.

Suppose there were five. Each affected pair wins on one arrangement
and hence splits under $X$. Both alternatives must induce the same
partition, so they also split that pair. For any final class size
$h$, at each complete ordinary word take the difference between the
positive counts of $X$ and $Y$ restricted to names in classes of
size $h$. Call this array $\Delta_h$. It vanishes at the affected
words. By the matching check its total and each ordinary one-bit
projection vanish. Yet the family requires a change of positive
count at some ordinary word.

No test in the first two levels of an optimal A tree can open an
optimal B tree. Moving such a test to the front on A preserves at least
three full wins in one two-step continuation. An optimal B opening
allows at most two full wins on A. This also holds with the roles
exchanged. Thus either both first-two menus are fixed or both
are adaptive. Indeed a fixed menu permits either of its two tests
first, whereas an adaptive one uses three of the four ordinary tests.

**Fixed menus.** The two disjoint menus each read one copy per
coordinate. Every extra name must occupy a losing address on A and
a losing address on B. This gives a two-by-two grid, with the two
possible addresses on either side separated by one bit. In each row
there are at least three extra names by the fixed-set bound, and one
must be a singleton ordinary word for the additional win. For $h\ge2$
each $\Delta_h$ has zero row and column sums and a zero entry in
the grid, hence vanishes everywhere.

In a nonsingleton ordinary word this also forces $\Delta_1=0$.
The two binary versions either agree or have complementary labels
on the same partition. Two singleton classes already balance. A
singleton paired with a larger class cannot change label without
changing the larger class's positive count. Thus $\Delta_1$ also
has a zero entry in the grid, and vanishes throughout.

**Adaptive menus.** Normalize polarities and name the two pairs of
ordinary tests $(x,y)$ and $(a,b)$. On affected words $x=y$ and
$a=b$, and A wins at equal coordinates. By the opening restriction
we can take A to start with $x$ and B with $y$. A then buys $a$
on zero and $b$ on one. If B makes the same choice as a function
of $y$, the requirement to lose on both arrangements allows extras
only at $0111,1000$ in the order $xyab$. Their first bits distinguish
them, so every $\Delta_h$ is zero.

If B reverses the choice, extras can occur only at $0111,1000$ or at
$(x,y,1,0)$. The first two have zero contrast separately by projecting
onto $b=1$ and $a=0$. A nonzero $\Delta_h$ would therefore require all
four words $(x,y,1,0)$ by the same grid argument. In addition $0111$
must be present. Otherwise, after $x=0$, buying $b$ isolates the
B-winning affected pair at $0011$. Buying $e$ wins both members.
Keeping the other branch of the A tree wins another full name on B,
exceeding the two allowed after this opening.

But after $x=0,a=1$ the A tree now has $0011,0010,0110,0111$.
Neither remaining ordinary test isolates a name, contradicting the
required extra win. Both menu cases are impossible.

## Reproduce

From the repository root with Python 3.11 or later, run

~~~sh
python -BS -m tools.depthcheck.compact
python -BS -m tools.depthcheck.compact --devices
~~~

Each command compares its section of [the receipt](compact.json).
Add `--print` to print a fresh section. The [solver](compact.py)
tracks names surviving under $X,Y,Z$. It allows early submission
and maximizes five integer objectives independently, the public
counts on A and B, their sum and both signed differences. It also
checks every mixed address projection and all name-count outcomes
through order $k$ for batches containing $e$. The checks include
orders two through five, the balanced variant and additional setting
counts three and five at the two smallest orders. In total they cover
11 decision problems and 10,506 batch outcomes involving $e$.

The device check requires Icarus Verilog. It reconstructs the four
tables through order four from gate networks and gratings. The three
versions of the optical test use the same pixel with different
references. An unoffered pixel distinguishes physically different
masks with the same installed responses. The [gate simulator](../verilog_replay.py)
and [direct optical sum](../optical_replay.py) independently reproduce
all 3,088 responses, including controls. The receipt reports the
additional family check separately.
