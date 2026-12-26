# The weighted region with three spare tests

Fix an integer $W\ge2$. At width $k+3$ and deadline $k+1$ the closure of
the achievable pairs over orders $k$ is precisely

$$
  x,y\ge0, \qquad x+(1+3/W)y\le 1/2.
$$

Here $x=(M-R)/(2N)$ and $y=(C-M)/(2N)$ with raw, mask and conditional
count control respectively. The upper bound is the one-cell inequality
in the [paper](../../paper/masks.tex). The construction changes only one
detector by name. Both settings have largest class $W$, identical complete
partitions of the names, identical labeled projections through $k$
even stratified by complete class size, and matching sorted profiles of
complete class sizes on **every** fixed batch. No signed permutation
relates the full response multisets. The identities of names certified
by a fixed batch **can change**.

## Construction

Use $k$ context columns $c=(a,e)$, with $t=k-1$ ordinary context bits
$a$ and one detector $e$. Set $p=\operatorname{parity}(c)$. Three payload
bits are denoted $i,j,s$, printed in that order. Each context contributes
one unit marker. It is 010 on A at $p=0$, 100 on A at $p=1$, and the
other of these two words on B. Pair these markers by changing just $e$,
at the same $a$ and payload. All further sites are identical on the two
settings by name.

| Mode | Further sites | Names per context | $R$ | $M$ | $C$ |
| --- | --- | ---: | ---: | ---: | ---: |
| $Y_0$, $p=0$ or $Y_1$, $p=1$ | $110_W,000,001$ | $W+3$ | $W$ | $W$ | $2W$ |
| $Y_0$, $p=1$ or $Y_1$, $p=0$ | $000_W,110,111$ | $W+3$ | $W$ | $W$ | $2W$ |
| $X$ | $000$ | $2$ | $2$ | $4$ | $4$ |
| $Z$ | none | $1$ | $2$ | $2$ | $2$ |

The subscript denotes multiplicity and unmarked sites have unit size.
The last three columns give **homogeneous** totals divided by $2^k$.
In every mode the difference of the payload multisets at $c$ is exactly
$(-1)^p(\delta_{010}-\delta_{100})$, supported on unit classes. Missing a
context bit cancels this difference even when retaining every payload
position. Missing all payload bits also cancels it. Hence projection
agreement through order $k$, stratified by complete class size, holds for
**any** assignment of modes to contexts.

The distinction from a detector reversal on all names is important.
When $p$ changes in either homogeneous $Y$ mode, the shared heavy
class changes from 110 to 000 or conversely. This prevents an early
payload purchase from leaving a spare branch for extra successes.

## Homogeneous optima

At a fixed setting and parity the context is uniform on its parity
half. The first $k-1$ distinct context answers in request order are free
uniform bits. The last is fixed by parity. Changing two unseen context
bits preserves the payload and changes the full class, so a success
requires at least $k-1$ context purchases. Giving the first $k-1$
answers on a prepaid tape leaves at most two further purchases on
successful paths. Each tape contains every payload case at each parity
with the original multiplicity. A policy attempting a third further
purchase cannot succeed there. The last context answer, with the known
parity of the tape removed, is simply $p$. Conversely the tape can
be read first. This argument bounds raw and known-setting scores.
For $Y$ the masks never distinguish the settings because the only
potentially discrepant extensions have all $k$ context bits and a
payload bit, and have full support. In $X$ and $Z$ the upper bounds on
the informed scores follow from the total number of names.

For $Y_0$ the finite two-purchase table on a tape is

| $p$ | A | B |
| --- | --- | --- |
| 0 | $110_W,000,001,010$ | $110_W,000,001,100$ |
| 1 | $000_W,110,111,100$ | $000_W,110,111,010$ |

Buying $p$ first permits one heavy success per setting and parity
with counts. The number giving $i=1$ differs by one, so the controller
knows which isolator to use. Without counts either $i$ or $j$ isolates
the heavy class on one setting and none on the other. The bit $s$
earns two unit successes pooled at each parity. Thus the pooled raw
optimum following this opening is $2W$.

After buying $i$ first, on **either** answer the best pooled scores
from $p,j,s$ are respectively $W,2,2$. In each setting separately
each choice on each answer earns at most $W$. The opening $j$ has
the same bounds. After buying $s$ first only its positive branch
permits any success, at most four pooled or two per setting.
Consequently the raw and mask optima are $2W$ per tape for $W\ge2$.
The known-setting upper bound of $2W$ per arm is attained with counts.
Mode $Y_1$ is obtained by swapping the settings and complementing $p$.

For $X$, after $p$ a common last choice earns two pooled successes on
each answer and the mask earns four. After buying $i$ first its positive
branch permits two pooled successes and its negative branch at most
two. The same holds for $j$. The constant $s$ cannot help. Thus
$R=4$ and $M=C=8$ per tape. For $Z$ parity alone resolves every name
in each setting. Dividing each tape's totals by two gives the table.

## Profiles, the guard and signed permutations

Take odd $t\ge5$ and integers $1\le b<d\le(t-1)/2$. At ordinary
weight $h=|a|$ let $r=\min(h,t-h)$. Use $Z$ for $r<b$, $X$ for
$b\le r<d$ and $Y_{\mathbf 1[h>t/2]}$ for $r\ge d$. Add one unchanged
unit site 101 for each value of $e$ at $a=0$. The guard has a fresh
payload and contributes exactly two names per setting.

On a fixed batch observing all context bits, compare each $Y$ context
on A to the context on B with $a$ complemented and $e$ fixed. This
complements $p$ and exchanges $Y_0,Y_1$, so the **whole payload table**
agrees. In $X,Z$ compare with the same $a$ and the opposite $e$, which
also preserves the guard. If any context bit is omitted, even the
labeled laws agree as above. This proves all the profile statements.

Let $X,Y$ now denote numbers of contexts in the respective modes,
with both $Y$ polarities combined. Let $N$ include both guard names.
On either arm the counts of ones, in strictly decreasing groups, are

$$
 e:\ N/2,\quad a_\ell:\ (N-2)/2,\quad
 i:\ (N-2-X)/2+2,\quad j:\ (N-2-X)/2,\quad s:\ Y+2.
$$

Indeed outside the guards the ordinary weights are symmetric under
complementation. At each $a$ the two values of $e$ balance marker
contributions and exchange the heavy polarities in $Y$. The strict
ordering uses $X>4$ and $Y>0$. Therefore only $e$ can be complemented
and only the ordinary context columns can permute. Permuting these
columns is already a symmetry of each table. Leaving $e$ unchanged
fails on a marker. Complementing it fails on the heavy words in $Y$.
This excludes every signed permutation of multisets.

Fixed named certifications are a separate condition. For example in
$Y_0$ with $p=0$, buying $c,i$ resolves the unchanged 110 class on A
but the 100 marker contaminates it on B. The construction explicitly
does not preserve this condition.

## Closure

Prepay $t-2$ ordinary context bits. This is valid by the paper's common
prefix argument. The ordinary bits are exchangeable and every padded
path leaves just two tests unread. If a prepaid purchase is pending at
the final disclosure, all three remaining tests are ordinary context
bits and equivalent. Otherwise the disclosure occurs after the same
measurements as in the original tree. Thus the policy can be reordered
without loss for each view.

For a prepaid prefix of weight $q$, the remaining ordinary weights are
$q,q+1,q+2$. If their modes agree and the guard is absent, the residual
problem is homogeneous at order three, up to the known parity of the
prefix, and the table is exact. There are at most five mode boundaries.
At most
$$
 1+10\binom{t-2}{\lfloor(t-2)/2\rfloor}
$$
prepaid prefixes encounter any boundary or the guard. On each such
prefix the actual integer score and the summed homogeneous prediction
both lie between zero and $16(W+3)+4$. The normalized error therefore
tends to zero as $O(t^{-1/2})$ for fixed $W$.

For a desired pair $(x,y)$ in the triangle, take the respective
**name** fractions of $X,Y,Z$ to be
$$
  2x,\qquad 2(W+3)y/W,\qquad 1-2x-2(W+3)y/W .
$$
Convert to context fractions by dividing by $2,W+3,1$ respectively
and renormalizing. Choose quantiles of $\min(|a|,t-|a|)$ in the order
$Z,X,Y$, keeping at least one folded layer in each range. The largest
layer is $O(2^t/\sqrt t)$, so these nonempty ranges cost vanishing
error even at extreme target fractions. The two guard names have
vanishing mass. This proves the full closure.

## Executable checks

Run `python3 -BS -m tools.weightedregion --only frontier projection` from the repository
root. The retained outputs are [frontier.json](receipts/frontier.json)
and [projection.json](receipts/projection.json). The checker is an
independent standard-library implementation. It optimizes over all
adaptive orderings without prepayment in small cases, verifies the
homogeneous values, checks the prepayment formula against unrestricted
search at $k=6$ for four weights, and audits all fixed profiles, the
signed-permutation obstruction and named disagreements there. It checks
the guard and column counts on additional $k=8$ examples. Its negative
controls cover the $W=1$ failure of the homogeneous score and the lack
of profile agreement with only one $Y$ polarity.

## Exact scope of the named disagreements

For the guarded construction **exactly five** fixed batches change any
named certification. In the following table $c$ means all context tests,
including $e$. Counts refer to distinct names whose binary certified
status changes between settings.

| Batch | Disagreeing names |
| --- | ---: |
| $c,i$ or $c,j$ | $WY+X+2$ |
| $c,i,s$ or $c,j,s$ | $(W+1)Y+X$ |
| $c,i,j$ | $2$ |

Indeed the only names changing readings are markers. With all contexts
purchased, each marker has the same certification status at the two
values of $e$ where that name appears. For $Y$ one leading bit, with
or without $s$, leaves another matching word. Both leading bits
isolate the marker. In $X,Z$ the common sites at a given $a$ are the
same for both detector readings. The unchanged heavy class in each
$Y$ context switches status on either single leading bit. Adding $s$
also switches the common light at $s=0$. In $X$ the unchanged 000
switches when exactly one leading bit is tested. The two unchanged
guards switch when a leading bit is tested without $s$, including
when both leading bits are tested.

If any context is omitted, unchanged names have identical statuses
by the labeled profiles. A marker cannot change status if $e$ is
unmeasured. With at least two ordinary context bits missing, a second
marker of the same payload exists by flipping two missing bits. With
just one missing ordinary bit and no leading bit, the other marker
already blocks certification. With a single leading bit, any possible
$Y$ context blocks certification, since its common sites with $s=0$
realize both readings. In the absence of such a context the common
sites are independent of $e$. With both leading bits, only the guard
can match a marker, again independently of $e$. This exhausts the
batches.

The fraction of batches changing any named outcome thus tends to
zero even among fixed-size batches at each size. It is
$2/\binom{k+3}{2}$ at size $k+1$, $3/(k+3)$ at size $k+2$ and zero
elsewhere. These few batches are strategically important. Their
small fraction cannot be interpreted as worst-case agreement.
