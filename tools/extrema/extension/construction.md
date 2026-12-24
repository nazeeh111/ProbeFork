# Constructions with few common rows

Let $q=k+1$. In both constructions the probes are the $q$ bits of $x$ and two flags $u,v$. The changing part of arm $\theta$ consists of every $x$ of parity $\theta$ with flags $00$. The common rows use flags $10,01,11$. We give two families because a small gap in optimal counts and a gap in the benefit of adaptivity are different requirements.

* At $q\ge6$ the value-gap family has $N=2^k+2q-2r+6$ rows, where $r$ is the largest integer with $r(r+1)/2\le q$. Its adaptive losses are six and five rows.
* At $q\ge5$ the benefit-gap family has $N=2^k+2q+2$ rows. Its adaptive losses are five and six rows, and the best fixed subset loses six in both.

These are mathematical response tables. The probabilities differ by $1/N$ at each order. A loss counts a row in a nonsingleton cell. The claims concern the uniform prior and a depth-$q$ budget.

Use $e_i$ for the unit vector with bit $i$ set. All vector sums are binary. Omitting any bit of $x$ makes the labeled laws agree. For a subset containing all of $x$, compare the common rows lying in the cell to which a changing row would be added at each location. The indexed profiles agree if the histogram of those counts on even locations equals that on odd locations. When neither flag is observed this uses the multiplicity at each location. When one flag is observed it uses only the common row matching its zero outcome. When both are observed all rows are distinct. For both families the two locations carrying $10$ or $01$ have opposite parity, and the single $11$ locations divide evenly by parity.

## A value gap with $2^k+2k-2\sqrt{2k}+O(1)$ rows

Divide the $q$ bits into $J=\{1,\ldots,s\}$ and $I=\{s+1,\ldots,q\}$, where $s=q-r\ge3$. Put $b=s-\binom r2$, so $0\le b\le r$. Let $t=e_1+e_2+e_3$. Use these common rows.

| Locations | Flags |
| --- | --- |
| $0,t$ | $10,01,11$ at each |
| $e_j$ for $j\in J$ | $11$ |
| $e_i+e_{i'}$ for unordered distinct $i,i'\in I$ | $11$ |
| $e_1+e_i$ for the first $b$ members of $I$ | $11$ |

Thus there are $s$ even and $s$ odd singleton locations. Change only probe $x_1$. Align the changing rows by the other coordinates and the common rows identically. The common rows with flags 11 at $0,e_1$ form a strictly refined old pair.

### Lower bound on losses

Keep only the triple at zero and the singletons at $J$ units and $I$ pairs. In any positive dimension $d=|I|+|J|$, this smaller table loses at least four rows at parity zero and at least three at parity one. For $d=1$ the triple at zero alone, together with the changing rows, suffices. At parity zero the four flag patterns at zero give no singleton. At parity one the regular bit isolates the sole changing row, and a binary split of four rows can certify at most one. A first regular test preserves this smaller construction on its zero child, possibly with a smaller $I$ or $J$.

For a first flag test the negative branch has one row beyond the capacity of its $2^{d-1}$ leaves, costing at least two. On the positive branch, identifying the 11 row at zero requires the other flag to distinguish its companion at zero, all of $J$ to exclude each unit, and at least $|I|-1$ of $I$ to exclude every pair. This exceeds the $d-1$ remaining tests. At least two more rows are lost.

Now include the triple at $t$, keeping these same singletons. The lower bounds rise to six and five. For a regular probe with $t_j=1$ the zero branch still contains the smaller construction. The one branch loses at least two from its parity class and the 10 and 01 rows at $t$. Indeed, with two such rows at any one location, a first flag exceeds the capacity on its negative branch, while a regular probe keeps the two rows together in one child. The base case is three rows but only two leaves. A regular probe with $t_j=0$ leaves the two-triple construction on its zero branch and allows induction down to dimension three.

For a first flag, the positive branch still loses at least two by the preceding center argument. The negative branch has a full parity class and two extra rows with the remaining flag set at locations at distance three. It loses at least four. A regular probe that separates those locations sends one extra beyond capacity to each child. A regular probe not separating them keeps the same situation on one child. Querying the spare flag leaves at least four changing rows with too few measurements to identify any. This proves the lower bound. Adding the $b$ remaining rows cannot decrease it.

### Policy attaining the lower bound

Ask $x_1$. On one, ask $x_2$. On $x_2=1$ only the triple at $t$ accompanies the changing rows. Ask $u$, use $v$ to split its positive branch, and on its negative branch read all but one remaining regular coordinate. The 01 row at $t$ collides with one changing row, losing two. On $x_2=0$ all common rows have flags 11. Ask $u$ to separate them. Their $I$ bits distinguish them with $r\le q-3$ purchases. The changing rows need all but one remaining regular probe.

On $x_1=0$ the smaller construction remains. Ask the rest of $J$, then all but the last bit of $I$, until a one is seen. At a first one in $J$ there is just one common row. At a first one in $I$ the common rows left are distinct unit vectors on the unasked $I$ bits. In either case ask a flag and read all but one of the remaining coordinates. These observations identify every row in the branch. If no one is seen ask the last bit of $I$, attaining the one-dimensional bound. This gives the claimed losses. The upper bound consequently differs from [the large-order lower bound](asymptotic.md) by a bounded number of rows.

## Adaptivity helps in only one arm with $2^k+2k+4$ rows

Here $t=e_1+e_3+e_4$. Let $Z$ be any $q-3$ distinct, nonzero, even-weight words supported on indices $3,\ldots,q$ excluding $e_3+e_4$. This is possible because $2^{q-3}-2\ge q-3$. The common rows are

| Locations | Flags |
| --- | --- |
| $0,t$ | $10,01$ at each |
| $e_2$ and all $e_2+e_i$ for $i\ne2$ | $11$ |
| $e_1+z$ for $z\in Z$ | $11$ |
| $e_1+e_2+e_3+e_4+e_5$ | $11$ |

There are $q-1$ even and $q-1$ odd singleton locations. Choose $x_4$ as the changed probe. The 11 rows at $e_2$ and $e_2+e_4$ are an old pair split in both arms. Alignment and profile equality follow as before.

### Lower bound on losses

First retain just the two rows at zero and the 11 rows at $e_2$ and all $e_2+e_i$, $i\ne2$. Call the distinguished coordinate 2 the center coordinate in this argument. The loss in dimension $d$ is at least $3+\theta$.

* At $d=1$ this follows by inspecting the four rows. A first ordinary coordinate other than the center coordinate leaves the same smaller construction on zero.
* A first flag exceeds capacity in its negative branch. In the positive branch the center 11 row must distinguish itself from each of its neighbors using all $d-1$ noncentral bits. Those bits do not distinguish it from the row at zero. Each branch therefore loses at least two.
* A first center coordinate at $d\ge2$ gives a zero branch with two extra rows at one location, costing at least two. The one branch contains an 11 row at a center and at every neighboring location. On the center path all remaining regular probes are necessary to exclude those neighbors. If all are used, the final bit splits the center and its last neighbor. Exactly one of these locations contains a changing row with the same regular responses. Thus the one branch also loses at least two.

Add the 10 and 01 rows at $t$, which has weight three and misses the center coordinate. A noncentral regular probe either separates the two locations, adding two losses on its one branch, or retains the same two-location problem on zero. For a flag root the positive branch still loses two and the negative branch loses four by the distance-three argument above. At a center-coordinate root the one branch still loses at least two. The zero branch contains the two pairs at distance three and loses at least four. Indeed a first separating coordinate costs at least two in each child, a nonseparating coordinate keeps the problem in one child, and a flag costs at least four in its negative branch. These cases establish a lower bound of $5+\theta$ for the full table.

### Adaptive and fixed policies

Ask $x_1$. On one, ask $v$ and read $x_3,\ldots,x_q$. On the $v=0$ branch one common row collides with a changing row. For $v=1$ the projections onto $x_3,\ldots,x_q$ are zero, $e_3+e_4$, the distinct members of $Z$, and $e_3+e_4+e_5$. Hence the entire branch loses two.

On $x_1=0$ only the first smaller construction remains. Scan $x_3,\ldots,x_q$ until a one occurs. On a first one, ask $u$ to separate the sole 11 row from the parity class. The remaining unscanned bits other than $x_2$ suffice to identify all changing rows. If all scanned bits were zero, ask $x_2$ to attain the one-dimensional loss $3+\theta$.

The fixed subset $v,x_2,\ldots,x_q$ loses six. On the negative branch the 10 rows at zero and $t$ each collide with a different changing row. On the positive branch only the two 11 rows at $e_2$ and $e_2+e_1$ collide. Six is optimal because the fixed profiles match and arm one cannot do better even adaptively.

## Reproduction

From the repository root run `python3 -I -S -B tools/extrema/extension/reproduce.py bounds`. The [value](clique.py) and [benefit](strong.py) programs check every required indexed profile and labeled law, and optimize by an exact recursion through $k=8$. They align row labels and use ProbeFork's Oracle through $k=7$. The constructive policies are replayed through $k=13$ and $k=12$ respectively. See the [value output](clique.txt) and [benefit output](strong.txt).

The [independent solver](audit/direct.cpp) checks all partial assignments through $k=13$ for both constructions. For the benefit family it enumerates every admissible choice of $Z$ at orders four, five and six, then checks one choice at each higher order. At order six this covers 1,001 choices. See [the full output](audit/direct.txt).
