# Two of the supplied coordinates are necessary and sufficient

**Claim.** Use the same subset of the current 34 coordinates for every splitting test. A rule can read those projected vectors jointly and see the legal mask. Two coordinates suffice for count-optimal final purchases with arbitrary clean class sizes. No one coordinate suffices, even at $N=16,m=7$ with two or three previous purchases. This measures the number of original coordinates. A separately engineered scalar, a remembered earlier feature matrix or access to the raw table is outside the lower bound.

## Which two?

The [encoder](../../probefork/selector.py) sorts the branches by row count and then by class count. Write $a$ for the smaller row count, $k$ for the number of classes on the larger side, breaking equal masses toward the larger class count, and $K$ for the total number of classes. The two coordinates are

$$
x_0=a/N,\qquad x_5=k/(k+1).
$$

For $K=2$ every split wins. For $K\ge3$, use the following ordering.

1. If $k=1$, the test isolates a strict majority class and is optimal.
2. Among the rest, prefer larger $k$. Only $k=K-1$ can earn a positive count, since only then is the smaller branch a single class.
3. At equal $k$, prefer larger $x_0$. That breaks positive-gain ties in class count by the number of certified rows.

The rule needs no input for $K$. With distinct complete words, minimizing $x_0$ alone is optimal because an isolating test has minimum side one. With exactly three classes, maximizing $x_0$ alone is optimal by the [balance argument](rule.md).

## Why one fails

Use the following two lists of decimal response words. Bit zero is the first test. Append `32,64,33,34,40,48` to each list. Both histories `5,6` and `4,5,6` with all responses zero use only splitting tests and leave precisely the displayed words. Tests 0 through 3 are the legal actions.

| Survivors | Gains | Swap these tests |
|---|---|---|
| `0,0,0,1,2,4,8,8,8,8` | 1, 1, 1, 4 | 3 and 0 |
| `0,0,6,6,10,10,13,13,13,13` | 4, 0, 0, 0 | 0 and 1 |

Each swap moves the unique optimal action. On the first table only coordinates `0,1,8,9,11,15,29` change anywhere. On the second table all seven of these stay fixed. Every coordinate thus hides one swap completely. A rule seeing just that coordinate faces an identical ordered input with two different required answers. Randomization cannot make it always correct. [The exact check](control.py) compares rational side statistics and repeats the test with the portable selector. [The record](evidence/control.json) includes the integer columns and both lists of differing coordinates.

## Realization in the numerical policies

Use the same single-channel readout as in the [rank proof](rule.md). The scalar code $g$ is linear between the following four knots, all on the 17-point grid.

$$
(0,0),\quad(1/2,3/2),\quad(5/8,5/8),\quad(1,1).
$$

Then $g(x_0)=3x_0$, and $t=g(x_5)$ equals $3/2$ for $k=1$ and $k/(k+1)$ otherwise. The normalization of $g$ is affine and can be undone within each hidden preactivation.

**One unit throughout the supported population range.** For $N\le M=24$, take the preactivation $x_0+276t$. Here $276=M(M-1)/2$. Distinct priorities in $t$ are separated by at least $1/(M(M-1))$. Their contribution therefore differs by at least $1/2$, and $x_0$ can oppose it by at most $1/2-1/N$. At equal $t$, unequal positive gains differ by at least $1/N$ in $x_0$. The SiLU output preserves strict order on positive inputs.

**Four units independent of any population limit.** This extension concerns the mathematical feature map in real arithmetic. Put $\phi(x)=x/(1+\exp(-x))$, $u=1/2+x_0$ and $z=1-t$. Use

$$
F=\phi(t)+2\phi(u)-\phi(u+z)-\phi(u-z).
$$

To see why it works, let $D=\phi(u+z)+\phi(u-z)-2\phi(u)$. All three arguments lie in $[0,3/2]$. Writing $\sigma$ for the logistic function,

$$
\phi''(x)=\sigma(x)(1-\sigma(x)) [2-x\tanh(x/2)]
$$

is positive, strictly decreasing and at most $1/2$ there. Integration twice gives

$$
D=\int_{-|z|}^{|z|} (|z|-|v|)\phi''(u+v)\,dv.
$$

Thus $0<D\le z^2/2$ and $D$ decreases strictly with $u$ at fixed $t$, since $z$ is never zero. Equal-$t$ preferences are correct. For $k\ge2$, increasing $k$ by one raises $\phi(t)$ by at least $1/[2(k+1)(k+2)]$ because $\phi'\ge1/2$ on the positive half-line. The entire new penalty is at most $1/[2(k+2)^2]$, strictly smaller. For $k=1$, $\phi(3/2)-1/8>\phi(1)$ establishes priority over all other splits. This proves the ordering.

The [numerical check](evidence/control.json) separately exercises both constructions through 24 rows. The four-unit version has much smaller finite precision gaps. The one-unit bounded form is preferable for this size range. Neither construction uses learned final-choice labels.

## Tight preactivation margin at 24 rows

For a fixed population cap 24 the generic multiplier 276 above can be lowered. In the score $x_0+C t$, **strict ordering for all menus requires and suffices that $C>272/3$**. A preactivation gap of at least $1/N$ requires and suffices that $C\ge102$. The recorded numerical deployment check uses the generic multiplier. The following calculation and rational regression test address the exact threshold.

Suppose the positive test isolates a minority class of mass $a$ and a zero-gain test has smaller side of mass $b$ containing $r\ge2$ classes. Then the priority difference is $(r-1)/(K(K-r+1))$. Since $b\le N-K+r$, the multiplier needed for gap $\delta/N$, $\delta\in\{0,1\}$, is at most

$$
\frac{K(K-r+1)}{N}\left(1+\frac{N-K+\delta}{r-1}\right)
\le \frac{K(K-1)(25+\delta-K)}{24}.
$$

The expression is maximized first at $r=2$ and then at $N=24$. The last cubic takes its largest integer value at $K=17$ for either $\delta$, tying $K=18$ for $\delta=1$. This gives the stated bounds. Two positive minority isolations already have equal $t$, and a majority isolation has at least $1/2$ advantage in $t$.

For tightness take five-bit codes $0,\ldots,15,31$, with eight copies of zero and one of each other word. Append a test positive only on 0 and 1. The fifth bit is the sole isolating test. The final test has $b=9,r=2$. The fifth bit's score advantage over it is $C/272-1/3$, as checked in [test_suffix.py](test_suffix.py).
