# Four signs determine the scope of a learned identification rule

[Integer proof](LeafRule.lean) · [Minimal test set](LeafProbes.lean) · [Planning proof](LeafPlanning.lean) · [Python rule](../../probefork/leaf.py) · [Replay receipt](receipt.txt)

An unknown instrument may be in any of $M\ge1$ settings. A world is a pair of setting and specimen. Suppose a public transcript admits $s>0$ worlds and $n$ distinct specimen names. The repeat count $r=s-n$ counts occurrences after the first of each name. With two settings this is the size of the intersection of their live name sets. A public identity is justified exactly when $n=1$.

Consider a logit $a/s+2br/s+c$ and classify by whether it is **strictly positive**. Clear the denominator $s$ and a common positive denominator of the three coefficients. This gives the integer sign test $a+2br+cs>0$ with rescaled coefficients. Given exact integers, [four_exact](LeafRule.lean) proves the following four checks are necessary and sufficient for correct classification on **every** nonempty cell of **every** population with at most $M$ settings.

| Surviving worlds $s$ | Repeats $r$ | Required numerator |
| ---: | ---: | ---: |
| 1 | 0 | $a+c>0$ |
| $M$ | $M-1$ | $a+2b(M-1)+cM>0$ |
| 2 | 0 | $a+2c\le0$ |
| $2M$ | $2M-2$ | $a+4b(M-1)+2cM\le0$ |

The two decisive cells at $M=1$ each appear twice. Every test in the table can occur with just two possible specimens, one test separating their names and another indicating whether the setting is the first one. Buy both tests, just the name test, just the setting test, or neither. In each case follow the first setting's readings.

## Why only four

Set $d=2b+c$. Each name appearing $m$ times contributes $c+d(m-1)$ to the numerator in addition to the single common offset $a$. This is linear in $m$ on $[1,M]$. The four tests say that both endpoint contributions are strictly greater than $-a$ and at most $-a/2$. Thus $a>0$. A single name gives a positive numerator, while two or more give at most zero.

After checking $M=1$, [limit_exact](LeafRule.lean) proves the largest possible cap. If either one-setting check fails, the limit is zero. Otherwise it is

| Slope | Largest cap |
| --- | --- |
| $d>0$ | $\lfloor(4b-a)/(2d)\rfloor$ |
| $d<0$ | $\lfloor(a-2b-1)/(-d)\rfloor$ |
| $d=0$ | Unbounded |

The minus one is required because a zero score cannot certify a name. For example, $(5,1,-3)$ passes at two settings and rejects one name appearing in all three settings. Conversely $(4,2,-3)$ passes at two, where two names with two copies each give exactly zero. It incorrectly certifies two names with three copies each. The simple hand-written comparator $(3,1,-2)$ gives $3-2n$ at every cap.

## Every test is necessary for a sign-only audit

[sufficient_iff](LeafProbes.lean) characterizes **all** complete collections of sign tests on legal cells. Index the tested set by $(s,n)$. A collection is sufficient if every rule that agrees with the desired verdict on its tested cells agrees everywhere. This holds precisely when it includes all four boundary cells listed above, allowing coincidences.

To see why, put $k=M-1$. Each of the following rules disagrees with the correct verdict on exactly the indicated cell, even when we test arbitrarily many other legal cells.

| Missed cell $(s,n)$ | $a$ | $b$ | $c$ |
| --- | ---: | ---: | ---: |
| $(1,1)$ | $4k$ | $2k+1$ | $-4k$ |
| $(M,1)$ | $4k$ | $k-1$ | $-2k$ |
| $(2,2)$ | $4k+3$ | $k$ | $-2k-1$ |
| $(2M,2)$ | $2k+3$ | $k+1$ | $-2k-1$ |

A deterministic, exact audit using only binary verdicts must query those cells even when it chooses each query adaptively. On a passing run, the rule for any omitted cell would give identical answers to every query. This argument does not limit algorithms with access to the parameters or to real-valued logits.

## What transfers

[LeafPlanning.lean](LeafPlanning.lean) uses the project's [binary decision trees](../../formal/Decision.lean). It proves the bounds $1\le n\le s\le Mn$ from distinct pairs of a name and a setting, and identifies a single name with agreement of the surviving worlds. The four-sign certificate implies equality of successful-world counts and total purchases for every tree. Empty branches carry zero mass. For any budget, finite test menu and common restriction on trees, the same trees maximize success and then minimize purchases. The restriction may fix the first action, for example.

The agent still needs a planner and a reporter. This result applies when a planner scores leaves with the thresholded predicate. It does not certify the unthresholded policy, the learning dynamics, the truth of the physical model, or a claim that a particular fit passes. The Lean arithmetic begins after conversion to integer coefficients. Floating-point inference and the Python implementation are outside the formal theorem.

## Replay

From the repository root with Python 3.11 or later, use the [project Lean pin](../../formal/lean-toolchain) with `leanexport`, `leanchecker` and `lean4lean`.

~~~sh
sh tools/leafproof/check.sh
~~~

The [script](check.sh) compiles in a fresh directory under `work/leafproof26`. It checks [nine theorem roots](LeafChecks.lean), validates transitive axioms against an independent inventory of exported declarations and replays the same export with Lean and Lean4Lean. Four [false assertions](Rejected.lean.in) must be rejected. The additional [Python check](audit.py) exercises synthetic inputs with integer coefficients from $-5$ through 5, caps 1 through 16 and one to four names. It can be run separately with `python -BS -m tools.leafproof.audit`.
