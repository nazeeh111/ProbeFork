# A sharp proof advantage with four purchases

[Model](../../docs/retest.md) · [Exact results](receipt.json) · [General proof](../../article/reset-proof.tex) · [Finite linear programs](../resetlp/README.md) · [Integer optimizers](../resetcheck/solver.py)

An experimenter can make at most four purchases. Each ordinary test gives one fixed bit of a retained specimen. One sensor can be bought repeatedly, with an independent fair setting each time. Achieving the best proof coverage can have different consequences for guessing accuracy, even at the largest possible ratio of adaptive to fixed coverage.

| Uniform names | Adaptive proof | Fixed proof | Best guessing on either | Best guess at optimal adaptive proof | Best guess at optimal fixed proof |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 7/48 | 1/16 | 3/4 | 23/32 | 2/3 |
| 28 | 1/8 | 3/56 | 3/4 | 3/4 | 5/7 |

In each case the adaptive-to-fixed ratio is **7/3**. A wrong setup must have zero probability of the record for a proof. Guessing always picks the more probable setup. The last two columns optimize guessing among policies that maximize the corresponding proof probability.

## Read the construction

The [generator](witness.py) uses ordinary tests $a,p,q,h,t$ and, in the second case, a neutral indicator. The two arrangements choose privately between sensor versions X and Y or X and Z respectively. Think of a target pair as two names indexed by $i=0,1$. Within each pair $X=i$. All targets have $t=0$.

| $apqh$ | Target pairs | Required ordinary tests after seeing a switch |
| --- | ---: | --- |
| 0100 | 3 | $a,p$ |
| 1010 | 3 | $a,q$ |
| 0001 | 2 | $h$ |

On the 28-name version every target has $Y=i$, $Z=1-i$. In the 24-name version reverse these assignments only on the 1010 group. In both cases only one arrangement per target can give a switch. Each distractor has $h=0$, one of $apq=000,110,001,100$, and either value of $t$. It gives $X=a\oplus t$ and $Y=Z=1-X$. A distractor can produce any sensor string in either arrangement. For each required bit in the table there is a distractor with $t=0$ differing only in that bit.

The 28-name version adds four neutral names with a dedicated indicator, ordinary $apqh=0000$, $t=0,1$ and $X=Y=Z=i$ for each $i=0,1$. A resolution-preserving comparison returns one on the first two target groups, $t$ on neutral names and zero elsewhere. Unoffered bits distinguish physical copies. The generator serializes and restores the instruments and checks the matching constraints. Frozen versions Y and Z have equal word counts.

## Optimal policy

1. Buy two independent sensor readings. If they differ, read $a$ and then $p$ for $a=0$ or $q$ for $a=1$. A one on that last test identifies the relevant target group. If it is zero the record remains unresolved.
2. If the first two readings agree, buy a third. If this changes the reading, buy $h$. A one proves the third group. Otherwise no proof is possible on this path.

A change at purchase two has probability 1/2 on varying targets. At purchase three the probability of a first change is 1/4. The prior mass proved is $(12/2+4/4)/(2N)$ for $N$ names. A fixed list can cover six favorable targets with two ordinary tests or four with one. Its best proof probability is $3/(2N)$. The [replay](__main__.py) checks the explicit policy on all settings, including unused setting draws. It also independently maximizes coverage and guessing, including the option to stop early. For joint optimization after three identical readings, use the last purchase on sensor $e$ for 28 names or on $a$ for 24. Stopping after three preserves the proof probability but reduces guessing accuracy to 5/7 or 5/8 respectively. The two parity circuits have 30 and 26 inputs, and both gratings use period 16.

## Reproduce

~~~sh
python -BS -m tools.retestbound
python -BS -m tools.retestbound --devices
python -BS -m tools.resetlp
python -BS -m tools.retestbound.limit
~~~

The second command needs Icarus Verilog and reruns gate signals and an independent diffraction calculation. Both commands also check the [flag designs](../../probefork/flags.py) at orders two and three through budgets eight and nine respectively, comparing each optimum and all nondominated deterministic fixed lists by score. The [rational tail check](limit.py) brackets the limiting normalized ratio between 1.151373961280993 and 1.151373961280994. The [proof](../../article/reset-proof.tex) gives the geometric error bound. These are exact finite calculations and an analytic limit. They do not measure how often a large gain occurs in an uncontrolled sample.
