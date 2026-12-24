# When a partner baseline helps each arm and hurts their sum

This post-design example analyzes the [priority and paired assignments](../../experiments/incentives/PROTOCOL.md) before gradient clipping. It makes no assumption about convergence. In particular, it is possible to reduce variance on each arm separately and still **increase** the variance of their joint update.

## The covariance term

Condition on both instruments, the true row and the current policy. Suppose the two arms use independent action noise and the score identity holds exactly. Write $Z_i=\nabla\log\pi_i$ for the vector of measurement scores from arm $i$, $A_i$ for the conclusive bit and $W_i=A_i+(R_i+1)/(2N)$. Consider the unnormalized measurement gradient

$$
G_t=G_0-tH,\qquad
G_0=W_1Z_1+W_2Z_2,\qquad H=A_2Z_1+A_1Z_2.
$$

Priority uses $t=0$. Paired uses $t=1$. Since $\mathbb E Z_i=0$, the expected update is unchanged for any fixed scalar $t$. Let $p_i=\mathbb E A_i$ and $g_i=\mathbb E[A_i Z_i]$. The trace of the covariance changes by $t^2 M-2tL$, where

$$
\begin{aligned}
M &= \mathbb E\|H\|^2
 =p_2\mathbb E\|Z_1\|^2+p_1\mathbb E\|Z_2\|^2+2g_1^\top g_2,\\
L &=\mathbb E[G_0^\top H]
 =p_2\mathbb E[W_1\|Z_1\|^2]+p_1\mathbb E[W_2\|Z_2\|^2].
\end{aligned}
$$

The cross terms in $L$ vanish by independence and zero-mean scores. Those in $M$ can be positive or negative. Ignoring $2g_1^\top g_2$ counts the marginal changes only. When $M>0$, the optimal fixed scalar at this conditioning is $L/M$. The ratio need not be known. Fitting it on the same random actions would require its own bias analysis.

## A check on the seven-test pair

In either [matched instrument](THRESHOLDS.md), take the singleton with $(y_0,y_1,y_2)=(1,0,0)$. The first two tests $y_0,y_1$ leave two singleton candidates. For the last purchase, choose $y_2$ with probability $q$ or the tag with probability $1-q$. The tag cannot distinguish them. With a reader that correctly handles these records, both the conclusive bit and signed reward equal the Bernoulli outcome $I$. For a shared scalar logit, $Z=I-q$. Put $\epsilon=1/(2N)$ and $D=q^2(1-q)$. Substitution gives the changes from priority to paired

$$
\begin{aligned}
\Delta_{\text{one arm}} &= D[1-2\epsilon-2(1+\epsilon)(1-q)],\\
\Delta_{\text{sum}} &= 2D[(1+2\epsilon)q-4\epsilon].
\end{aligned}
$$

With $N=16$, **every** $2/17<q<6/11$ gives a strict sign reversal. At $q=1/4$ the variance drops by $117/4096$ in each arm. The variance of the sum rises by $27/2048$. The optimal scalar is $103/224$. Averaging the two gradients divides the change for the sum by four.

[Exact enumeration](baseline.py) checks all four possible joint actions using rational probabilities. Run `python -BS -m tools.creditcheck.baseline`. The example concerns raw scores under an ideal Bernoulli policy. Rounded sampling, parameter updates over time, normalization, joint clipping and Adam are outside the statement.
## What happens at the actual fitted weights?

We also evaluated both raw estimators at each of the **same 48 fixed checkpoints**. These comprise the 12 seeds, two reader coordinates and the two priority and paired training objectives. We used the original [seven-test synthetic pair](THRESHOLDS.md) with critical weights 15 and 7, all 16 true rows and both horizons. Each variance conditions on the row and checkpoint. The numbers below then average the traces of those conditional covariances over rows and checkpoints. They exclude variation in the conditional means across rows and across seeds.

| Purchases | Probability of a conclusive record | Priority trace | Paired trace | Checkpoints with larger paired trace |
|---:|---:|---:|---:|---:|
| 3 | 0.46678 | 0.009298 | 0.025661 | 48 / 48 |
| 4 | 0.99754 | 0.051493 | 0.003390 | 0 / 48 |

For each fitted actor the paired estimator increased the average conditional variance at three purchases and decreased it at four. At three purchases, 14 of the 768 individual checkpoint-row cases exhibited the stricter reversal above. Both marginal variances fell but the variance of their sum rose. Differences up to $10^{-10}$ were treated as ties. At four purchases all 768 differences for the sum were negative. The 48 checkpoints share twelve random seeds. These counts are descriptive.

This calculation uses one constructed pair. It does not identify the effect of clipping, optimizer dynamics, training on the full circuit library or transfer to the optical test cohorts. It compares estimators at fixed weights, with no refitting.

### Enumeration

For each truth and arm we summed over all $7!/(7-h)!$ possible ordered purchases at horizon $h$, giving 1,612,800 weighted paths in total. The observations on each path are deterministic. Conditional on a path let $v$ be the probability of proposing the full surviving set and an acceptable verdict. The proposal part is the product of the inclusion probability at mismatch count zero and the exclusion probabilities at every occupied positive count. The verdict factor sums probabilities over exactly the valid choices on that set. With $A$ determined by the path, $W$ equals $A+\epsilon(1+A)$ with probability $v$ and $A$ otherwise.

[The first calculation](moments.py) obtains measurement scores from the analytical derivatives of the two posterior split heads. [A second implementation](complex_scores.py) differentiates complete path probabilities by the complex-step method. It enumerates the 16 joint outcomes of both evidence bits and both report-validity bits to recompute the covariance, without using the formula for $M$ and $L$. Both evaluate the ideal categorical law in double precision. Neither assumes the finite pseudorandom schedule samples that law exactly.

~~~sh
python -B -m tools.creditcheck.moments
python -B -m tools.creditcheck.complex_scores
~~~

See the [checkpoint-level record](moments.json) for both estimators and the cross term. The reported optimal common scalar divides mean $L$ by mean $M$ within each training group and horizon. No updates were trained using this scalar.
