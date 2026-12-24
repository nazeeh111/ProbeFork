# What can be proved from a single terminal reward?

This analysis concerns the [joint policy](policy.py) on noiseless binary prediction tables. It uses the exact reward stated in [the protocol](PROTOCOL.md). Sampling a set and then a verdict is a structured action. An invalid submission returns −1, irrespective of how close it was. Each episode ends on that single response.

## When does the first learning signal arrive?

At a fixed history let $K$ be the number of independently sampled membership groups. Each group is either completely inside or completely outside the true set of surviving rows. This property holds for every partition considered here. Write $F$ for the number of groups inside. If every group starts with common inclusion probability $p$, then

$$
\Pr(\text{exact set})=p^F(1-p)^{K-F}.
$$

The reporter starts uniform over $m+2$ actions. Let $L$ count the valid actions once the set is exact. When the evidence is conclusive, $L=1$. Otherwise $L$ is the number of tests that split the survivors. Every such action gives a valid unresolved report, even if no measurement is affordable. Therefore

$$
q=\Pr(R>-1\mid \text{transcript})=
p^F(1-p)^{K-F}\frac{L}{m+2}.
$$

Coalescing two groups with the same required decision removes a factor $p$ or $1-p$. It increases the probability of the exact set for any $0<p<1$. The assumption about required decisions matters. Merging two rows that require different membership decisions can make the correct set unreachable.

The fixed baseline is −1. Before a valid submission arrives, every coefficient $R+1$ is zero. There is no entropy bonus, auxiliary loss, weight decay or previously accumulated optimizer state. Every parameter therefore stays at initialization. A first valid submission gives a nonzero membership gradient because at least one candidate survives. Condition on the *entire* stream of tasks, truths and test-sampling noise, and suppose measurements continue to use the initialized policy. The inclusion and verdict noises are independent across episodes conditional on this stream. Prior to a first valid submission the hypothetical and actual policy histories coincide. The conditional probability of no learning signal in the whole run is $\prod_i(1-q_i)$. The same argument applies within a batch whose actions are sampled before a single update.

This is a probability under the idealized sampling laws. In the computational study [the separate calculation](signals.py) reconstructs the actual seeds, measurements and sampled proposals up to and including the first successful batch. It checks the no-signal cases through the very last update. It evaluates the conditional product on the initialized trajectory stream, summing logarithms. This quantity is distinct from the fraction of accepted reports under the **changing** policy. A moving return baseline generally permits updates on all-invalid batches and breaks this argument.

### An exact tie in the measurement stream

The first audit stopped on a zero separation between two noisy measurement scores in the initialized rollout for seed 239, update 173, episode index 84 of the batch. The two columns have ten ones among sixteen rows. With no previous observations, both heads give uniform weights and the two split features are identical. The two sampled noises are also identical after the original schedule's binary32 rounding. Both values are 0.8296966552734375. The archive and independent calculation both choose index 5 ahead of index 6.

The verifier now checks every initial top gap at or below $10^{-9}$. It requires exact equality on a first purchase, recomputes every score as a rational number, checks the lowest-index choice and rejects any other near tie. [The audit record](evidence/ties.json) includes the complete noisy comparison. The training code, schedules, measured paths and learned checkpoints did not change. The analytic sampling law conditions on measurement noise. The representable discrete draws used by software approximate the stated continuous distributions.

### A finite bound before looking at any run

Take 16 rows, seven tests, uniform initial membership draws and exactly 18,432 episodes at each budget. After $h$ distinct measurements at most $7-h$ columns can still split the survivors. The row condition uses 16 draws. Therefore for **any** initialized experiment selector and any supported task stream,

$$
\begin{aligned}
\Pr(\text{silent under row exploration})
&\ge \left(1-\frac{4}{9\cdot2^{16}}\right)^{18432}
     \left(1-\frac{3}{9\cdot2^{16}}\right)^{18432}\\
&> 0.8035.
\end{aligned}
$$

Under count grouping there are at most $h+1$ nonempty groups and $L\ge1$. Hence

$$
\begin{aligned}
\Pr(\text{silent under count exploration})
&\le \left(1-\frac{1}{9\cdot2^{4}}\right)^{18432}
     \left(1-\frac{1}{9\cdot2^{5}}\right)^{18432}\\
&< 2.37\cdot10^{-84}.
\end{aligned}
$$

These are design-specific bounds on the first signal. They give no lower bound on the quality of the learned measurement policy or on correct classification of ambiguity. A sparse independent prior can materially change the calculation without changing the deterministic network class. We [test this separately](SENSITIVITY.md).

## Why valid submissions fix row membership

Let $v_d$ be the inclusion logit shared by rows with $d$ mismatches. The implementation accumulates log probabilities once per independently sampled group, including when several groups use the same parameter. Write $M_{id}$ for the number of independent groups at count $d$ in episode $i$. In a valid submission every group at count zero must be included and every other group must be excluded. The realized ascent gradient for this parameter is

$$
\frac1B\sum_i (R_i+1) M_{id}
     \left(\mathbf1_{d=0}-\sigma(v_d)\right).
$$

Here $B$ is the number of episodes in the update. The reporter conditions on the discrete sampled mask and no derivative flows through that sample. The membership parameters do not enter the test or verdict logits directly. Invalid submissions make no contribution. Thus the gradient is always nonnegative at $d=0$ and always nonpositive at $d>0$, with strict sign after a valid submission containing at least one group of that count when the logit is finite.

Global norm clipping rescales all coordinates by a positive scalar on nonzero updates. Adam's first moment is a positive combination of past gradients. Its bias correction and denominator have positive signs. In exact arithmetic the weights can only move toward these signs from a zero initialization. The first qualifying batch for a count makes the corresponding logit strictly signed. All later updates preserve that sign, even if samples are rejected. A single valid report can teach several inclusion decisions. The archived runs are also checked for the observed signs at each logging boundary. This proof uses the independent parameters, fixed baseline and lack of other updates. It does not establish a comparable property for a shared hidden network or an arbitrary gradient estimator.

## Exact classification guarantee for the greedy reader

Consider **every** realizable noiseless transcript of one to four distinct purchases on an arbitrary finite binary table. Allow repeated complete row signatures and redundant tests. The question concerns the reader after the transcript. The selector may never visit a particular history.

The [deployment](portable.py) includes rows when their corresponding logit is nonnegative. The necessary and sufficient conditions for an exact proposed set on every such transcript are

$$
v_0\ge0,\qquad v_1,v_2,v_3,v_4<0.
$$

Failure at positive count $d$ is witnessed by two rows with $d$ opposite answers, after purchasing those $d$ tests. Failure at zero rejects the consistent row itself.

Once the set is exact its size $s$ is positive. Write the verdict logits multiplied by $s$ as

$$
I(s)=as+b,\qquad A(s)=cs+d,\qquad U(s,z)=es+f+gsz.
$$

The first two denote identification and ambiguity. The third denotes an unresolved report naming a column with minority count $z$ within the proposed set. Ties favor identification, then ambiguity, then smaller test indices. Full verifier correctness on all such transcripts is equivalent to the membership conditions and

$$
\begin{aligned}
I(1)&\ge\max\{A(1),U(1,0)\},\\
A(s)&>I(s), & &s\ge2,\\
A(s)&\ge U(s,0), & &s\ge2,\\
U(s,1)&>A(s), & &s\ge2.
\end{aligned}
$$

For a singleton, every test has minority zero. For multiple identical rows, every minority is still zero but ambiguity must win. If at least one pair differs, some test has minority at least one. The last two inequalities imply $g>0$, so a separating column beats both terminal claims and every nonseparating column. This proves sufficiency.

For necessity, make $s$ identical zero rows and record zero on a purchased test. All corresponding terminal inequalities are required. To force the last inequality at size $s\ge2$, add one more, unmeasured test with a single one. The only possible separator has minority one. Its logit must beat ambiguity strictly. If the singleton example needs another initial candidate, add a row contradicting that one recorded bit. This gives explicit adverse histories. It does not say those histories arise under a particular physical sampler or a particular selector.

[The certificate checker](certify.py) evaluates affine differences with the exact rational value of each stored binary64 coefficient. For $s\ge2$, a difference obeys its inequality everywhere if it does at two and has nonnegative slope. Otherwise the checker finds the first failing integer by solving the linear inequality. A check through size 22 and concrete bad reports on small synthetic tables complement the all-size test. A negative certificate result gives a failure of a universal claim even if no empirical record happened to expose the failure.

This guarantee applies to the greedy noiseless reader under the [declared deployment convention](DEPLOYMENT.md). It does not cover random samples from its training distribution of actions, a fifth purchase, corrupted evidence, a missing mechanism or dynamic changes to the apparatus. Correct reporting does not imply that the chosen experiments were useful.

