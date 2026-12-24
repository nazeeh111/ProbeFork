# One hidden unit orders the last tests exactly

This is a constructive control for the [numerical selector](../../docs/smol.md). No trajectory, reward label or optimum is used to fit it. The assumptions are a known finite deterministic binary menu, a uniform prior over $N$ candidate rows, one purchase remaining, noiseless responses and credit for identifying the entire clean response class. Every legal action below splits the current survivors.

Let the two answers to test $j$ retain $w_0,w_1$ rows and $k_0,k_1$ distinct complete response words. Write $s=w_0+w_1$ and $K=k_0+k_1$. These totals are independent of $j$ because a complete class never gets split. The number of rows that will be certifiable after this purchase is

$$
G(j)=w_0 [k_0=1]+w_1 [k_1=1].
$$

Here $[P]$ equals one for a true proposition and zero otherwise. The probability conditional on this state is $G(j)/s$.

## A sharp score

**Proposition.** The following score strictly orders every pair of tests with unequal $G$, with a gap at least $1/N$.

$$
F_6(j)=\frac{\min(w_0,w_1)}{N}
+6\left(\frac{1}{k_0+1}+\frac{1}{k_1+1}\right).
$$

The coefficient 6 is the smallest constant that works simultaneously for all finite $N$ in this family of scores. Replacing it by $c$ at fixed $N\ge4$ gives strict ordering on every menu and state if and only if

$$
c>12\frac{\lfloor N/2\rfloor-1}{N}.
$$

**Proof.** If $K=2$, every split certifies all rows. If $K\ge3$, a test with positive gain isolates one class. Two such tests isolating classes of sizes $a<b$ have equal reciprocal terms. The other classes contain at least one row, so $a+b<s$. Therefore $\min(b,s-b)\ge a+1$ and $\min(a,s-a)=a$. The larger isolated class gets at least $1/N$ more score. In particular, when $K=3$, even row entropy alone always maximizes final certification.

It remains to compare an isolating test with a nonisolating one. This requires $K\ge4$. Convexity shows that the reciprocal sum among nonisolating tests is largest at $2,K-2$. Its deficit compared with an isolating test is at least

$$
\left(\frac12+\frac1K\right)-\left(\frac13+\frac1{K-1}\right)
=\frac16-\frac1{K(K-1)}\ge\frac1{12}.
$$

The balance term can favor the nonisolating test by at most $(\lfloor N/2\rfloor-1)/N$. The two sufficiency claims follow. For necessity take four distinct words `100, 001, 010, 011` with masses $1,\lfloor N/2\rfloor-1,1,\lceil N/2\rceil-1$, in that order. Only the first displayed bit isolates a class, while the middle bit balances the rows. At the stated threshold they tie. Any lower coefficient favors a zero-gain test. Letting $N$ tend to infinity gives the claimed constant. This witness uses a final decision at the whole library. With previous informative purchases fewer survivors can restrict the worst case.

## Realization in both policy architectures

In the study's zero-based feature order, $x_0=\min(w_0,w_1)/N$, $x_4=k_0/(k_0+1)$ and $x_5=k_1/(k_1+1)$, with branch order chosen by the feature encoder. All three survive feature restriction. Thus $F_6=12+x_0-6x_4-6x_5$. It is positive, and SiLU is strictly increasing on the positive half-line with derivative at least $1/2$. A single active hidden unit with this preactivation preserves the ordering. All other units can have zero outgoing weight.

To realize a scalar identity channel before normalization, put $j/16$ in channel zero of the 17-point grid for $0\le j\le16$. Linear interpolation is then exact. The knots have mean $1/2$ and variance $3/32$. Let $b=\sqrt{3/32+10^{-6}}$. On the normalized interpolated channels use coefficients $b,-6b,-6b$ and bias $6.5$. The open-weight implementation needs a linear readout mapping the fixed hidden vectors to those knots. Set the adapter to zero. The first 17 columns of the archived residual bank have a nonzero minor, calculated by integer elimination after exact dyadic scaling. The corresponding normalization weights and all row normalizers are nonzero. Hence that readout exists in real arithmetic. A single nonzero output row suffices.

[The implementation](control.py) instantiates fresh copies of both models, including a numerical least-squares solution for the readout. [The audit](evidence/control.json) evaluates 40,690 candidate splits for $2\le N\le24$. Each split lists possible side masses and class counts. It then checks 40,084 pairs of gain levels grouped by population, survivors and class count. If two positive gains differ, their sum leaves at least one row for each other class. This compatibility restriction matters because two independent hypothetical weight allocations need not coexist on one menu. The smallest numerical gap exceeded 0.042 on both models. Maximum absolute deviation from the real-valued SiLU reference was below $8\times10^{-6}$ on the tested CPU. The finite float check and the real-arithmetic argument have different scopes.

This construction is a final-step rule. It does not make earlier greedy choices optimal. One-step simulation of this continuation does solve the count problem exactly with two purchases remaining, since the simulated final values are then exact.

## Changing the reward changes the diagnosis

Keep a policy's actual measurements through its penultimate purchase. Give credit 1 to a unique identification and $\lambda\in[0,1]$ to a verified tie. At $K\ge3$ the two competing positive decisions are to isolate one singleton or to isolate the largest available nonsingleton class of size $r$. When both exist, the best credit summed over possible truths is $\max(1,\lambda r)$. For $K=2$ all splits certify both classes. Early resolutions are fixed.

Let $I,A$ count IDs and ties under the final rule that maximizes $G$, and $H_r$ count states exposing both options above at size $r$. The best total credit for the same prefixes is exactly

$$
I+\lambda A+\sum_{r\ge2} H_r \max(1-\lambda r,0).
$$

The [recorded breakpoints](evidence/frontier.json) are weighted by the actual system, arm, budget and optimization seed. One such state contributes $r$ tied rows at $\lambda=1$ and can instead contribute a single ID. At $\lambda=0$ we retain maximal ties among ID-maximizing choices. This calculation changes only the final measurement and keeps the report interpreter fixed. The primary paired-selector traces give $I=98{,}110$, $A=76{,}721$ and $(H_2,H_3,H_4,H_5,H_6)=(3452,367,170,16,9)$. Maximizing IDs and using ties as a secondary objective gives 102,124 IDs and 67,902 ties.

## Protecting earlier successes

Let a previous selector propose the final measurement before its outcome is known. Require that for each possible hidden row, any ID this proposal would earn must remain an ID. The best count subject to that constraint has a simple rule. Keep the proposal if any outcome would earn an ID, and maximize $G$ otherwise. To protect **all** previous certificates, keep the proposal whenever $G>0$ and maximize $G$ otherwise.

Both rules are exact. If $K=2$, every split already certifies everything. If $K\ge3$, a split can certify at most one class. Any protected row therefore forces the class that must be certified, fixing the achievable count. Without protected rows that constraint vanishes. These arguments are local to the final purchase. The ID rule may change which previously ambiguous rows receive certificates. It cannot decrease their total count on any state.

[choose_final](control.py) implements the two constraints as `preserve="ids"` and `preserve="all"`. [The independent trace check](frontier.py) compares both against every feasible split using explicit masks of successful truths. No result of the proposed measurement is observed to decide whether to substitute a different one.


## Accounting for displaced identifications

On the fixed primary prefixes the unconstrained optimum has 1,007 fewer IDs than the optimum preserving old IDs. This is the minimum number of previous IDs a count-maximizing repair must displace. A previous ID costs nothing to retain whenever an ID is count-optimal. Otherwise its one singleton is replaced by a larger class, and no count maximizer can certify that old row. The difference therefore counts exactly these unavoidable trades. Keeping all zero-cost IDs attains the minimum.

The [measured changes](evidence/frontier.json) separate into three terms. Switching only where the incumbent had no possible success adds 224 IDs and 68 ties. Allowing replacement of smaller tied classes with larger ones adds 91 more ties. Finally, trading those 1,007 IDs for 2,385 ties adds 1,378 net successes. The overall gain is 1,761 and the net change in IDs is $224-1007=-783$.
