# Execute the construction for the one-sixth limit

This tool materializes one row or one experiment at a time in the [proof of sharpness](../../paper/deadline-tight.tex). The proof concerns the **difference between optimal scores as the order grows**. The numbers here are for one prescribed strategy, applied to both arms at finite sizes. They give lower bounds for each arm individually. Subtracting them does not bound the gap between optimal policies.

Run with Python 3.11 or newer. No packages or model files are needed.

~~~sh
python -BS -m tools.limitfamily --prime 3 --seed 117
python -BS -m tools.limitfamily --prime 3 --proposal 0 --trace
python -BS -m tools.limitfamily
~~~

The first command uses a seeded pseudorandom stream for a repeatable draw. The second emits each purchased index and bit on that same named case in both instruments. The last recomputes [the audit](checked.json). The audit uses the three displayed prime parameters and six smaller fixtures. It checks the surviving counts on all leaves of the prescribed strategy on those fixtures, including impossible paths.

| Prime | Order | Tests offered | Budget | Policy on A | Same policy on B |
|---:|---:|---:|---:|---:|---:|
| 3 | 162 | 6,887 | 163 | 52.65% | 36.87% |
| 5 | 1,250 | 393,127 | 1,251 | 56.33% | 41.78% |
| 7 | 4,802 | 5,774,407 | 4,803 | 55.43% | 40.58% |

## The public experiment

The first two blocks of tests read two addresses. The next block is the payload including its final bit $v$. One extra bit $h$ precedes groups of three markers and $q-2$ auxiliary tests. The replaced test $e$ is last. Bits are indexed from zero and integer words are little endian.

~~~python
from random import Random
from tools.limitfamily.device import Design

device = Design(3)
candidate = device.sample(Random(117))
for arm in ("left", "right"):
    path = device.trace(candidate, arm)
    assert len(path) == device.k + 1
    print(arm, device.terminal(arm, path))
~~~

`choices()` is the policy coroutine. It accepts only purchased bits. `read(candidate, arm, j)` is the separate referee. `terminal(arm, path)` verifies the sequence and counts exactly how many full words are compatible. A count of one certifies identification, a larger count leaves uncertainty and zero indicates an impossible transcript. The formula is defined only on complete paths of this policy. This very large construction is supplied as a research tool. Use [the compressed environment](../../docs/implicit.md) if an arbitrary policy needs a verifier for partial histories.

## How to check the counts

Write $d=q=s^4$ for odd prime $s$, $k=d+q$, $u=2^{q-1}$ and $L,H$ for the two sets of addresses in the paper. Their labels use five integer residues of $s$ majority bits. The verifier enumerates $2^s$ patterns, each representing $2^{d-s}$ addresses. When membership in $L$ requires flipping bit $j$, that flip matters only when it changes a majority and its block index is nonzero. For any fixed majority and coordinate in a block of length $n=s^3$, the number of pivotal patterns within that block is $\binom{n-1}{(n-1)/2}$. A changed majority in a nonzero block changes the first residue. The label also records a special index $j$, permitting exact counts $H_j$ by index on the complement.

For the extra rows, let $Z(t)=(A(t),C(t))$ be the other address and the first $q-1$ payload bits, generated from one of $2^r$ auxiliary majority patterns $t$. The complete signal is injective. Let $\mathcal C$ be the set of distinct prefixes $C(t)$, and let

$$
 G_{c,j}=\#\{t:C(t)=c,\ A(t)\in H,\ j(A(t))=j\}.
$$

The [row generator](device.py) accepts five kinds of names.


| Kind | Number of rows | Reason |
|---|---:|---|
| P | $2^k$ | One changed singleton for each address and payload |
| D | $6u\lvert L\rvert$ | Three changed doubleton types, each on half the payloads |
| R | $2u\lvert H\rvert$ | Two orientations, each with a free auxiliary word and last payload bit |
| V | $6\lvert L\rvert\lvert\mathcal C\rvert$ | One extra doubleton per D type, address and corrected prefix |
| M | $4(4\lvert H\rvert 2^r-2\sum_{c,j}G_{c,j}^2)$ | Two marker doubletons per distinct correction tuple |

For M each orientation proposes one tuple per address in $H$, pattern $t$ and bit $v$. A tuple has two representations precisely when both addresses occur in the signal with the same prefix and the same group index. This counts ordered pairs of source patterns within each $(c,j)$, with two choices of $v$. The sampler rejects the second representation. The P, D, R and M proposal ranges and rejection of holes produce one accepted integer for each name. Independent uniform proposals give a uniform sample. A finite pseudorandom stream is for replay and need not span arbitrarily large libraries. A proposal index is not a dense rank. Each sampled case has a deterministic replay.

## Why the two policy counts have closed forms

Start with $e=i$ and the $i$th address $x$. If $x\in L$, read the whole payload. Without corrections, A certifies $2u$ rows per such address and B certifies none with this policy. The V pairs fill all three D alternatives at each prefix in $\mathcal C$, spoiling the $2\lvert\mathcal C\rvert$ successes there. All marker additions have prefixes in that same set.

If $x\in H$, read the first marker of the group $j(x)$. With a positive answer read the auxiliary word and $v$. Every nonzero auxiliary word identifies one R row. The all-zero word always shares its leaf with additional marker rows. Thus this branch loses four diagnoses per address, over both orientations and both final bits.


With a negative marker answer read all $q-1$ prefix bits. The omitted bit $v$ is fixed on P by parity. It is a unique diagnosis unless an opposite-orientation marker tuple with another group also follows this path. This happens precisely when $(x,c)$ is a complete signal word and $\lvert H\rvert>H_{j(x)}$. Both orientations are spoiled. Put $W=\sum G_{c,j}$ when at least two groups occur in $H$ and zero otherwise. The policy counts after both corrections are therefore

$$
 C_B=4\lvert H\rvert(u-1)-2W,\qquad
 C_A=C_B+2\lvert L\rvert(u-\lvert\mathcal C\rvert).
$$

The [dense fixtures](check.py) cover absent and multiple groups, all addresses in $L$, all in $H$, and mixtures of both kinds. They use small fixed label maps for exhaustive checks. The large cases verify labels and binomial counts, exercise every signal key and include targeted paths for V, M and the R collision. Neither finite computation yields an upper bound against arbitrary policies. That is the purpose of the [theorem](../../paper/deadline-tight.tex). See also [local and batch checks](../tightdeadline/README.md) and [independent population checks](../limitcheck/README.md).
