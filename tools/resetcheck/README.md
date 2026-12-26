# Resetting the sensor on the same specimen

[Exact results](values.csv) · [Solvers](solver.py) · [Expanded worlds](controls.py) · [Device replay](devices.py) · [Address construction](../depthcheck/README.md)

The hidden object here is **which arrangement is installed**. A and B have equal prior probability. Draw one uniform specimen and keep it throughout the trial. Every ordinary test is deterministic and available once. Each purchase of sensor $e$ draws a fresh fair setting independently. In the frozen control, the first setting persists. Both experiments charge one per reading, including the first.

A certificate requires that the other arrangement have **zero** probability of the transcript. Bayes accuracy scores the better guess even when both arrangements remain possible. An outcome may improve guessing while proving nothing.

For example, take order two and observe that the first address is 00. This isolates a pair of names. Under A, each name has a constant sensor output. Under B, both names give independent fair readings. Ten consecutive ones favor A with posterior probability $512/513$ and still leave B possible. Observing a zero and a one in just two sensor readings proves B.

## What the exhaustive checks cover

From the repository root, use Python 3.11 or newer. The first two commands use only the standard library. The optional third one also needs Icarus Verilog with `iverilog` and `vvp` on the path.

~~~sh
python -BS -m tools.resetcheck
python -BS -m tools.resetcheck.controls
python -BS -m tools.resetcheck.devices
~~~

Use `--orders 2 3` on the first command for a small run, or `--print` to emit CSV. The full check covers orders 2 through 5 and every budget $0\le b\le 2k+4$. The [driver](./__main__.py) reconstructs each library from its mathematical definition and compares it to the earlier [column digests](../depthcheck/values.json). Nested loops depend exponentially on the order.

* **Adaptive decisions.** The solver groups the specimens left by the ordinary bits according to whether zero, one or both settings make $e$ read one. After $t$ identical answers, each compatible constant row contributes $2^t$ likelihood units and each varying row contributes one. Once both answers occur only varying rows remain, with equal likelihood. Another $e$ result is then uninformative. The solver tries stopping, every informative ordinary split and every useful reset. It maximizes the pair (certificate probability, guessing accuracy) lexicographically and also optimizes guessing without the first constraint. Integer arithmetic counts the continuations with unused random bits padded out.
* **Fixed batches.** A separate search enumerates every subset of ordinary coordinates and every affordable reset count. A specimen with $r$ settings producing one contributes $\binom tj r^j(2-r)^{t-j}$ setting strings with $j$ ones. The search keeps every nondominated deterministic pair for each budget. The CSV repeats the budget when two points survive. Independent randomization over batches, recorded in the transcript, can interpolate between them. For equally likely arrangements the total variation distance is twice Bayes accuracy minus one.
* **Controls.** A second computation expands every setting string into explicit worlds. It checks both optimizers, including frozen settings, for order two through six purchases and a separate 16-name counterexample through four purchases. The device replay compares the raw matrices with gate simulation through order four and diffraction through order five. The Icarus fixture accepts up to 128 fault sites. Both simulators also check the counterexample. These are simulated response tables. The reset law is imposed by the experiment.

## Reading the curves

Let $D=2k+5$ and let $f(t)$ be zero for $t\le1$ and $1-2^{1-t}$ otherwise. For a varying row $f(t)$ is the chance of seeing both readings by purchase $t$ of $e$. In the frozen experiment every tree has certificate probability zero and Bayes accuracy $1/2$ because even the complete response words agree in frequency.

With resets, the adaptive optimum for certification and the common optimal guessing accuracy are

$$
C=\frac{f(b-k)+f(b-\lceil3k/2\rceil)}{D},
\qquad
G=\frac12+\frac{2f(b-k)}{D}.
$$

One tree attains both. The deterministic fixed frontier, written as (total variation, certificate probability), contains

$$
\left(\frac{4f(b-k)}D,\frac{f(b-k)}D\right)
$$

and, precisely when $b\ge2k+2$, also

$$
\left(\frac{4f(b-2k)}D,\frac{2f(b-2k)}D\right).
$$

For example, at order 2 with six readings the best tree certifies $13/72$ and guesses correctly with probability $25/36$. The best batch for guessing certifies $7/72$. To maximize batch certification at $1/9$ one must accept guessing accuracy $11/18$. All values include trials where the evidence never favors either arrangement.

### Why both scores can be attained

Only the site pairs $(u,v)=(a,a)$ contribute different likelihoods under A and B. Their total mass is $4/D$. For a given address one arrangement has two constant names with opposite outputs. The other has two varying names. A transcript touching fewer than $k$ distinct address coordinates leaves site parity balanced, even if $e$ is sampled repeatedly.

For guessing, discard any subtree that spends more than $b-k$ on the sensor by truncating it just before the excess purchase. Its descendants have equal masses in A and B because fewer than $k$ ordinary bits can be measured. When $b\le k$ the entire tree is uninformative. Otherwise, even access to the complete ordinary word and $b-k$ fresh sensor readings gives variation only $4f(b-k)/D$. Reading one complete address and sampling $e$ the remaining times attains this value. Equal background masses cancel, and each site parity is known.

For certification, only a varying site can succeed. These sites have mass $2/D$. Its sensor must give both answers. An even site requires all $k$ bits of $u$, since an omitted bit admits the adjacent edge with that bit flipped in $u$. An odd site similarly requires all of $v$. Each condition suffices, as edge and marker words always have odd $u$ and even $v$.

Fix the sequence of sensor outcomes on varying sites. The address is still uniform. If the first disagreement arrives at sensor reading $t$, at most $b-t$ ordinary measurements remain in total. Pair addresses by the last coordinate whose value the tree first sees. At that purchase the earlier path and the selected coordinate are common to the two addresses. Paths that never touch some coordinate cannot certify. If $r$ of the first observations of distinct coordinates use $u$, the two completions need at least $2k-r$ and $k+r$ ordinary readings respectively. Fewer than $k$ can certify neither and fewer than $\lceil3k/2\rceil$ can certify at most half the addresses.

Read $e$ until the first disagreement or $b-k$ sensor readings. With at least $\lceil3k/2\rceil$ ordinary purchases available after a disagreement, split the first $k$ coordinate observations as evenly as possible between the two addresses. Use the parity of these $k$ observed bits to complete the required address. Under a site hypothesis the two addresses are identical, so this parity is decisive. Under an edge hypothesis the chosen completion can reject that site. With fewer purchases read $u$ alone. In either case, every surviving site has known parity, so the tree keeps all the variation needed for guessing. A fixed batch must commit to one full address or both before seeing any outcomes. These costs give the two points above. At $b=2k+1$ the ratio of adaptive to fixed certification approaches two as $k$ grows. Both rates tend to zero on this family.

## A matched counterexample to joint attainment

The 16-name [control](controls.py) has four ordinary bits $a,b,c,d$ in display order. Its variable probe uses versions $(X,Y)$ on A and $(X,Z)$ on B. Every displayed word has two names, indexed by $i=0,1$.

| Ordinary words | $X$ | $Y$ | $Z$ |
| --- | --- | --- | --- |
| 0000, 0100 | $i$ | $i$ | $1-i$ |
| 1100, 1111 | $i$ | $1-i$ | $i$ |
| 0101, 0110, 1101, 1110 | $a\oplus c$ | $1-X$ | $1-X$ |

Both arrangements pass the [matched-family checks](../../probefork/generate.py). The comparison column that preserves the original classes is one on the first four words and zero on the last four. Versions $Y$ and $Z$ agree in frequency within each word. Hence any number of purchases with a frozen setting has the same law in A and B. Reset readings alone also have identical laws.

With three purchases, only a history containing two sensor readings and one ordinary bit can favor either arrangement. To bound both objectives, reveal the two sensor outcomes first. Any informative path in the original tree can be reproduced with that information, and paths that convey no evidence can be stopped. For any fixed sensor string of length two, the absolute difference between A and B in the joint probability of that string and a zero ordinary bit is $2/32$ for $a$ and $1/32$ for each other bit. The signs reverse for bit value one. Maximizing guessing therefore calls for $a$ on every branch, giving $5/8$ accuracy.

Only $b=0$ after different readings proves an arrangement. It isolates 0000, forcing B. This occurs with probability $1/32$. On those branches where the two readings differ, a certificate-maximizing tree must buy $b$. On equal readings it can buy $a$. Its best guess accuracy is then $19/32$, strictly below $5/8$. Thus even a perfectly matched frozen experiment can have a genuine conflict between the two adaptive objectives after resetting.
