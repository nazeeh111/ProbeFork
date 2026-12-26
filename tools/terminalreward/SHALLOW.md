# What one purchase already determines

[Depth theorem](README.md) · [Next budget](KERNEL.md) · [One-test instruments](shallow.py)

Use the [depth theorem's model](README.md). Each name has one copy in
each setting. On a uniform name the law of any batch of at most $k$
binary tests agrees across settings. A tree may stop early. We require
the same maximizing trees as public identification, including all
ties before costs. The leaf score $F(s,n)$ depends on the number of
surviving worlds $s$ and the number of distinct names $n$.

**Corollary.** For any fixed number $m\ge1$ of settings, equivalence
through one purchase implies equivalence through every budget up to
$k$. Both requirements impose exactly

$$
 F(m\ell,n)=\beta m\ell+\alpha m\ell\,{\bf1}\{n=1\},
 \qquad \alpha>0,\qquad 1\le\ell\le n\le m\ell.
$$

Every displayed cell occurs with a single binary test. All other
values of $F$ are unrestricted through these budgets.

For example, at three settings, if a reading leaves two names in
each setting, its six worlds may cover two, three, four, five or six
distinct names. The score per world must be identical in all five
cases, although the pattern of agreement can differ.

## Proof

A path of length at most $k$ fixes the answers of a particular batch.
Every setting contributes the same number $\ell$ of worlds. Each
setting contributes $\ell$ distinct names, so $\ell\le n\le m\ell$.
The displayed form suffices since it adds a constant per world
and scales public wins by a positive number.

For necessity, write $G(n)=F(mn,n)$ for $n\ge2$. An ordinary split
into groups of $p,q\ge2$ whole names earns no success. On an instrument
with that test alone, splitting and stopping are both optimal.
Thus $G(p+q)=G(p)+G(q)$. From $2G(n)=G(2n)=nG(2)$ we obtain
$G(n)=\beta mn$. Subtract $\beta s$ from $F$ for the rest of the proof.

Fix two or more surviving names $n$. Our instruments offer only the
configurable test $e$. Its positive side has $\ell$ names in each
setting. This is enough for batch matching at every order. In both
constructions the two children each cover $n$ names across settings,
so the public criterion ties the split with stopping at the root.
The residual scores of the children must sum to zero.

**Case $\ell\le n\le2\ell$.** Start with $2\ell$ names. Assign
$2\ell-n$ permanent names to each side. Divide the remaining
$2(n-\ell)$ into two equal halves. Put one half on each side and
exchange them in alternate settings. If the halves are nonempty then
$m\ge2$ and both orientations occur. Each child therefore has
$(s,n)=(m\ell,n)$. Both residual scores are identical, hence zero.

**Case $2\ell<n\le m\ell$.** Arrange $n$ names in a circle. Walk
$m\ell$ consecutive positions around it. Use each successive group
of $\ell$ positions as the positive names for one setting.
Every name appears at least once but at most
$\lceil m\ell/n\rceil\le m-1$ times. Thus each name occurs on both
sides. The negative side contains $n-\ell$ worlds per setting,
with $n\le2(n-\ell)$. Its residual score is zero by the first
case. The desired positive side consequently has score zero as well.

Finally, the only reachable successful cell is $(m,1)$. A single
ordinary test separating two names strictly beats stopping. Therefore
the residual $F(m,1)$ is positive and equals $\alpha m$ for some
$\alpha>0$. Restoring the subtracted shift proves necessity.

## A common function for one through $M$ settings

Apply the corollary for every $1\le m\le M$. The shifts $\beta$ must
agree. For $m\ge2$ the failed cell $(m,m)$ also occurs in the
one-setting class. The positive scales $\alpha_m$ can vary independently,
since each success cell $(m,1)$ is reachable at just one setting count.
Cells outside the union of the displayed ranges remain unrestricted.

For instance $F(s,n)=s^2{\bf1}\{n=1\}$ works through budget $k$ for
every setting count. Its success total is exactly $m$ times public
wins. At $k+1$ the [tag construction](README.md) exposes a difference.
Use one name per $k$-bit tag and a final test separating one copy of
the name from the other $m-1$. The test is complemented on odd tags.
Reading the tag gives perfect public identification. The additional
purchase retains that success, but the score per tag drops from $m^2$
to $1+(m-1)^2$ when $m\ge2$. A public tie is broken.

## Reproduce

From the repository root with Python 3.11 or later, run

~~~sh
python -BS -m tools.terminalreward.shallow
~~~

The [check](shallow.py) constructs all 2,472 cells with $1\le m\le12$
and $1\le\ell\le8$. It checks both children, the reading counts per
setting and the public oracle after both stopping and buying. The
examples include 12 perfect distinctions, 480 symmetric unsuccessful
splits and 1,980 cyclic splits. The final 44 cases check the broken
ties for $2\le m\le12$ and $1\le k\le4$.
