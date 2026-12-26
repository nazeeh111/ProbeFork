# Arbitrarily large minimal conflicts under a single changed test

A controller sees the initial report of labeled counts through $h-1$ purchases and winner counts grouped by $r$ readings on every $h$-batch. It then obtains only the answers it purchases. The informed terminal reader identifies a name exactly when it is alone in the remaining cell. The controller maximizes the number identified, then minimizes total purchases. We assume a uniform prior and distinct binary response words.

**Result.** For every $h\ge3$ and $0\le r\le h-2$ there exist width-$m$ families of $k=\Omega_{h,r}(m^{h-r-1})$ instruments such that

* one designated test is the only test that can change by name across the entire family,
* all fixed named diagnoses agree, even above budget, all fixed size profiles through the budget agree, and all public reports agree,
* every prescribed first purchase has the same optimal count and minimum cost across all settings,
* every proper subfamily permits a common optimal controller, including minimum expenditure, but no common controller is even count-optimal on the entire family,
* for uniform settings the best common controller loses exactly $1/(2k)$ of the successes relative to informed control.

One local bit before the first purchase suffices on this promise. Pairwise compatibility alone could therefore assign zero bits to an instance where one is necessary.

## Construction

Take $n=r+1$ context bits, $p\ge t+2$ options with $t=h-n$, and $b\ge\max(h+2,6)$ tag bits. A selector $\alpha$ is a $t$-subset of the $p$ options. Write $S=\binom pt$. For each selector assign four odd tags $z_{\alpha c}$, $c=0,1,2,3$, such that all tags have pairwise Hamming distance at least four and for each selector each tag bit is constant or balanced among its four labels.

For example use the coloring in [the many-field construction](PARITY.md#short-tags) on coordinates numbered from zero. Take a color class of size at least $4S$. The four masks $0,15,51,60$ form a group under bitwise exclusive or. Applying any of them preserves the parity and the color, since each has even weight and the exclusive or of the indices in its support is zero. Their orbits have size four and the required balance. Thus $b=\log_2 S+\log_2\log_2 S+O_h(1)$ suffices and $m=p+n+b$.

For binary digits $d_\alpha$ indexed by the selectors, include the following distinct names.

* **Background.** At every even tag use every context and every option vector of weight at most $t-1$.
* **Baseline.** At $z_{\alpha 0}$ use all contexts with just the options of $\alpha$ positive.
* **Parity names.** At each $z_{\alpha c}$, $1\le c\le3$, leave the unselected options zero. For each assignment $\sigma$ to the selected options include the contexts $y$ with
  $$P(y)=d_\alpha\oplus P(\sigma)\oplus P(1^t),$$
  where $P$ denotes parity.

A change in $d_\alpha$ is implemented by complementing context bit zero at all four tags of $\alpha$ and their adjacent even tags. These neighborhoods do not overlap. Thus a single column suffices for the whole family. Any fixed batch with $t$ positive options admits only the corresponding selector's tags. The complement transports its cell coherently. With fewer positive options and at least two missing tag bits the background leaves at least two names on either side. In the remaining case, at most one tag bit is missing, so all possible occupied tags move together. This proves every named match.

A parity name contributes a changed count only if the projection retains every context and every selected option. Thus among batches of size at most $h$ only $J_\alpha$, consisting of $\alpha$ and all contexts, can change when $d_\alpha$ changes. The whole table there just reverses a context bit. Contributions from all other selectors are uniform over contexts, since each omits an option, and the background has the same uniformity. All size profiles through $h$ therefore agree.

## Successful paths

A successful path requires $t$ positive options. Otherwise at least two background names remain, since $b\ge h+2$. This leaves at most $n$ other queries. If one context bit remains unknown, at most one tag bit is known. At least two of the four tags fit by balance and each has at least one compatible name. With two or more unknown context bits each compatible tag individually leaves at least two names. Consequently success requires exactly $J_\alpha$ with $t$ positive options. The baseline is isolated precisely for $P(y)\ne d_\alpha$. The other parity leaves four names. Winner reports agree because observing $r=n-1$ bits omits at least one context bit.

Any two successful leaves diverge on a context bit. Thus at most $2^n$ names can succeed, achieved by reading the context and choosing a selector with digit opposite its parity whenever both digits occur. At this maximum every context has its own successful leaf. On any such leaf all $t$ option tests together cannot precede the last context reading. Otherwise a fixed selector would have to work on both parities, since all option answers leading to success are positive.


## The conflicting family

Call every selector containing option zero an anchor. Give all anchors digit one. There are $k=\binom{p-1}t$ other selectors. In setting $i$, only the $i$th of those has digit one, all others have zero. Each setting attains $2^n$. In a proper subfamily at least one selector $\beta$ has digit zero throughout. Replacing any one of its options by zero gives an anchor. Read their $t-1$ common options first, stopping at any negative answer. Then buy the entire context and the remaining option of the appropriate selector. This attains $2^n$ in every setting of that subfamily.

A common tree for the entire family maps each successful context to a single selector, since on successful paths only context bits can branch. The $2^{n-1}$ contexts needing a one digit can earn at most $k$ successes apiece, and those needing a zero digit at most $k-1$ apiece. Choosing one fixed nonanchor and its neighboring anchor attains $(2k-1)2^{n-1}$, for a relative loss of $1/(2k)$. This proves the impossibility even for randomized policies. A local bit from a single nonanchor batch tells whether its own digit is one and separates that setting from the rest, giving two proper subfamilies.

## Exact costs and forced openings

The number of names surviving $u<t$ specified positive options is
$$
 A_u=2^n\left[
  2^{b-1}\sum_{q=0}^{t-1-u}\binom{p-u}q+
  \binom{p-u}{t-u}\big(1+3\cdot2^{t-u-1}\big)\right].
$$
Here $A_0$ is the population. These numbers decrease in $u$. After any $s$ context readings divide the count by $2^s$, since at least one option of each compatible selector remains unobserved and balances the parity requirement.

Follow the paths of a count-optimal tree on a uniform context, returning one at each option purchase. Every such path has length $h$. At depth $\ell<h$ it has $u\le\min(\ell,t-1)$ positive options and $s=\ell-u$ context answers. A node with those answers is reached in this artificial experiment with probability $2^{-s}$. Its true cost contribution summed over names is $2^{-s}A_u$. Thus summing $A_u$ along the artificial paths and averaging gives a lower bound on true cost, with equality when all negative branches stop immediately. The common tree above maximizes $u$ at every depth. It therefore attains minimum total cost
$$
               \sum_{\ell=0}^{h-1} A_{\min(\ell,t-1)}
$$
in each relevant setting. The same calculation applies after a required initial context reading, replacing the bound by zero at depth zero and $\min(\ell-1,t-1)$ afterward.

A forced tag reading precludes success and costs exactly $A_0$ with immediate stopping. A forced purchase of option zero leaves only anchors capable of success. The positive branch consists entirely of names of anchors and background. Although some background names change a context reading, each background tag with given options has the complete context cube. Thus the positive branch is the same as a multiset of responses in every setting. The negative branch must stop at any cost-minimal optimum. For $t\ge2$, each other prescribed option belongs to at least two nonanchors. Choose one with digit zero and replace a different option by zero to obtain the neighboring anchor. The preceding minimum-cost tree can start with the prescribed option. Finally, at $t=1$ any prescribed option can succeed only on its positive branch, which consists entirely of the corresponding selector. The responses there agree across settings up to complementing one context bit. This establishes all prescribed opening counts and costs without assuming that the same policy attains them.


## Single-column communication bound

In the same construction allow the all-zero setting and every single-digit flip instead. With every digit zero the optimum is $2^{n-1}$, since all successful leaves use different context words of one parity. Any single flip raises it to $2^n$ while changing just one affordable full table and the same designated column. Thus $S$ local bits are necessary and sufficient on this promise. For $r=0$ this gives $\Theta_h(m^{h-1})$ for the worst-case promise of a public reference table and one specified column subject to change. The upper bound follows because only batches containing that column can change. This differs from the [larger lower bound](PARITY.md) where a different column can be responsible for each pivotal pair.

The [checker](conflict.py) constructs the names, tests every fixed subset, compares all forced openings, and solves all common-policy subfamilies directly on small examples.

## The sharp cost of sharing a controller

There is a universal bound on the **relative** loss in successful diagnoses. For $k$ settings suppose every proper subfamily has a common count-optimal policy. Ignore any one setting and follow the optimum for the remaining settings. Choosing the ignored setting to have the smallest prior-weighted contribution to the informed optimum loses at most a $1/k$ fraction of that optimum (if it is positive).

This bound is attained. Pair selectors so that the two members in each pair share $t-1$ options. Assign each pair a different index $i$ from 1 through $k$. Its two digits are $0,1$ in every setting except setting $i$, where they are $1,0$. For leftover selectors repeat the digit pattern of the first member of the first pair. Require $k\ge2$. If $t\ge2$ ensure that every option belongs to the common $t-1$ positions of some pair.

Omitting setting $i$ permits a common optimum by using the pair indexed by $i$. With all settings present every fixed choice for any context can serve at most $k-1$ settings, since each selector takes both digits. Each successful path permits only positive option responses and requires the entire context. Thus the pooled success count is at most $(k-1)2^n$, attained by optimizing for the subfamily omitting any one setting. The informed count is $k2^n$. All previous matching and price properties continue to hold. For $t\ge2$ any prescribed option can be purchased first as part of a pair's shared core, using both members as appropriate to the known setting. For $t=1$ each prescribed option sees the same positive branch up to context complementation, as before. A single local bit from one designated batch again suffices to permit a common optimum within each part.

At $t=1$ use $p=2k$, pairing consecutive options. This works for every $k\ge2$. For $t\ge2$ use the following packing for all sufficiently large $p$. Number the options cyclically and put $u=\lfloor p/4\rfloor$. At each origin choose a core comprising that origin and $t-2$ other offsets from $1$ through $u-1$. Extend it with one offset from $u$ through $\lfloor(p-1)/2\rfloor$. Pair consecutive extensions, leaving the final one unused when necessary. These pairs are disjoint. The largest cyclic gap in an extended selector is unique, exceeds $p/2$ and ends at the chosen origin. Its largest forward offset identifies the extension. Thus there are
$$
 k=p\binom{u-1}{t-2}
       \left\lfloor\frac{\lfloor(p-1)/2\rfloor-u+1}{2}\right\rfloor
       =\Theta_t(p^t)
$$
pairs. Every option occurs as a core member. This proves the same growth of minimal conflicts with the sharp relative loss. The requirement of two opposite digits at each pair does not imply any additional communication of its identity. The selector positions and the promise are known in advance.

For the [smaller one-option version](SIMPLE.md), the same paired construction works. A successful edge leaf earns at most $k\le2(k-1)$, so it cannot improve the upper bound. The finite checks use three settings on six options for this example and a separate five-setting case with $h=3,r=0,p=5$.
