# Two swaps leave every raw experiment unchanged

[Placement contract](../../experiments/placement/DATA.md) · [Examples](profiles.json) · [Exact prices](exact.json) · [Repeated visits](../placementcheck/FEEDBACK.md)

Consider two arrangements of a device. Each has two possible settings, drawn uniformly and independently of a uniform specimen name. Six ordinary tests and one configurable measurement are used in the finite examples below. The argument permits any number of ordinary tests and any budget.

Both arrangements use column $x$ for the configurable measurement on setting zero. On setting one, A uses $y$ and B uses $z$. Two disjoint pairs of names, $P$ and $Q$, form entire cells of the ordinary readings. Each column $x,y,z$ splits each pair. On $P$ the two versions in A agree by name and in B are reversed. On $Q$ the reverse is true. The change from $y$ to $z$ consists exactly of those two swaps.

## What observations can reveal

Map each world on A to the same world on B except on setting one, where the names within each pair are exchanged. This is a bijection preserving the setting and **every test answer**. Any fixed policy of past readings and purchases therefore generates the same law of histories under either arrangement, even given the setting. The number of compatible names within either setting and every full-word class count also agree. Using feedback about those counts, or whether an expert with access to the setting could name the specimen, preserves this equivalence over repeated trials with fresh independent specimens and settings.

The public criterion asks whether the same name occurs in every compatible world, across both settings. The correspondence is essential. At a terminal leaf without a configurable reading the answer is unchanged. With such a reading, a surviving pair contributes exactly two worlds. If any outside name also survives, public identification fails in both arrangements. If that pair is alone, the two worlds either have one name or two depending on which version is installed.

Even the public name counts after any one purchase agree. Ordinary tests have identical name sets. For each configurable reading exactly one of the two pairs is aligned, giving one name, and the other contributes two. Consequently all [thirteen one-step features](../../experiments/unknown/PROTOCOL.md) match at the opening. This does not prevent a planner from consulting the two actual prediction tables available on its arrangement.

## Exact limits for one episode

Let $U,V$ be the optimal public counts for the two arrangements, each out of $2N$. Define

* $d=|U-V|$,
* $j$ as the loss from $U+V$ if only the opening must be shared, with all later choices optimized separately,
* $t$ as the loss if a single tree maps every possible history to a purchase or stop in both arrangements.

These losses are measured out of $4N$ equally likely worlds across both arrangements. For any fixed common tree, let $u,v$ count the isolated readings of pairs $P,Q$ respectively. Each belongs to $\{0,1,2\}$. Its two public counts $a,b$ satisfy $a-b=2(u-v)$. Consequently

$$
 0\le d\le4,\qquad 0\le j\le t\le4-d,\qquad d+t\equiv0\pmod 2.
$$

Indeed if $U\ge V$, use an optimizer on A. It reaches at least $U-4$ on B, so $U+V-t\ge2U-4$. Exchanging the two arrangements gives the result. The sum $a+b$ of any common tree is even. Randomization cannot raise either optimal mean.

**These conditions describe all 22 attainable integer triples $(d,j,t)$.** The [finite controls](profiles.json) use 16 names, three purchases and seven tests. Each record gives $d,j,t$, then the six ordinary masks and $x,y,z$ and a control column. The masks came from a search over binary tables. The independently evaluated [counts](exact.json) suffice to check existence. All 22 cases meet both sets of physical matching rules. Exactly 13 satisfy the additional condition $j>0$ defining the conflict sample. The other nine are controls. The classification concerns matched response tables. It does not assert that every triple occurs in a particular generated catalog.

For instance, ordinary masks $(8707,39840,47443,34828,12435,31084)$ and configurations $7882,7737,7734$ with control $255$ give forced public counts

$$
 (8,10,10,12,10,8,8), \qquad (12,10,8,8,10,8,8).
$$

The separate optima sum to 24. Sharing the first purchase reduces this to 20, even given optimal separate continuations. A whole common tree can also attain 20. A policy with equal opening distributions from the one-step features therefore has a sharp ceiling of $20/64$ here. Other cases show that a shared first purchase can be free while a shared policy still loses four.

## The maximal losses can persist at every budget

For $h\ge3$ use $N=12h-16$ names and $2h-1$ tests. The ordinary readings are two bits $u,v$, a block $w$ of $h-3$ bits and an address $b$ of $h-1$ bits. Set omitted entries and the control to zero. An integer denotes a binary word with the lowest bit first. Two copies mean different names with identical installed readings.

* For each bit $p$, put a $P$ name at $(u,v)=(1,0)$ with $(x,y,z)=(p,p,1-p)$ and a $Q$ name at $(0,1)$ with $(p,1-p,p)$.
* Give two single names addresses 1 and 2 with all other entries zero.
* At $(1,1)$ and each address 0 through 3, take two copies with $(x,y,z)=(p,1-p,1-p)$ for the parity $p$ of the address. Set the control to one here.
* At $(0,0)$ and address 0, take two copies of each constant triple $(p,p,p)$. At address 3 add two all-zero versions.
* For each $w$ position $i$, add two copies at each pair location for each constant triple $(p,p,p)$ with just that $w$ bit raised. Set the control to one at the $P$ location among these additions. Also take two copies of each of the two address names with address bit $i+2$ raised.

The changed columns and the control each have $8+4(h-3)$ positive names. Pair intersections match on the split pairs by balance, and within the duplicate block at $(1,1)$ by parity. These cancellations hold within class sizes. The control preserves all old classes. The ordinary classes at $(1,1)$ change their counts, so no within-class renaming reconciles the settings. All columns define distinct nonconstant cuts by their restrictions to the listed rows.

Only the aligned pair and the two address names can ever be identified publicly on a given arrangement. To certify a member of the aligned pair one must purchase the configurable reading, both $u,v$ and every $w$ bit. The partner forces the first requirement. The copies at address 0 and the copies with one $w$ bit raised force the others. Together these tests suffice. For either address name all address bits and at least one of $u,v$ are necessary and sufficient. Each one-bit address change admits a competitor, and $(1,1)$ at that address admits one matching even the configurable answer.

Each arrangement can identify its four attainable names on both settings, for eight wins. On A buy $u$ first, completing the pair's required tests on one and the address on zero. On B start with $v$ instead. Starting A with $v$ puts the aligned pair and both address names on the same zero branch, with disjoint required next actions. It can earn only four wins. The same obstruction holds on B after $u$. Starting with any other test already excludes one kind of success on both. Thus $j=t=4$ and $d=0$. The construction is selected for exact conflict, with a vanishing *fractional* penalty as $h$ increases.

The [witness check](witness.py) verifies every minimal required set by comparing complete words. It also checks that all other names have an indistinguishable competitor. The [counter](prices.py) independently solves the smaller instances, with stopping permitted.
