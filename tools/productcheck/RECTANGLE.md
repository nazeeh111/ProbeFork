# A sharp total message exponent with one reading per winner

Fix $h\ge3$. Give all labeled counts through $h-1$ tests and give each $h$-batch's winner counts grouped by each individual reading on that batch. Local encoders see their own batch count table and these public reports. Use simultaneous messages with lengths fixed by the reports or prefix-free local codes.

**Theorem.** Determining just the scalar optimal count requires $\Theta_h(m^h)$ total local bits in the worst case. The same holds for total winners without grouping. The two-bits-per-batch bound gives the upper estimate. Here is a single public report with $\Omega_h(m^h)$ individually necessary fields. The promise leaves only two possible scalar counts, so one central bit suffices. Each obstruction changes one test by name.

The distinction from [the disjoint-block bound](PARITY.md) matters. Here the pairs making different fields necessary may use different first instruments. We require only the initial reports to agree across all pairs. Fixed diagnoses need not agree by name, and even the profiles of individual batches may indicate which pair is in use. The lower bound applies to the specified public report and simultaneous local codes. We do not claim this rate for adaptive requests.

## An eight-row array

Use two groups of $L\ge2$ tests each, and one further test $T$. Initially use column $A_0$ everywhere in the first group and $B_0$ everywhere in the second. Choose one special position $i$ in the first and one $j$ in the second. At $j$ replace $B_0$ by $B_1$. At $i$ replace $A_0$ by either $A_1$ (plain) or $A_2$ (switched). The entries below are the row indices giving reading one.

| Type | Positive rows |
| --- | --- |
| $A_0$ | 0, 1, 2, 3 |
| $A_1$ | 2, 3, 4, 5 |
| $A_2$ | 1, 3, 4, 6 |
| $B_0$ | 1, 2, 3, 4 |
| $B_1$ | 0, 2, 3, 5 |
| $T$ | 0, 2, 4, 6 |

The four columns $A_0,B_0,B_1,T$ already distinguish all eight rows. Every column is balanced. In a cross-group pair the overlap is three, except for $A_2,B_1$ where it is one. In order $00,01,10,11$ the count tables are $(3,1,1,3)$ or $(1,3,3,1)$. Every other pair in the array has overlap two or four, hence no singleton. In particular replacing $A_1$ by $A_2$ changes **only one** pair table. On that pair it exchanges the parity of the two winning answers without changing either one-reading histogram of those winners.

## The full tables

Use $t=h-2$ further purchases. A selector $\alpha$ takes any $t$ of $p>t$ option tests. Give each selector a different odd-parity label on $b\ge h+2$ tag tests. We may use $b=O_h(\log p)$. The width is $m=p+2L+1+b$. Call the words on the two groups and $T$ contexts. For a fixed placement $(i,j)$ each selector has its own array $R_\alpha$ of eight context words, of either type.

* At every even tag take all contexts with every option vector of weight at most $t-1$.
* At the tag for $\alpha$ leave the unselected options zero. On each assignment of the selected options with parity equal to that of $1^t$ take $R_\alpha$, and on the other assignments take its complement in the context cube.

Word multiplicities are one, so each name is identified by its full response. Each selector contributes the same number of names regardless of placement or type. Switching one array can be realized by changing one option test in that selector. For each context in the symmetric difference of its two versions, complement that option on all its names at the selector's tag.

## What agrees

Omitting any one selected option cancels dependence on a selector's array, since the two completions of that option use complementary lists. If all its selected options are measured, at most one further test fits in a batch of size below $h$. That single reading has fixed counts by the balance property, fixed tag and fixed zero unselected options. Thus all labeled counts through $h-1$ agree. At fixed placement switching one selector can change only the table on that selector and the two special tests. The other selectors' contributions to that table are uniform over the two context tests by the omitted-option argument. The background is also uniform over them. The affected table therefore just exchanges the two parity classes, preserving its size profile across this pair.

Every successful path must measure $t$ positive options. Fewer positives leave at least two background words, since at least two tag bits are unread. The positives determine one selector and leave two purchases outside it. Only the eight rows of its array are then possible, before conditioning on context measurements. Thus both remaining purchases must be a cross-group pair. For every such fixed batch the two winners have all options positive, and each cross-group bit is one on one winner and zero on the other. Every other batch has no winners. The public reports are therefore identical even across placements.


## What differs

If every selector uses the plain array, any successful path has opposite cross-group readings. Before the first such test only positive option replies can lead to success. Once that first reading is fixed, the second cross-group reading on any successful path is fixed too. Hence at most two names can be solved, and a fixed selector with any cross-group pair solves two. Switch one selector. Buying the two special tests first and choosing the switched selector precisely when their answers agree now solves four names. No tree can solve more, since the only branching on successful paths occurs at the two context readings.

For each $\alpha,i,j$ there is a pair with different optimal counts and only the corresponding $h$-table different. A local encoder of that table must produce at least two distinct messages, and must cost at least one bit on **every** instrument with the common public report. There are $\binom pt L^2$ different tables of this kind. Taking $p=L$ gives the sharp exponent $h$. One bit from each relevant table, reporting which parity of the two context answers wins when all measured options are positive, suffices on the promise. Extra constant tests do not affect the argument. The result concerns exact counts. Success fractions become small as width grows.

## Size and scope

The [finite checker](rectangle.py) uses the full context cube. A polynomial-sized variant replaces the cube everywhere, including in the background and complementary lists, by the union of the eight-row arrays over all $2L^2$ choices of placement and type. The omitted-option argument still works, and the counts through $h-1$, winner reports, local dependence and adaptive values remain as above. That variant need not preserve the higher-order size profiles. One may also require that the two members of every obstructing pair differ only at a specified option. Restrict the switched selectors to those containing it. This gives $\binom{p-1}{t-1}L^2$ necessary fields. This argument still needs different possible first instruments with hidden placements.
