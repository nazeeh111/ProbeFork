# A single row can change price at identical response laws

Consider two binary tables on the same $N$ equally likely named rows, differing only in a column $e$. Complete words are distinct. Assume the **entire distribution of complete response words** agrees, with counts indexed by the actual bit patterns. Also require every fixed subset to isolate the same row names in both tables. A terminal singleton earns one success. Stopping before the budget is allowed.

Under these assumptions every fixed decision tree has the same total score in both arms, since the number of rows reaching each leaf is unchanged. This includes all horizons, prescribed roots and uniform conditional optima at common feasible transcripts. The **price** to solve a named row is the unconstrained optimal count minus the best count among trees that solve that row. Define the price to miss it analogously. An infeasible constraint costs infinity.

A row is impossible if it cannot be solved, costly if feasible only at a positive price, optional if both prices vanish and mandatory if its miss price is positive or infinite. The following minima hold simultaneously in each line. Population lower bounds allow arbitrary width. Width lower bounds allow arbitrary population.

| Change at a named row | Least rows | Least tests | Least purchases |
|---|---:|---:|---:|
| Mandatory and optional, also the first possible miss-price change | 5 | 3 | 2 |
| Costly and mandatory, also the first possible solve-price change | 9 | 5 | 3 |
| Costly and optional | 11 | 5 | 3 |

The impossible status cannot change. A path solving one row supplies a fixed subset solving it, and the converse follows by buying that subset. The [numerical record](evidence/swaps.json) gives the actual attainable optimal sets.

These are tests of the row diagnostics. The [strict benchmark filter](../../probefork/generate.py) excludes every pure exchange within old blocks. The package check verifies that distinction. Use the public table API for these cases.

~~~python
from probefork import Table, coverage

for last in (42, 41):
    table = Table(9, (332, 432, 192, 256, last))
    print(coverage(table, 3)["rows"][0])
~~~

## Three witnesses

Each integer is a column with row zero in its low bit. In B exchange the final responses of rows zero and one. Those two rows agree on all ordinary columns. In the table below the scores after prescribed first purchases are in column order. They agree in both arms.

| Rows | A columns | B ending | Forced scores | Best fixed |
|---:|---|---:|---|---:|
| 5 | 28, 16, 26 | 25 | 3, 1, 3 | 3 |
| 9 | 332, 432, 192, 256, 42 | 41 | 5, 5, 4, 3, 6 | 5 |
| 11 | 1996, 368, 1408, 1536, 170 | 169 | 6, 7, 5, 4, 7 | 4 |

**Five rows.** The optimal sets in A are $\{0,1,2\}$, $\{0,1,4\}$ and $\{0,2,4\}$. The best tree missing row zero earns one. Its miss price changes from two to zero on exchange. Both solve prices vanish.

**Nine rows.** With the four ordinary coordinates named $a,b,c,d$ in order, the low-bit-first ordinary words $0,1,2$ each occur twice with both final answers. Words $5,6,11$ occur once, all with final answer zero. Both protected rows require exactly $a,b,e$ within budget. The best counts in the zero and one children after a first purchase are respectively $(3,2),(3,2),(2,2),(2,1),(3,3)$.

In A buy $e$ first. Its one side has three words, all resolvable in two steps. On the zero side ask $c$, then $a$ after a one or $d$ after a zero. This certifies rows 6, 7, 8 there. Six is optimal. On the zero side a tree solving row zero must use $a,b$ along its path. Either first split gives two groups of three, each allowing just one more success. Buying $a,b,e$ as a fixed batch solves five. The unique optimum in A has set $\{1,3,5,6,7,8\}$. In B row zero replaces row one. Thus row zero changes from costly to mandatory, with prices $(1,0)$ becoming $(0,2)$ in solve and miss order.

**Eleven rows.** The two optimal sets in A are $\{1,3,5,7,8,9,10\}$ and $\{4,5,6,7,8,9,10\}$. Row zero has solve price one. Exchanging the final responses makes it optional. The [checker](swaps.py) enumerates all success sets, including voluntary stops, and verifies that exchanging the two names maps the attainable family exactly onto its counterpart for every budget.

## Why swaps reduce to one protected pair

Delete $e$. An occupied ordinary word occurs once or twice. A singleton's final answer cannot change because the full response law agrees. On a doubleton the assignment of the two final answers may be exchanged. Each exchange acts only on the two corresponding row names. The complete support is fixed, so the isolation flags and prices of any row depend only on its own complete word. Hence one such exchange suffices to study a change affecting a designated row.

Complement ordinary columns to place this pair at ordinary word zero. Identify each other ordinary word with its nonempty set of one positions. **The exchange preserves all named isolation flags exactly when every minimal nonzero word under inclusion is a doubleton.** Indeed, if $x$ is a minimal nonzero singleton, fixing zeros outside $x$ leaves just the pair at zero and the singleton at $x$. Buying $e$ then isolates one member of the pair, which changes on exchange. Conversely every projection cell containing zero and another occupied word contains some minimal nonzero word. A doubleton there supplies a rival on each side of $e$. If there is no other occupied word, $e$ isolates both.

If there are no ordinary singletons, complementing $e$ gives a symmetry exchanging the protected rows and preserving both prices. A change therefore needs at least one other doubleton and one singleton in addition to the protected pair. This gives $N\ge5$ and at least three binary tests. At budget zero or one every policy has the same success set as some fixed schedule. This establishes the first line of the table.

## A local inclusion lemma

Two purchases can solve at least two of any two to six distinct words. A pair can be separated. A split having a two-row side allows that pair to be separated in its branch. A three-against-three split gives one success on each side. If all splits isolate single rows, peel one and then another.

In any table of distinct words, consider a target reachable at the current budget. Each of the following conditions suffices for **some** optimal tree to solve it.

1. At most one purchase remains, or one test already isolates the target. For the latter case consider an optimum that misses the target. If there is budget left at its unresolved leaf, the isolating test improves the count. Otherwise use the isolating test in place of the last split on its path. A split on at least three rows certifies at most one, and a pair can be solved completely.
2. There are at most five rows. With no split separating at least two on each side, every informative test isolates one row. A target lacking a one-test certificate must eliminate all rivals individually, giving enough budget to solve everyone. With a split having at least two on each side, three purchases solve everyone. At depth two, four rows split two against two and resolve completely. With five rows and no one-test certificate for the target, a two-test certificate includes a two-against-three split, since two one-against-four tests could eliminate at most two of its rivals. Start with that split and isolate the target in its branch. The other branch is independently optimizable. This attains three, the four-leaf upper bound with five rows.
3. There are at most three available coordinates. By the first two cases it suffices to treat depth two with six to eight distinct words in the three-cube. After any first test, each child has size $s$ between two and four and distinct two-bit suffixes. One remaining measurement can certify $4-s$ rows. The total is independent of the first choice. Use a certificate for the target in its own branch.
4. There are six rows and at least three purchases. At depth four a split putting at least two on each side solves everyone, and the one-against-rest case works as above. At depth three, either all six can be solved or the optimum is at most four. Indeed a two-step subtree on four rows solves either two or four optimally, one on five rows solves at most three, and a three-against-three split solves all six. Take a certificate of at most three tests for the target. Unless one suffices, some test in the certificate separates at least two on each side, since three individual eliminations cannot remove five rivals. Start there. In each child two steps solve at least two rows. The target child has at most four rows and remains feasible, so case 2 applies.

## Lower bounds for an inclusion-price change

Suppose an optimal tree subject to solving one protected row is being followed on that row. It must buy $e$. Until then both protected rows have the same history. At the split on $e$, each member of the pair can be solved within the remaining budget on its own side. This follows by replaying the ordinary tests along the successful path, since the two rows have identical fixed isolation flags. If the other side has an optimal continuation solving its member too, replacing just that continuation preserves the required success without decreasing the count.

Consequently, for different inclusion prices, start with the cheaper member and take its best constrained tree. At the purchase of $e$ the opposite child must have a **reachable but costly** target. The local lemma implies that at least two steps and four ordinary coordinates remain, and that this child has at least six rows. There must be at least two other ordinary doubletons still present. With none, the pair is alone. With just one, every remaining nonzero ordinary word contains its support, so any bit of that word isolates the target in either child. More generally the surviving nonzero doubletons cannot share a common bit.

The companion child therefore has at least three rows. This proves $N\ge9$, width at least five and budget at least three. These bounds are attained at once by the nine-row example.

## Why the costly and optional switch needs eleven rows

Suppose instead that $N\le10$ and the two protected rows are costly and optional in the same table. Follow an optimum solving the optional member. Discard nonsplitting steps. Denote the children at its purchase of $e$ by $R$ for the costly member and $S$ for the optional one. The previous argument gives $|R|\ge6$, $|S|\ge3$. At most one earlier step is possible, and if present it removed one singleton.

**The purchase must be first, with exactly two steps remaining.** If $|R|=6$, case 4 of the local lemma forces two steps. If $|R|=7$, $|S|=3$, so there are two other doubletons with disjoint supports and all four extra singleton words lie in $R$. Its target has a certificate using one bit from each support. With at least three steps, an optimal first split leaving at most five rows with the target allows it to be solved optimally by case 2. Six remaining rows with at least three more steps use case 4. The remaining possibility is a one-against-six split with just two subsequent steps, worth at most four. Some doubleton support has at least two singleton extensions. Using a bit from that support splits the seven rows into parts of sizes three to five and two to four. Two more tests can earn at least two in each part while solving the target, again reaching four.

If there was an earlier purchase, the two children have sizes six and three and the full budget is four. The discarded singleton contributes at most one, so the tree earns at most seven. Buy $e$ first instead. The enlarged costly side has six or seven rows with two disjoint doubleton supports and at least three singleton extensions. A bit in a support having at least two extensions gives two parts of sizes between two and five, each allowing at least two successes in two steps while solving the target. The other side has at most four rows and resolves completely in three steps. This gives at least seven including the costly row, a contradiction.

**Any optimum opening with $e$ solves the optional member.** In $S$ there are three or four rows. Its target is reachable in two steps and no one bit isolates it, since the nonzero doubletons have no common bit. Thus three rows resolve completely, and four must have a balanced split and also resolve completely. On six rows in $R$ a two-test certificate can earn at least two. Some test in it excludes three or four rivals, so the target is either in a pair or in a triple opposite a triple. Since inclusion is costly, the optimum in $R$ is three. On seven rows in $R$ the optimum must also be three. Otherwise the total would be at most five. In the whole table, choose a bit of a doubleton support having at least two singleton extensions. The positive side has four to six rows and admits at least two successes in two steps. The side containing the pair has just one other doubleton, with every singleton on the $R$ side of $e$. Asking $e$ and then a bit of that other doubleton gives at least three, including both protected rows. This contradicts costliness if five were optimal.

It remains to exclude a different optimal opening missing both members.

- **Total seven, with four rows in $S$.** There are ten rows. If both members are missed, the child containing the pair must have six rows and the other four. This follows from the two-step limit of three successes on any five or more rows. If the six rows are three doubletons, two steps there earn at most two. Otherwise the six consist of the protected pair, one other doubleton and two ordinary singletons extending it. A bit of the other doubleton isolates the protected pair, then $e$ solves both. On the opposite side a bit distinguishing the two singleton words isolates one of them. This attains three including the costly member.
- **Total six, with three rows in $S$.** There are two other doubletons and three or four extra singletons, all in $R$. Any ordinary opening removing either doubleton from the pair's branch permits optimal inclusion of both members there. With one other doubleton left, $e$ followed by a bit of its support gives four when no extra remains and three otherwise, the two-step maximum. Therefore an alternative optimum must open with a bit $j$ absent from both supports. That bit must select at least three extras to reach six.

For the last case take one bit from each of the two disjoint supports. Together their positive sides cover all the extras. If there are three extras, some chosen bit covers two or three. Open with that bit. Its positive side contains a doubleton and these extras, so $j$ splits it two against two or two against three. Its opposite side can solve both protected rows optimally, giving at least six in total. For four extras write $a$ for the number covered by a chosen bit. If $a=1$, the positive side resolves three and the other side gets three including both targets. If $a=4$, the corresponding guarantees are two and four. If $a=3$, $j$ selects two or three of them and gives three on that side, while the other side gets three. Thus each chosen bit covers zero or two extras. Covering all four forces a partition into two pairs. Since $j$ selects at least three extras, it contains an entire pair. Open with its corresponding bit and $j$ splits the positive side two against two. The opposite side solves both protected rows and one further row. In every case an optimum could include the costly member, a contradiction.

## Reproduce the checks

~~~sh
python -B -S -m tools.rowcheck.swaps --check
python -B -S -m tools.rowcheck.swaps --check --package
~~~

[swaps.py](swaps.py) uses the [full attainable-set enumerator](verify.py). For widths one to four it anchors the pair at zero and gives every other old word one of four states, empty, only answer zero, only answer one, or both. It checks the minimal-word criterion against direct projection on every such support. The admitted support counts are 1, 2, 14 and 1,438.

A second enumeration checks the remaining population cases below nine rows at unrestricted width. After excluding the cases settled by the common-bit argument and the answer-complement symmetry, there are two additional doubletons and one or two old singletons. Orient each ordinary test to answer zero on the protected pair. Constants, duplicates and complements add no informative choices. Every other ordinary test is a nonempty subset of the remaining old classes. The code visits all $2^7$ and $2^{15}$ menus of those tests, retaining distinct old words and the required inclusions. A further five-test search through ten rows checks budgets three and four, reducing by ordinary coordinate permutations and complementing $e$. All searches count normalized records. The lower bounds above are analytical.

At width five, 1,043 nine-row records and 3,600 ten-row records remain after these reductions. Across the two budgets, 2 and 180 respectively have different inclusion prices. Every one of those differences exchanges mandatory and costly status. [The quick tests](test_swaps.py) also compare individual prices with independently reweighted optimization and check that a minimal nonzero singleton really prevents an exchange.

The numerical examples also include the ten-row and fifteen-row cases used during development. In the fifteen-row case, the ordered old-word states from 0 through 15 are `3,0,0,0,3,1,0,1,3,0,0,3,2,0,3,3`, with 1 and 2 denoting just answer zero and just answer one, respectively. The two best inclusion counts are five and four. The ten-row pair gives six and seven. The package check recomputes all public row reports and witnesses and requires each strict family rejection to occur for the specific within-block exchange.
