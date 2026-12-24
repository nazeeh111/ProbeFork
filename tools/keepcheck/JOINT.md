# Protecting several diagnoses can cost almost every success

Consider a uniform library of distinct binary response words. A successful diagnosis isolates one row. For a feasible priority list $I$, let its **inclusion price** be the best unconstrained count minus the best count attainable by a tree certifying every member of $I$. Use a hard limit on the number of single-use tests on each path. A pure leaf must be reported as a success. An experimenter may stop early in an unresolved cell.

A detector can change on just **four entries of one column** and alter this price by almost the entire population. The two tables have the same complete labeled response law. Every fixed subset identifies exactly the same names, and the individual costs of including and of missing **every** name agree. Even all inclusion prices for lists of fewer than $K$ names agree at zero. A feasible incumbent can have the same success set in the two arms, yet protecting that set can cost nearly every otherwise attainable success in A and nothing in B.

These controls test the meaning of an aggregate guarantee. The construction is retrospective and extremal. The main random generator excludes permutations within the old response classes.

## Run the example

The two 128-row panels have fourteen tests and a budget of seven. The priority list comprises cases 0, 51, 78 and 125.

~~~sh
python -BS -m tools.keepcheck.swapped --panel circuit --arm a > a.json
python -BS -m tools.keepcheck.swapped --panel circuit --arm b > b.json
python -BS -m probefork retain a.json --budget 7 --case 0 --case 51 --case 78 --case 125 --proof protect.json
python -BS -m probefork check-retention a.json protect.json --budget 7 --case 0 --case 51 --case 78 --case 125
python -BS -m probefork retain b.json --budget 7 --case 0 --case 51 --case 78 --case 125
~~~

| Menu | Maximum count | Prior cases retained at that maximum | Best count retaining all four | Price |
|---|---:|---:|---:|---:|
| A | 120 | 2 | 88 | 32 |
| B | 120 | 4 | 120 | 0 |

The [public integration check](public.py) replays both policy objectives against direct optimization, serializes and reloads every proof, and exercises an altered count and the wrong menu as negative controls. To run the [finite constructions](swapped.py) independently of the optimization library, use the first command. The second adds a local Icarus Verilog replay. Both include a direct optical field calculation. Use `--panel grating` for a programmable reference field on one detector.

~~~sh
python -BS -m tools.keepcheck.swapped
python -BS -m tools.keepcheck.swapped --verilog
python -BS -m tools.keepcheck.public
~~~

[Enumeration and device checks](swapped.json) · [Checked public proofs](public.json)

## Why the price can change so much

Let $b\ge6$, $n=2^b$ and $2\le K\le 2^{b-2-\lceil\log_2 b\rceil}$. The construction uses $2n$ rows, $2b+K$ tests and budget $b+1$. Its two unrestricted optima are $2n-8$. The difference in inclusion prices, as a fraction of $2n$, is at least

$$
1-\frac{4K+12b-4}{n}.
$$

The bound tends to one even for $K$ of order $n/\log n$. At the unrestricted maximum, the more expensive arm need sacrifice only **two** incumbent successes. This separates the number that must be lost from the price of refusing to lose any.

### A local library

Begin with the $n$ binary words $x$ of length $b$ and a budget of $b$. Write $x_0$ for the low bit and $u_j$ for the unit vector of coordinate $j$. Choose $K$ pairs of centers $(c_i,d_i)$ indexed from one, such that all $2K$ suffixes after deleting bit zero have pairwise Hamming distance at least three. For a constructive choice, require the bitwise XOR of occupied suffix positions to vanish, indexing positions from one. No single coordinate or pair of distinct coordinates has XOR zero. With $r=\lceil\log_2 b\rceil$ check bits, this leaves at least $2^{b-1-r}$ suffixes. Assign arbitrary values at the positions other than powers of two, then use the powers of two to correct their XOR. Set bit zero to one at the last pair and to zero at every other pair. Call centers with that bit one high and the rest low.

1. For each pair $i$, offer a variant of bit zero that omits that pair. It agrees with the ordinary reading except at $c_i\oplus u_0$ and $d_i\oplus u_0$, where it gives the corresponding center's bit.
2. For each coordinate $j>0$, offer two readings. They use the same rule, omitting either the first pair or the last pair at the two corresponding $j$-neighbors.
3. Include one marker. It reads $x_0$ within Hamming distance one of every center. For each high center $x$ and $j>0$ it also reads one on $x\oplus u_j\oplus u_0$. It reads zero elsewhere. The extra points lie outside every center ball by suffix separation. The marker has $2K+4b-4$ positive responses.

**Unrestricted optimum.** Each center has $b$ unit neighbors. No test on its path can eliminate more than one such neighbor. A coordinate reading that omits the center's pair eliminates none. Opening with it leaves both omitted centers unresolved, each with at least one rival in its own disjoint ball. At least four rows are therefore lost. A marker opening certifies at most $2K+4b-4+n/2\le n-8$ rows by the capacity of the other branch. This follows from $2K\le n/16$ and $4b+4\le 7n/16$ for $b\ge 6$.

Conversely, open with any bit-zero version. After answer $a$, complete the suffix using versions omitting a pair with low bit $1-a$. All readings are genuine for every word except the two altered at the opening. These two read their genuine suffixes, since the altered suffix neighbors are distinct from them. The resulting two collisions with their centers are the only failures. Hence the optimum is $n-4$. The $K$ failure sets are disjoint, so the full words are distinct.

**Full retention.** Suppose at least one member of every pair must be included. The marker must come first. Compare the table with the ideal cube on which every coordinate test reads its ordinary bit and the marker always reads zero. The rows where any reading differs are

- The $2K+4(b-1)$ altered neighbors.
- The two high centers.
- The $2(b-1)$ extra positive marker words.

Their total is $E=2K+6b-4$. Route the ideal cube through the actual marker-zero subtree, extending any unavailable histories by immediate stops. Every nonempty ideal leaf contains at least two words, because only $b-1$ further coordinate readings are affordable. If an unaltered word is certified, at least one of its ideal leaf companions must be exceptional. Two unaltered words would still follow the same actual path. These companions are distinct across successful leaves. Hence at most $E$ unaltered and $E$ exceptional words can succeed.

**An actual incumbent.** Any subset of centers can be precisely the success set. Purchase the marker and then the suffix tests omitting a pair with the opposite marker answer. Stop whenever there is no longer a requested center in the cell. All acquired suffix readings are genuine, and the marker separates each center from the other word having its suffix. At a split where one branch first loses every requested center, take a center $x$ remaining on the other side. The abandoned branch contains the two distinct words $x\oplus u_j$ and $x\oplus u_j\oplus u_0$, where $j$ is the tested suffix position. Both have the same marker as $x$. Both marker sides have at least two words as well. Such early stops therefore certify no unintended case. The policy needs the public priority list and surviving rows only. Off the prescribed path it can stop if its next reading is constant.

### Two matching instruments

Duplicate every local word, labeling the two copies by $(x,s)$ with $s\in\{0,1\}$. Local tests ignore $s$. One additional test $e$ gives $s$ in A. In B it reverses the answers on both copies of $c_1$ and both copies of $d_K$. This swaps complete words within two old pairs.

- The complete labeled laws agree. Every fixed strategy on the response histories has the same count and expenditure distribution in both arms.
- A batch without $e$ identifies nothing. With $e$, a name is isolated precisely when its local word is isolated by the local tests. Thus the fixed identifying sets agree by name.
- The two copies of any local word have identical marginal prices for inclusion or omission. Complementing all $e$ answers gives a symmetry between the two copies in a given instrument. Exchanging the two copies within any pair cannot affect any of these individual prices.

We may optimize the two sides of $e$ independently at local budget $b$. For the upper bound supply the required answer to $e$ without charge, simulating a global tree on each side. Stop after $b$ local tests if necessary. Every original success used $e$, since the corresponding word has two copies, and so needed at most $b$ local tests. Its local diagnosis is preserved. Conversely, buying $e$ first implements any two local trees, one per side.

Both global optima are therefore $2n-8$. Any list of fewer than $K$ names can avoid one of the disjoint failure sets on each side. To see the difference on a larger list, protect all $(c_i,0)$ and $(d_i,1)$. The marker rule after $e$ gives exactly those $2K$ successes on either menu. In A both sides need a member of every pair. Their combined count is at most $4E$. Every local optimum must open with a coordinate reading and hence must sacrifice one of its required centers on that side. The coordinate-zero schedules attain that minimum of one. In B the zero side has no requested member of pair one, and the one side has none of pair $K$. Thus both can include every required case for free. The claimed normalized bound follows by subtracting and dividing by $2n$.

The finite example uses $b=6,K=2$, with the four five-bit suffixes $0,7,25,30$ and pairs $(0,14),(51,61)$. They satisfy the same distance and marker-size bounds. The $b=7,K=4$ example uses all eight XOR-zero suffixes on six positions.


## Can one exchanged pair suffice?

Fix a list feasible in both arms. **When every ordinary word occurs twice**, the price change for just one exchange is bounded by half the population. Indeed the extra test separates the two copies, so the preceding reduction gives two local optima. A swap can only move one obligation from one side to the other. One maximum can increase, the other can decrease, and each ranges from zero to $n$. The bound is asymptotically sharp. Protect only $(c_i,0)$ for all $i$ and flip the two copies of $c_1$ alone. The first arm restricts the entire zero side to $2E$ successes, while in the second each side has a vacant pair and attains $n-4$.

**When some ordinary words occur only once**, a single exchange can instead change the normalized price by almost one. This second example preserves the complete labeled law and every fixed identifying family. The proof below makes no assumption about matching inclusion prices on shorter lists.

Take $b\ge6$, $n=2^b$, and two centers $L=0$ and $H=15$ (low bit first). Use the earlier local construction with two groups of one center each in place of pairs. There are two readings $q_j^L,q_j^H$ of every coordinate $j$. The superscript indicates which center's neighbor has its reading altered. The marker $p$ reads the low bit on both balls and at $H\oplus u_j\oplus u_0$ gives one for $j>0$. It is zero elsewhere. There are $3b$ exceptional cube words relative to ordinary coordinates with constant zero marker.

We will place some ordinary response words in a large bank, some in a small bank, and some in both. Obtain additional ordinary words as follows. Let $Z$ return zero on the marker, $(0,1)$ on $(q_0^L,q_0^H)$, and bit $j$ of 48 on both suffix versions at $j>0$. Write $Z_j$ for the same word with only $q_j^L$ toggled and $Z'_j$ for that word with both $q_j^L,q_j^H$ toggled relative to $Z$. Their low-omitting suffixes differ from both center suffixes. No such word occurs in the cube. The only cube words with this pair of bit-zero readings are the bit-zero neighbors of $L$ and $H$.

| Bank | Ordinary words | Size |
|---|---|---:|
| Large | Whole cube plus $Z$ | $n+1$ |
| Small | $L,H$, all $H\oplus u_j$, all $H\oplus u_j\oplus u_0$ for $j>0$, and $Z,Z_j,Z'_j$ for the suffix positions | $4b$ |

A final test $e$ returns the bank bit, zero for large and one for small. The second menu exchanges the bits of the two $H$ rows and changes nothing else. Every complete response frequency agrees. For either copy of $H$, a fixed identification needs $e$, all $q_j^L$ with $j>0$, and at least one of $q_0^L,p$. Necessity follows from the other copy and the ordinary neighbors $H\oplus u_j$ in both banks. Sufficiency follows by checking the suffixes. The only possible remaining cube rival with that low-omitting suffix is $H\oplus u_0$, and either $q_0^L$ or $p$ rules it out. This verifies every named fixed flag, since all unchanged names keep their readings and the same labeled counts.

Protect three names, the large-bank $L,H$ and small-bank $Z$. Use budget $b+1$. The incumbent has the same rule in either arm, with the public table, required names and history as inputs. This allows it to stop on different branches of the two menus. It begins with $e,p$. If a protected row remains, read the suffix versions omitting the opposite marker side in the large-response branch. In the small-response branch use $q_j^L$ on both marker outcomes. Stop as soon as no protected name remains. This solves precisely the three named rows in either menu. The added small-bank rows ensure two rivals on every abandoned suffix branch. On the high-center path they are the two words differing from $H$ in suffix coordinate $j$ alone or also in coordinate zero. On the $Z$ path they are $Z_j,Z'_j$.

In the first menu, the two large-bank centers each need to exclude a full star of $b$ unit neighbors and their other-bank copy. Any coordinate test eliminates none of those $b+1$ rivals of the center it omits. Thus an incumbent-preserving tree must open with $e$ or $p$. If it opens with $e$, the large branch must next buy $p$. If it opens with $p$, the marker-zero branch must next buy $e$. To see this, $L$ still needs $e$ and every $q_j^H$ on its path to exclude its twin and suffix neighbors. The small-bank $Z$ still needs $e$ and every $q_j^L$ to exclude its twin and the $Z_j$. Only $b$ measurements remain, and only $e$ serves both.

Every unaltered large-bank cube row therefore spends two measurements before any ordinary coordinate. As above, at most $3b$ unaltered rows can succeed, along with at most $3b$ exceptional rows. Including all other rows gives an upper bound of $10b+1$. In the second menu, buy $e$ and, on its zero side, start with $q_0^H$ followed by the appropriate suffix readings. Among cube words only the pair $H,H\oplus u_0$ would fail. The extra large-bank $Z$ can disturb at most one more diagnosis and cannot disturb $L$. On the one side the incumbent's marker and suffix readings solve $H,Z$. Consequently at least $n-1$ successes can be kept. The normalized price difference is at least

$$
\frac{n-10b-2}{n+4b+1}\longrightarrow 1 .
$$

This compares two feasible systems. It is possible to mandate the same three successful diagnoses before and after the change. Their inclusion price is measured against identical unrestricted maxima.

At seven purchases, only rows 15 and 66 of 89 exchange readings. Prior cases 0, 15 and 78 can be retained with 49 successes in A and 85 in B. Both unrestricted maxima are 86. Both require giving up at least one of the three names to reach the maximum and one suffices. The 157-row variant gives 58 versus 153, with 154 attainable in either arm when one prior success may be dropped.

For these two finite examples the [test](test_audit.py) additionally finds a maximum-count tree solving both exchanged names. Thus all individual **inclusion** prices agree. Prices for unchanged rows agree by the complete response law, and those for the exchanged rows are zero. In contrast, the individual prices of missing the exchanged names are one and two in the 89-row example and switch places with the instrument.

The [manuscript proof](../../paper/protection.tex) also treats individual inclusion for all $b\ge6$. The strengthened argument solves the small bank completely with $b$ readings after $e$. It yields a normalized difference of at least $1-(10b+5)/(n+4b+1)$ and shows that an optimum can include both exchanged names. The [separate sparse checker](../check_sparse.py) compares explicit trees to direct optimization at $b=6,7$ and checks the balance argument through $b=11$.

~~~sh
python -BS -m tools.keepcheck.swapped --sparse --panel circuit --arm a > sparse-a.json
python -BS -m probefork retain sparse-a.json --budget 7 --case 0 --case 15 --case 78
~~~

## An obstruction within a single menu

[An even smaller example](joint.py) uses the same local construction with one center per group, without the bank test. Its $K$ designated centers are the sole successes of an incumbent. Every strict subset is free to mandate, since one group may be omitted. All $K$ require the marker first and hence allow at most $2(K+3b-2)$ successes. The unrestricted optimum $2^b-2$ need drop only one named case. With five purchases and two priorities, mandatory inclusion of both lowers the optimum from 30 to 19.

~~~sh
python -BS -m tools.keepcheck.joint --verilog
python -BS -m tools.keepcheck.joint --panel grating > two-cases.json
python -BS -m probefork retain two-cases.json --budget 5 --case 0 --case 15
~~~

The [record](joint.json) contains all six finite checks, including public planner integration on the 32-row instrument.
