# When two purchases and all 34 features are insufficient

A uniform prior on 16 rows can give unequal probabilities to complete response words. With two purchases, even a policy that compares **all 34 features of all eight tests together** can then miss the unique optimal opening. The two instruments here differ in one test. They have the same target partition and exactly the same feature vectors at every test position.

## The instruments

Use zero-based row and test indices. Bit $i$ of a column mask records the response of row $i$. Both instruments start with the seven masks

~~~text
61680  4080  67  119  140  255  35000
~~~

Append 15360 on the left or 49920 on the right. Either choice splits each of the old triples $\{8,9,10\}$ and $\{12,13,14\}$ into a doubleton and a singleton. The other eight old classes remain intact. Both instruments have twelve complete classes. The doubletons are $\{0,1\}$, $\{4,5\}$, $\{8,9\}$ and $\{12,13\}$.

A row earns credit when its complete class is certified. For a doubleton, this requires proving exactly which two rows remain indistinguishable. The table gives the number of rows certified by each prescribed opening followed by an optimal second decision.

| Instrument | Test 0 | Test 1 | Test 2 | Test 3 | Test 4 | Test 5 | Test 6 | Test 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Left | **4** | 3 | 3 | 2 | 1 | 0 | 3 | 2 |
| Right | 3 | **4** | 3 | 2 | 1 | 0 | 3 | 2 |

Using the full response table gives a certification rate of $4/16$. A policy seeing just the feature vectors and legal-action mask must choose the same distribution of openings on both instruments. With equal instrument weights, even granting perfect continuation, it can certify at most $7/32$ of the rows. This loses at least $1/32$ against the optimum. Randomization cannot raise the average above the best column sum divided by 32.

## The lost information

On the left, opening with test 0 or 1 produces two children, each with eight rows in six classes. The table lists the class sizes that can be isolated individually by one further measurement. Each candidate in a list can require a different test.

| Opening | Answer 0 | Answer 1 | Best total |
|---|---|---|---:|
| Test 0 | 2 | 1, 1, 2 | 2 + 2 = 4 |
| Test 1 | 2, 2 | 1, 1 | 2 + 1 = 3 |

With six classes, one binary split can isolate at most one class. The attainable mass therefore depends on the largest entry. The encoder records the **sum** of the isolatable masses as a fraction of the child size. A single doubleton and two singletons both give $2/8$. Here the other summaries also agree after ordering the two child vectors. In the right instrument the two rows of this table exchange roles.

For example, on the left take test 0. If it returns 0, test 2 can certify $\{0,1\}$. If it returns 1, test 7 can certify $\{12,13\}$. On the right the analogous plan starts with test 1 and can certify $\{0,1\}$ or $\{8,9\}$.

## What matches

All labeled response counts through order two agree, as do the numbers of certified rows for every fixed batch within the budget. The best fixed batch certifies three rows on either instrument. Three pairs certify different names.

| Tests | Left | Right |
|---|---|---|
| 0 and 7 | 12, 13 | 8, 9 |
| 1 and 7 | 12, 13 | 8, 9 |
| 6 and 7 | 11 | 15 |

That distinction is necessary here. If every pair certified the same named rows, each unchanged opening would have the same value on both instruments. Its first answer partitions the names identically, and the certified names of each fixed pair determine the reward for its second action in either child. With equal optima and one replaced test, different unique best openings would then be impossible.

Of the 256 indexed batches, eight have different unordered cell-size profiles. The smallest exceptions are $\{0,6,7\}$ and $\{1,6,7\}$. This witness concerns the information in the current features. It does not establish a collision under matching all fixed profiles, or for the [distinct-word case](README.md).

## Reproduce

Run from the checkout. The [checker](duplicates.py) enumerates the second measurements and all fixed batches. It reconstructs all 272 input coordinates with exact rational arithmetic and compares them with the [saved values](duplicates.json).

~~~sh
python -IBS tools/twoleft/duplicates.py --standalone
python -BS -m tools.twoleft.duplicates
~~~

The first command uses only the standard library. The second also checks the public `Selector` and `Oracle`. The optional check below requires NumPy and a C++17 compiler. It compares the native feature bytes, action masks, fixed optima and adaptive counts.

~~~sh
python -m experiments.native
python -m tools.twoleft.duplicates --native
~~~
