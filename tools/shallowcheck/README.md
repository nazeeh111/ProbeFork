# A two-step rule can clear the common-opening limit

[Decision records](records.csv) · [Code](__main__.py) · [Original experiment](../../docs/placement.md)

This exploratory baseline was designed during review after examining the original placement study. It uses the whole aligned prediction table and a fixed deterministic rule. It receives neither optimal first-action values nor fitted weights. The earlier shared-opening ceiling concerns agents that use the same distribution of first actions on two arrangements. It does not bound every shallow policy.

## Rule

Mark each world whose full response word uniquely determines the specimen name. A public success must come from a marked world. Let $p$ be the number of such marks in a cell of the current transcript. When only one purchase remains, assign the cell value $p$ if at most two distinct names survive, or $\min(p,2)$ otherwise.

This is an upper bound. With more than two names a binary measurement cannot put a single name on each of its two branches. At most one branch can succeed. That name has at most two worlds, one per setting. The bound does not require that any remaining test realize this split.

Choose the first ordinary test to maximize the sum of these bounds after the best following ordinary test in each branch. Exclude the uncertain sensor from those two stages and skip the second test on a branch where no ordinary test splits the survivors. On the reached branch only, optimize the actual last purchase over all remaining tests, including the uncertain sensor. Stop when it cannot add a public success. Use the original shared test priority within a pair for every tie.

## Results

| Pair source | Shared first | Two-step rule | Exact | Different openings | Purchases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apertures | 6,693 | 6,894 | 7,347 | 248/320 | 54,486 |
| Phase plates | 2,637 | 2,716 | 2,898 | 100/128 | 21,572 |
| Homometric | 2,667 | 2,754 | 2,930 | 98/128 | 21,652 |
| Rewirings | 2,786 | 2,858 | 3,044 | 90/128 | 22,082 |
| Adders | 2,640 | 2,652 | 2,884 | 76/128 | 21,734 |

The counts in the first three columns give public identifications across both arrangements, both settings and all 16 names. There are 64 trials per pair. The primary score was 6,894 / 20,480 (33.66%) at 2.660 purchases per trial. Full-depth hand and learned search achieved higher coverage on these cases. The rule uses full-word information before its first purchase and simulates two stages. It supplies a counterexample to interpreting a gain over the shared-opening ceiling as proof of learning or of full-depth planning. The comparison is descriptive. It has no separate held-out selection or multiplicity adjustment.

## Replay

~~~sh
python -m tools.shallowcheck --episodes
~~~

This requires NumPy. The checker reads the paired prediction tables, test priorities and exact prices. It chooses the tree without using the prices, checks every count against its forced-opening limit and submits 53,248 reports to the public verifier. Each tree has seven positions in breadth-first order. A zero reading takes the left child. Test −1 denotes a stop or unused node. Omit `--episodes` to check the trees and aggregates only.
