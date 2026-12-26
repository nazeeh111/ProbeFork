# The remaining depth-three case

This supplements the depth-four-and-up screen construction. It uses the same uniform independent setting and name, the same certified identification scores, one possible changed binary column, and the exact matching rules in Family.check.

At h=3, N=8 and D=4 the maximum transfer loss among assisted-perfect matched families is **1/4**.

## Upper bound

An assisted-perfect tree certifies all four aligned names publicly. If public perfection is possible there is no gap. Otherwise the leaf count proves that at least three worlds fail. Suppose exactly three fail. There must be eight occupied leaves, one successful singleton, one failure of size three, and six successes of size two. Just one name splits across settings. The query at which its two histories separate must be e.

At that query the subtree contains both exceptional leaves. Every other leaf there has two worlds, so the number of names entering this subtree equals its number of leaves, a power of two. All other names there must be aligned. Because there are just four aligned names in total, the subtree has size two or four.

At size two some unmeasured ordinary test must distinguish the reversed and aligned names. If none did, in one setting they would agree on all tests, preventing assisted perfection. Substitute this test to obtain public perfection.

At size four the parent is the root and must ask an ordinary test. Equal intersections of the two changed versions with that ordinary test, and equal marginals, imply that in each root branch the two orientations of reversal occur equally often. A branch containing exactly one reversed name is impossible. Thus at least four worlds must fail, giving at most 12/16 public success and loss at most 12/16 − 8/16.

## Equality

The ordinary masks are **84, 88, 160, 144**, using name j as bit j. The two versions of e are **202** and **58**. Substitute **240** for the control. This passes Family.check for a circuit and a grating, including after serialization and replay.

The only balanced test in either arm is e. Start with e. After zero ask 84, after one ask 88. If the answer to the second purchase is zero then ask 160. If it is one then ask the unused one of 84 and 88. This gives perfect assisted identification. Reversals 4, 5, 6, 7 all fail publicly on any assisted-perfect tree.

A public-optimal policy starts with 84. On one, ask 88 to identify 2 and otherwise use 144 to distinguish 4 from 6. On zero, ask 160. If positive, use 144 to distinguish 5 from 7. If negative, use e to identify 0 and fail on 1 and 3. This gives 12 public wins at 46 pooled purchases. The full deterministic score frontier from the independent solver in edge.py is (A,S,cost) = (16,8,48) and (12,12,46). The scalarized threshold is one half.

## Scope

With two reversed names the equal totals require opposite orientations. Equal intersections then force the two to agree on every ordinary reading. Swapping those two names within their ordinary class reconciles the settings, which Family.check prohibits. With no reversals or no aligned names, equality or global complementation is prohibited. Consequently D=2 and D=4 are the only possible aligned counts at depth three. The separate D=2 attaining family handles the other case.
