# Two detectors that no nominal experiment can tell apart

This is a post hoc analysis of the [adversarial audit](SHIFT.md). After observing false alarms, we inspected all eight-bit words and found 67 menus with a complete response collision. The argument and exact optimization below extend that observation. They do not change a training run, a menu, the declared hypotheses or a previous score.

## A concrete identification boundary

Consider `add8u_0FP-pins-002`. A probe reads one bit of a simulated eight-bit adder. The declared library contains the healthy exact adder and fifteen detectable stuck signals. Add $z$, the healthy approximate adder. The first seven tests return the word $(1,1,1,1,1,0,0)$ on $z$. Both alternative eighth tests use input $(0,0)$.

| Physical truth | Ordinary readings | Read pin 1 | Read AND of pins 0 and 1 |
|---|---|---:|---:|
| Each of the 16 declared exact-adder functions | Varies by function | 0 | 0 |
| Healthy approximate adder $z$ | 1 1 1 1 1 0 0 | 1 | 1 |
| `n_18` stuck high | 1 1 1 1 1 0 0 | 1 | 0 |
| `n_21` stuck high | 1 1 1 1 1 0 0 | 1 | 0 |
| `n_189` stuck high | 1 1 1 1 1 0 0 | 1 | 0 |

The last three rows are absent from the declared model. With the single-pin detector, even buying the entire eight-test menu leaves $z$ indistinguishable from three externally distinct faults. With AND, **one test** identifies $z$ against every named stuck signal of the exact adder. The original 17-row response tables are identical, right down to row labels and reported polarities.

A controller seeing only those tables and acquired bits cannot distinguish the installed detectors on any number of episodes drawn from the declared support. Couple the hidden rows and the controller's random draws. The first action is identical. Its response is identical. Induction makes every subsequent choice, observation and table-based reward identical. With a uniform prior on the two detectors, any decision about which one is installed has accuracy at most $1/2$ from this evidence. Access to physical wiring descriptions, additional mechanisms or tester metadata can break the coupling. AND requires additional measurement hardware even at equal bit cost.

Across all available detector menus, a full-word collision of this type occurred on 63/255 single-pin menus and 4/254 parity menus. The 67 menus account for 74 colliding omitted functions counted per menu. The nonlinear detector separates the rival everywhere in this finite audit. Full-library labels and all detector readings come from the [source-level force runs](EQUIVALENCE.md). The pair is constructed using the rival and the complete nominal library.

## Exact cost of avoiding a false rival declaration

Let $I$ be the declared nominal functions, $O$ the additional full-function classes of the original device and $z$ the rival. The instrument has eight unit-cost tests. The controller must identify $z$ whenever it is true. It earns one nominal success per row of $I$ certified against $I\cup\{z\}$ within budget $B$. Among the omitted faults, we count the ones where it falsely identifies $z$. This is a specific error criterion. It omits errors among the other nominal labels.

For an acquired test subset $T$, let $I_T$ and $O_T$ be the members of $I$ and $O$ agreeing with $z$ throughout $T$. Along the unique path followed by $z$, a sound terminal declaration requires $I_T=\varnothing$. Each member of $O_T$ must then receive the same declaration. Conversely, the batch $T$ suffices to detect $z$ and causes exactly $|O_T|$ such errors if the controller only declares $z$ on complete agreement. A disagreement permanently rules out $z$. Thus the smallest attainable count of false rival declarations, ignoring nominal coverage, is

$$
\min_{|T|\le B,\ I_T=\varnothing}|O_T|.
$$

Randomizing cannot reduce this count in expectation while retaining perfect detection. The optimum is over all unused tests, including tests constant on the remaining declared candidates. We allow purchases until the budget even if $z$ is already alone. A disagreement with the entire declared library may be rejected. This convention also permits an instrument to acquire the chosen tests as one batch before reporting.

For the tradeoff with nominal coverage, retain one scalar $F(T)$ per prefix **set**. It is the largest accumulated nominal success in branches already diverged from $z$, over every ordering of $T$. Let $V(S,h)$ be ordinary optimal nominal coverage in a branch containing $S$ nominal survivors with $h$ tests remaining. The detector is constant once $z$ is ruled out, and all previously used tests are constant within $S$. The original nominal oracle therefore suffices. Define $V(\varnothing,h)=0$. Initialize $F(\varnothing)=0$. For every unused test $j$ update

$$
F(T\cup\{j\})\gets\max\left\{F(T\cup\{j\}),\
 F(T)+V(I_T\setminus I_{T\cup\{j\}},B-|T|-1)\right\}.
$$

The second term counts exactly the newly diverging branch. It can be optimized independently of the remaining $z$ path. Induction on $|T|$ proves both the upper bound and attainability by joining those optimal branches. Keep the nondominated terminal points $(|O_T|,F(T))$, minimizing the first coordinate and maximizing the second. A witnessing test sequence and nominal branch solver specify the whole policy. These points describe deterministic policies. For randomized policies, the efficient boundary comes from convex mixtures of deterministic frontier points.

Changing the detector leaves every $I_T$, hence every $F(T)$, invariant. It may reduce $|O_T|$. In particular, every sequence containing the two-pin detector has zero false rival declarations. An unconstrained optimal sequence might omit the detector entirely. The calculation keeps both possibilities and cross-checks the best nominal score against $Z$ from the [17-row reference](FRONTIER.md). The [simple guard](GUARD.md) always takes the detector on the rival path, so its nominal performance and bit cost are unchanged when swapping detectors.

## A substitution theorem

Suppose one available detector returns zero on every function in $I\cup O$ and one on $z$. Any sound decision tree required to detect $z$ has another tree with **the same outcomes on the declared rows and zero false rival declarations**. This holds irrespective of the weights assigned to the declared rows.

To see why, follow $z$ to the first measurement after which no declared nominal row remains. Immediately before that measurement, every remaining declared nominal row must give the opposite answer to $z$. The detector implements exactly this partition. It is still available, since a prior detector purchase on this path would already have isolated $z$. Replace the separating measurement by the detector, routing answers to the corresponding old children. The positive child can immediately identify $z$. Repeated detector queries in the nominal child have a known result and can be removed. Branches that already excluded $z$ never need to declare it. Reject any observations impossible under the declared model. Every declaration of $z$ now requires the detector's positive bit. The hard budget and all declared verdicts survive. Measurement cost in individual episodes may decrease.

Consequently the robust detector's efficient frontier is the single point $(0,Z)$. A policy achieving it may also exist without buying the detector on particular menus. This conclusion does not protect an incorrect nominal diagnosis when the actual fault lies outside $I$.

## What was unavoidable here?

For each of the 1,018 available menu-budget cases, the smallest achievable false count with the single-pin detector equaled the number of omitted functions matching all eight rival readings. At least one false rival declaration was inevitable on 134 cases. In 182 cases it was inevitable **if** the policy also had to attain the best nominal score $Z$. Exactly 50 cases had a tradeoff between the smallest false count and the best nominal score, two of which already had a permanent collision.

For instance, with `add8u_0FP-pins-014` at budget three the single-pin instrument permits five nominal successes at zero false declarations, or six successes at one false declaration. Both points require perfect detection of $z$. The two-pin instrument permits six successes at zero false declarations.

| Exposure to omitted nominal functions | Pin menus | Parity menus |
|---|---:|---:|
| Best false rival rate, detection required | 0.525% | 0.025% |
| Best false rival rate also requiring $Z$ | 0.584% | 0.235% |
| Observed guarded paired policy | 1.586% | 0.987% |
| Best false rival rate with nonlinear detector and $Z$ | 0% | 0% |

Fractions condition on an omitted function drawn uniformly within each menu, then weight the retained systems, budgets and four designs as in the [guard analysis](GUARD.md). The class weights describe this finite sensitivity study. Real hardware failure rates are unknown.

The [solver](coverage.py) records one witness for every nondominated point in [the frontier archive](evidence/coverage.jsonl.gz). The `path` is the test order followed by $z$, using index 7 for the detector. To complete the tree, run the nominal oracle on a diverging branch with the remaining budget. An independent test enumerates both branches of all reachable decision trees on a small instance. The archive checker compares every observed guarded controller with the dynamic-program bound and every false rival count with its subset prediction.
