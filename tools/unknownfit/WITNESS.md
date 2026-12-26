# Two readout arrangements with the same opening features and different best tests

The circuit below has two possible readout arrangements, A and B. Each arrangement still has the two hidden settings, left and right, used in the [study](../../experiments/unknown/PROTOCOL.md).

* All fourteen opening vectors agree **including the true distinct-specimen count**. The two best opening sets are disjoint. An opening rule that sees only these vectors achieves at most 20 successes per 64 equally weighted worlds, even with optimal later decisions. Knowing the response tables permits 24.
* In a separate experiment, hide the installed arrangement across visits. Readings and the Assisted and Joint feedback bits cannot distinguish A from B, however many visits are allowed. A public Specimen feedback bit allows identification on 6 of 32 worlds with three adaptive purchases. A fixed set of three tests permits at most 4.
* There are two kinds of policy tied for the best immediate public score. One can learn which arrangement is installed. The other never does.

This is an exploratory construction derived from a **training** circuit. It was found after the protocol was fixed. The synthetic fixture and repeated-visit problem have no role in fitting or scoring the registered policies. In the registered setting the uncompressed prediction tables are available. Simply inspecting the right table distinguishes A and B. The information restrictions for each result are explicit below.

## Verify the arithmetic

The first four commands need only Python 3.11 or later and the [training archive](../../results/unknown/data/train.jsonl.gz). Run from the source checkout.

~~~sh
python -BS -m tools.unknownfit.witness
python -BS -m tools.unknownfit.feedback
python -BS -m tools.unknownfit.search
python -BS -m tools.unknownfit.synthesis
~~~

The [first checker](witness.py) executes the gates, compares all possible child observations, solves every opening and replays the policy certificates on all underlying worlds. The [second](feedback.py) checks the repeated-visit problem and the complete tree counts. The [third](search.py) reconstructs the exploratory response-table search. The [fourth](synthesis.py) searches for the additional gates and proves their count for the selected target.

The [SystemVerilog testbench](witness.sv) and [standalone C++17 enumerator](feedback_check.cpp) supply another path from gates to the same results. Install Icarus Verilog and a C++17 compiler providing the commands `iverilog`, `vvp` and `c++`. Run the following from the repository root with a fresh output directory.

~~~sh
python -BS -m tools.unknownfit.native work/fixture-check
~~~

The [native checker](native.py) generates the circuit description and runs both compilers. It handles Icarus helper paths that contain spaces and leaves the sources, binaries, column measurements and table of tree counts in the chosen directory. See the [native receipt](native.json) for the input and output fingerprints.

The [fixture generator](verilog.py) also compares its output to the distributed hardware description. The simulation checks all nine distinct probes on all 16 faults. The second implementation consumes its [measured bit vectors](witness-vvp.txt) and enumerates every deterministic tree explicitly. The Python recurrence combines counts at equal sufficient statistics. The implementations agree on [every count](feedback.tsv). These are executable circuit simulations. No physical bench measurement is implied.

## The one-probe change

Take system `train-00890` with its original eight primary inputs and 16 stuck-wire specimens. Number inputs, gates, tests and specimens from zero. Append four logic gates to both copies of the circuit. No new gate feeds an original wire. The original output remains wire 43.

| Added wire | Signal |
|---:|---|
| 44 | XOR of wires 41 and 43 |
| 45 | OR of wires 38 and 44 |
| 46 | XOR of wires 35 and 45 |
| 47 | AND of wires 16 and 46 |

Keep the six common probes and the left probe. The only change is the right setting's probe at test 0.

| Setting and arrangement | Input vector | Wire | Inverted | Response mask |
|---|---:|---:|---|---:|
| Left in both | 105 | 42 | Yes | 45813 |
| Right in A | 82 | 42 | Yes | 55141 |
| Right in B | 35 | 47 | Yes | 54877 |

Bit $i$ of a response mask gives the answer for specimen $i$. Test inputs use the same bit convention. The [exact certificate](witness.json) includes every column and the fourteen integer opening records. The two family definitions returned by `systems()` also pass the repository family check.

~~~python
from probefork.generate import Family
from tools.unknownfit.witness import columns, compile_pair, systems

for item in systems():
    family = Family.from_dict(item)
    family.check()
    actual = [list(p.compile().columns) for p in (family.left, family.right)]
    assert actual == columns(compile_pair(item))
~~~

On the right this change exchanges the full response rows of specimens 3 and 5 and of specimens 4 and 8. Each exchange stays within a two-specimen class of the six common probes. Complete response partitions still agree by name between the two settings of each arrangement.

### How the example was found

In the 1,024 training systems, consider any two-specimen class of the common six tests that the seventh test splits. Swapping the corresponding right rows changes only the seventh test. Enumerate all subsets of such swaps for each training system, including the empty subset. This gives 2,497 response alignments. For fixed source tables, the number of distinct specimens in each branch of the offered test is the only opening statistic that can change under these swaps.

The [raw alignments](alignments.jsonl.gz) record the row swaps, the two specimen counts and the seven forced-opening values for each variant. The [search receipt](search.json) lists 11 unordered pairs of alignments from five sources that agree in all opening statistics yet have disjoint optimal openings. Nine have a gap of 2 successes per 64 worlds and two have a gap of 4. We selected a largest gap involving the original alignment and realized the second column with passive taps. This selection examines many correlated variants. The counts do not estimate how often the effect occurs in an instrument population. Physical realization of the other synthetic alignments is not assumed.

### Why four extra gates?

For this exact target mask, four added gates suffice and three cannot suffice under the following constraints. Choose any **one** eight-bit primary input. Use the original 44 wires and constants zero and one as free sources. Allow any acyclic network of two-input AND, OR and XOR gates, including reuse of intermediate signals, and allow a free output inversion. This is a cost statement for reproducing 54877 on these 16 faults with the original apparatus fixed. It does not optimize over other fixtures, gate libraries or multimeasurement protocols.

Each original wire has a 16-bit mask across the faults. At 236 of the 256 possible inputs, at least two specimens agree on every original wire but require different target bits. The [search certificate](synthesis.json) gives such a witness at every excluded input. No downstream circuit can separate these specimens at that input.

For each of the remaining 20 inputs, enumerate the masks available from zero, one, two and three gates. Discard gates that do not feed the final output. A three-gate circuit can combine two independent first-level gates. Alternatively its second gate uses the first, and the third combines the second with an original signal, the first gate, or itself. These cases exhaust the possibilities. Neither 54877 nor its complement occurs in the resulting sets. A search for a serial four-gate implementation recovers the displayed taps.

The native command also runs a [second testbench](sweep.sv) on 4,096 input and specimen combinations. The [C++ gate checker](gate_check.cpp) treats the [44-bit states](signals.txt.gz) as its only circuit inputs. It extends every feasible partial network by every gate on two available signals up to budget three. A signal duplicating an available wire on all 16 faults can use that wire directly. Both enumerations agree on the [mask counts](gate-counts.tsv). A zero in that file marks an input already ruled out by equal original wire states.

## What the opening features cannot determine

A history consists of purchased tests and their answers. In either setting the two arrangements have the same multiset of full response words. After any history the surviving full words still agree as multisets in the respective settings. Thus all possible continuations have the same numbers of compatible worlds, complete response classes and survivors by setting. This also fixes the split statistics. The masked encoding uses only these quantities and agrees on all $1+14+84+280=379$ histories through depth three, including impossible cells.

For test 0 the distinct-specimen counts remain 9 and 13 on answers zero and one respectively. The two exchanges compensate at depth one. Direct enumeration gives equal records at all fourteen opening children. They differ at 20 of 84 two-purchase records and 60 of 280 three-purchase records. The following counts use the real specimen labels and allow any later contingent strategy.

| Forced test | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, out of 32 | 8 | 6 | 8 | 10 | **12** | 8 | 8 |
| B, out of 32 | 8 | 8 | 10 | 10 | 8 | 10 | **12** |
| Both, one common tree, out of 64 | 14 | 12 | 18 | **20** | **20** | 18 | **20** |

Any policy restricted to the fourteen vectors and legality at its first choice gives the same opening distribution in both arrangements. With equal prior on A and B its expected specimen success is bounded by the largest column sum of the first two rows divided by 64, which is $20/64$. A common decision tree reaches that bound. Randomization cannot improve it. A planner using the two full tables for the installed arrangement can choose test 4 for A and 6 for B and attain $24/64$. The bound applies even if the first policy learns the arrangement before choosing its second test. Attainability here concerns general trees. It does not prove attainability by the particular 720-parameter network.

## A repeated experiment with a hidden installation

Choose A or B once with equal probability and leave it installed. On each visit draw a fresh independent uniform setting and specimen. The controller knows both candidate descriptions. It selects test indices and receives answers and legal action masks. It can also see the masked features. It does not see the installed table, the wiring selection, the hidden pair of labels, unmasked features, or certified names themselves. It can retain all its observations across visits.

A trusted grader knows which arrangement is installed. It forms the survivor set for that arrangement alone, retaining both possible left and right settings. Utility is one if this set identifies a single specimen, zero otherwise. This grading rule lets the controller learn from proof availability even when it cannot yet deduce the name across both installations. The experimenter can report that utility bit or can instead reveal only the Assisted and Joint bits. In the latter case the underlying utility is withheld. This distinction matters. Each visit uses a fresh independent draw, so there is no additional information from two visits that are known to share the same specimen.

### Why two feedback bits can reveal nothing

Given any history, the two settings have the same survivor counts in A and B. Each setting therefore has the same posterior probability under both arrangements. The Assisted flag is one exactly when the actual setting has one survivor. The Joint flag is fixed by the response-word multiset. Even the **joint distribution** of these two bits and every reading is identical under A and B. Conditioning a later choice on these observations preserves equality. Induction over tests and visits implies that the posterior over the two installations stays uniform indefinitely. With only these two reports the most total expected utility in $n$ visits is $5n/16$.

Public Specimen feedback breaks the equivalence. For example, read zero at test 0 and zero at test 6. In A the survivors are left specimen 8 and right specimen 4. In B they are left specimen 8 and right specimen 8. Both settings' individual readers succeed, and both cases have one remaining full response class. The specimen bit is zero for A and one for B.

### Distinguishability and reward

For a deterministic decision tree let $C$ count specimen successes over the 64 equally likely worlds across both installations. Let $D$ count worlds under A whose reading history would have **different specimen bits** under A and B. The corresponding count under B is identical because the histories have identical likelihoods. With the public bit the controller learns the installed arrangement with certainty on that event. Otherwise the posterior remains uniform. Identification without guessing has probability $D/32$.

The following entries are maximum values of $D$ per visit. A fixed set may contain at most the budgeted number of tests. An adaptive strategy selects the next test from the informative options after each answer.

| Budget | Best fixed set | Best adaptive tree | Best adaptive tree with voluntary stopping |
|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 |
| 2 | 2 | 2 | 2 |
| 3 | 4 | 6 | 6 |

At budget three the last two procedures involve 13,512 mandatory-continuation trees and 42,885 trees allowing voluntary stops. Both yield the same two nondominated deterministic $(C,D)$ points, $(20,4)$ and $(18,6)$. The distinction matters even among policies with $C=20$. Eleven mandatory-continuation trees achieve $(20,0)$ and five achieve $(20,4)$. Their immediate utility is identical. Only the latter can identify the installed fixture. The [tree certificates](feedback.json) include an example of each and one attaining $(18,6)$. A node is an array of the test, the zero subtree and the one subtree. A null node stops.

For an independent check of the frontier, give each terminal record its two contributions $(C,D)$. At a split add the values of the two children. For every choice of root test and each combination of child trees, multiply child multiplicities and sum counts for equal results. Include immediate stopping where allowed. The C++ checker instead materializes one result for every tree. It also checks fixed sets by grouping complete words on each subset of at most three columns.

### Exact cumulative value

Once the installation is known, either fixture permits $12/32$ expected utility per visit. Let $L_n$ be the expected loss over $n$ visits relative to knowing the installation, multiplied by 64, starting from the uniform prior. Then $L_0=0$ and

$$
L_n=\min_{(C,D)}\left\{24-C + (1-D/32)L_{n-1}\right\}.
$$

The first term is immediate loss. Only a nonrevealing visit leaves any future loss. Random mixtures cannot beat the best deterministic tree in this expression. The two frontier choices give $4+7L_{n-1}/8$ and $6+13L_{n-1}/16$. The first is smaller whenever $L_{n-1}<32$, and it keeps the result below 32. Induction gives

$$
L_n=32\bigl(1-(7/8)^n\bigr),\qquad
V_n=\frac{3n}{8}-\frac{1-(7/8)^n}{2}.
$$

Thus an optimal finite-horizon controller with public feedback uses a $(20,4)$ tree while uncertain, then uses the best known-fixture tree. Maximizing one-visit information alone would instead select $(18,6)$. The loss from initial ignorance stays below half a success in expectation for all finite horizons with public feedback. With only the auxiliary bits the loss is $n/16$. These are exact values for this two-fixture experiment. No policy fitting or asymptotic statistical estimate enters the calculation.
