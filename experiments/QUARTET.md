# Pairing at fixed task exposure

This mechanism study was designed after fitting the main policies and finding the four-setting counterexample. The counterexample was selected for its gradient behavior under a deliberately constructed binary policy. The first panels of the [separate training-library experiment](VARIANCE.md) had already run. The study below was written before measuring the neural policies on the quartet. The example is an algebraic stress test. It does not constitute a new random sample of circuits.

## Question

Could a partner permutation change minibatch gradient variance without changing the training examples, queries, rewards, or even the law of a pair of returns? The four-setting construction answers this affirmatively for the binary policy. For the actual numerical networks, ask how much the pairing matters and whether its effect also changes sign.

## Fixed experiment

Use the order-two quartet, 16 rows and all five readings, at budget three. Each conceptual minibatch consists of all four settings with a common uniform hidden row. Conditional on the row, stochastic actions are independent within and across settings given each history. Only informative actions are legal. The neural policy sees the usual 34 features, without a setting label. Its unmodified weights come from each main numerical initialization and the corresponding final paired and conventional runs across all twelve seeds. There are no optimization steps here.

For each policy enumerate every possible action path and hidden row on this quartet. Use the original float32 features, weights and buffers promoted to float64 for the calculation. A shared scorer in this arithmetic is invariant to row permutations, test permutations and bit polarity. Verify the permutation of every legal conditional input. Use the common expected certification probability as a deterministic scalar baseline for that policy. The target is the trace of the pre-clipping gradient covariance including the local entropy term and all 28,033 trainable parameters. Use the exact same four-episode experiment for coefficient zero, all three reciprocal pairings and all six four-cycles at coefficient 1/2. Use conditional moments to sum over the Cartesian product of independent actions. Cross-check selected terms by direct path differentiation and an independent computation. This is finite enumeration with numerical differentiation via automatic differentiation, subject to floating-point error.

## Report

Report the proportional change in the trace for each policy, each of the three reciprocal assignments (bitwise XOR with 1, 2, 3) and the four-cycles. Both XOR 2 and XOR 3 match tasks with disjoint optimal first tests. Check that each four-cycle and its reverse have equal variance by the symmetry that sends each ordered edge to its reversal. Four-cycles with different omitted matchings can have different linear and diagonal terms. Summarize the range of effects and the number of sign reversals between the two disjoint assignments across all twelve seeds. Show the joint return moment separately. Leave the scalar witness, neural census and random minibatch study separate. There are no draws of apparatuses here, and no claim of statistical significance or transport to a new training pool.

**Pre-evaluation amendment.** Before any neural evaluation, we corrected the cycle symmetry in the first local draft. All six cycles have the same variance in the scalar example. The four tasks form a transitive group, but its three edge types can have different conditional moments for a neural policy. The estimands and nine assignments are unchanged.
