# Does the partner actually reduce gradient variance?

This is a mechanism check designed after seeing the selection and census results. The paired return has conditional mean-zero contribution to the score gradient. That fact says nothing about the sign of the variance change and does not make the partner equivalent to an optimal baseline. Test the proposed mechanism on the actual trainable parameters.

## Target

Freeze each of the twelve initial numerical models and each final paired and conventional numerical model. Use the original matched training pool and compare gradients of all three estimators **on the same stochastic trajectories at the same weights**. This counterfactual differs from comparing the training histories, which also change the parameters. The target is the trace of the covariance of the whole pre-clipping, pre-Adam minibatch gradient, including the existing local entropy term. A grid learned from scratch, alternate features, text, report policies and the later curriculum are outside this analysis.

At initialization use the actual starting baseline of 0.5. For a final checkpoint estimate each budget's mean stochastic return from 16 independent calibration batches of 48 pairs. Hold that baseline fixed for every gradient in the comparison. This estimates a stabilized baseline for that frozen policy. It cannot reconstruct the historical moving average. Use the same independent schedules for every policy and optimization seed, one per horizon. Generate each horizon separately with the original schedule function, using stream seeds 67001000 + budget for calibration and 67002000 + budget for measurement. No gradient step is applied.

At each of the two horizons draw 128 independent minibatches of the original size. Group consecutive minibatches in twos. For minibatch gradient `G` under the conventional estimator and partner-only term `W`, define `G(α)=G−αW`. Compute ordinary, paired and shuffled gradients, using the same partner indices and nonzero cyclic shift procedure as during training. For each pair of independent minibatches keep

- `A = ||ΔG||² / 2`
- `B = ΔG · ΔW / 2`
- `C = ||ΔW||² / 2`

Their combination `A−2αB+α²C` is an unbiased estimate of the variance trace. Use the full vector, omitting no trainable parameters. Check the reconstructed coefficient-0.5 gradients against direct differentiation on the first minibatch in each condition. Report uncentered partner products after subtracting the same scalar baseline and clipping frequencies as diagnostics. Record enough information to check the identities and regenerate the draws.

## Comparison

For each family, average `A,B,C` over seed and batch pairs within horizon, and equally over horizons for an overall estimate. Divide by mean `A` to report percentage change in the variance trace at α = 0.5. Also show the empirical minimizing coefficient `B/C` without constraining its sign. This is a fit to the variance sample and will not be used to select a training hyperparameter. Compare the true partner, shuffled partner and coefficient zero. Use descriptive percentile intervals from 10,000 draws resampling seed and batch-pair axes independently. Keep the same seed draw for both budgets and draw batch-pair counts independently in each budget, using analysis seed 67003000. Hold the training library and baseline pilots fixed. This check cannot establish whether a variance change helps optimization, how the gradient behaved in intermediate training or how the update covariance changes after clipping and Adam.
