# Can the detector itself misdiagnose another fault?

This adversarial analysis was specified **after** inspecting the [guard](GUARD.md) and [two-pin readout](READOUT.md) results. The three-trigger example on the exact adder motivated it. We already knew which pins had been selected and the number of distinct sensor stimuli. This note precedes scoring guarded policies on unsampled nominal faults. It adds a distinct stress test, leaving all earlier comparisons intact.

## Substitute an observationally identical check

Fix a menu with a detector. Let $z$ be the specified healthy alternative implementation and $I$ the 16 declared nominal functions. Compare two instruments only at the detector slot.

1. The original, single-pin detector was calibrated on $I$ and $z$. Normalize its bit by XOR with its constant nominal prediction. It returns one on $z$.
2. The two-pin detector checks equality of the two least-significant output bits to the rival's missing pattern, using the diagnostic stimulus already fixed in the [full-library readout study](READOUT.md). It returns one on $z$ and zero throughout the complete nominal fault model. To preserve the original raw polarity, XOR its output with the original detector's nominal prediction.

The ordinary seven tests, guarded controller, sample, budgets and declared 17-row proof model are unchanged. The two instruments give **identical observations on all 17 rows**. Their bit budgets agree. Implementing a two-pin comparison requires a more capable tester than reading one pin. We make no equivalence claim about physical cost.

## Switch the actual implementation

Let $U$ contain all externally distinguishable healthy or single-stuck responses of the declared module over the complete input cube. Run the guarded policy on every function in $U\setminus I$, each weighted equally **within that menu**. The physical implementation is now the original module with an omitted fault. The controller still reasons with $I\cup\{z\}$. A declaration of $z$ is a false attribution to the alternate implementation.

Because every original action splits the nominal survivors, a guard can certify $z$ only after taking the extra measurement. For an omitted fault to reach that measurement, it must agree with $z$ on all tests bought along $z$'s ordinary prefix. The fault is then falsely attributed to $z$ precisely when it also triggers the detector. Count events by this criterion and replay the decision separately. Verify the actual sensor bits on all named stuck cases with Icarus.

Report the fraction that would trigger if the detector were always queried, the fraction reaching the detector, the unconditional fraction falsely attributed to $z$, and the fraction of menu-policy cases with at least one such counterexample. Report the same primary policy and classical references as for the guard. Weight designs equally, retain budgets and both matching arms as before and use whole training seeds for intervals. Do not infer physical failure frequencies or support for unspecified faults.

The full-library detector can prevent this one false declaration even when a different nominal label remains unsupported. It cannot identify the true omitted signal on its own.
