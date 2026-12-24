# Transfer across a single reference change with MaskablePPO

This is a reproducible Gymnasium integration example. It asks what happens when deployable policies trained only on instrument A see B for the first time. The sample covers **one** constructed optical pair, two devices per trial and a shared deadline of nine purchases. See [the exact benchmark](../docs/shared-budget.md) for what the two instruments match. This example is separate from the [transfer study](../experiments/PROTOCOL.md).

## Local evaluation design

Use [the trainer](pooled_ppo.py) with seeds 37, 61 and 83, a single final checkpoint at 4,096 environment transitions and no validation selection. For each seed, fit one model with free switching and another required to finish device I first. Each setting trains and evaluates with the same scheduling rule. Masks allow informative tests of the eligible devices and an explicit early report. The exact reader gives one for two conclusive records, zero if either remains unresolved. Any illegal move stops the run as a failed check.

Both settings use an MLP with two 64-unit layers, CPU MaskablePPO, 128 transitions per rollout, minibatches of 64, four epochs and unit discount. Each new episode draws two independent, uniform hidden cases. Episodes can have different lengths. The two settings have equal transition counts and different action constraints. They need not see identical training cases.

Score every ordered hidden pair in each instrument, including repeats, at initialization and at the restored final checkpoint. Evaluate deterministic masked actions on the full 576-case batch. Record a greedy maximum-entropy policy and the exact optimum for each scheduling condition. The greedy policy resolves ties in device then test order. No one receives the hidden pair before acting. Use all seeds, including failures. Report counts on these particular systems. They cannot support a claim about a population of instruments.

Before the six fits, a 128-step pilot with seed 293 caught an error in the new example's checkpoint round trip. It saved already cleared parameters. The run is excluded. The repaired code writes a copy of the live parameters before clearing the model, reloads them and checks exact tensor equality. It rejects the zeroed pilot file. Fresh pilot runs in both modes passed policy re-execution and independent evidence replay. No pilot output enters the example results.

## Train and replay

Install `.[sb3]` from the repository root. Use a new output directory.

~~~sh
python -m examples.pooled_ppo work/paired-devices --seed 37
python -m examples.pooled_ppo work/ordered-devices --seed 37 --serial
python -m examples.pooled_ppo work/paired-devices --check
python -m tools.check_pooled_ppo work/paired-devices work/ordered-devices
~~~

The directory contains the initial and trained policy arrays, training stream, six evaluation archives and summary. The training stream columns are the operation, bit or −1 on submission, reward and termination flag. An unfinished episode at the transition limit is kept. In the evaluation archives row `24*i+j` has hidden indices `i,j`. The operation is `6*device+test` or 12 for early submission, with −1 padding. No Python objects or optimizer states are serialized.

`--check` uses the saved configuration and repeats deployment from the policy tensors without retraining. The [additional checker](../tools/check_pooled_ppo.py) needs only NumPy. It reads the published masks directly, checks each training observation for consistency, recalculates every reported score, and rejects divergent actions at identical deployment inputs. A consistent training log alone cannot establish the original random draws or optimizer updates.

## Measured results

All six runs completed. The [arrays and evidence](../results/pooled-ppo) retain every sampled training transition and every deterministic evaluation. The initial and trained columns count cases out of 576. The last column counts pairs on which the two trained deployments had different success indicators, irrespective of direction.

| Schedule | Seed | Initial A | Initial B | Trained A | Trained B | Different outcome |
|---|---:|---:|---:|---:|---:|---:|
| Finish I first | 37 | 104 | 85 | 224 | 224 | 0 |
| Finish I first | 61 | 103 | 117 | 202 | 202 | 0 |
| Finish I first | 83 | 9 | 13 | 227 | 227 | 0 |
| Allow switches | 37 | 140 | 71 | 224 | 224 | 0 |
| Allow switches | 61 | 131 | 94 | 242 | 242 | 12 |
| Allow switches | 83 | 15 | 10 | 240 | 240 | 0 |

Every final model improved on its own initialization. All fell short of greedy entropy, which solved 300 cases in either arm and either schedule. The exact serial limits are 364 on A and 360 on B. With switching they rise to 390 and 384. Every trained run used detector 5 on at least one device on every pair. Changing its reference changed the purchase sequence on 48 of the 576 pairs in the switching run at seed 61. Six earlier successes disappeared and six appeared. The other five runs issued the same purchase sequences across instruments.

The seed-83 serial run was interrupted during initial evaluation. The rerun reproduced its saved initial policy arrays and the initial A deployment exactly. The incomplete directory was excluded. Each final checkpoint passed the saved-policy replay and a separate calculation of the realized certificates.

To check the table, run the following from the source checkout.

~~~sh
python -m tools.check_pooled_ppo results/pooled-ppo/*-*
python -m examples.pooled_ppo results/pooled-ppo/switching-61 --check
~~~

~~~python
from pathlib import Path
import numpy as np

folder = Path("results/pooled-ppo/switching-61")
with np.load(folder/"A-trained.npz") as a, np.load(folder/"B-trained.npz") as b:
    print(int((a["actions"] != b["actions"]).any(axis=1).sum()))
    print(int((a["success"] & ~b["success"]).sum()))
    print(int((b["success"] & ~a["success"]).sum()))
~~~
