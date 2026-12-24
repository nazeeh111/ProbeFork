# Checking the environment through its public interfaces

The saved PPO experiments are small integration tests. [One](../../examples/maskable_ppo.py) chooses tests and reports a verdict. [The other](../../examples/POOLED.md) allocates a deadline across two devices. This directory verifies the trajectory format, the public Gymnasium interface, the one-error extension and adversarial inputs. Run from a complete checkout with the training and PPO dependencies described in the [reproduction guide](../../docs/reproduce.md).

~~~sh
python -B -m tools.gymcheck work/gym-replay
python -B -m tools.gymcheck work/gym-fresh --refit
~~~

Use a new directory on each run. The first command replays the released controllers. The second also refits all seven PPO runs. Both execute the checks with assertions enabled. [The archive comparison](evidence/archive-comparison.json) covers 54 numerical files and seven JSON files. The recorded refit reproduced all 61 byte for byte. On a different host the comparison requires equal numerical content, even if compression changes.

## What was exercised

| Entry point | Evidence |
|---|---|
| [Recover pair counts, training inputs and legal moves](records.py) | [All six pooled fits](evidence/records.json), including the distinction between complete and unfinished episodes |
| [Replay pooled trajectories in Gym](native_classes.py) | [20,736 deployment traces](evidence/native-classes.json) reduced to 8,141 distinct traces within their schedule and arm, requiring 70,091 steps |
| [Test pooled claims and allocations](pooled_api.py) | [Legal early reports and rejection cases](evidence/pooled_api.json), including repeats, forbidden switches and unsupported answers |
| [Exercise ordinary and one-error reports](probes.py) | [33,075 rejected report attempts](evidence/probes.json) across two fixtures and two error models, plus protocol and Gym checks |
| [Execute the one-error wrapper](one_error_gym.py) | [96 worlds](evidence/one-error-gym.json), with every lucky identification at reset rejected |
| [Repeat the original failure cases](recheck.py) | Invalid histories, exhausted iterators, and bad batches supplied to the deployment helper |

## Defects found and corrected

* A negative action from a batched policy could index the last mask entry in NumPy. A malformed evaluator could thereby read a detector even when serial allocation prohibited the purchase. The batch helper now checks the type, range, shape and legal mask before indexing. It also rejects inconsistent decisions for identical observations when a deterministic evaluator is expected. Native Gym and the separate replay rejected the invalid trace. No archived policy used this path.
* Offline proof helpers accepted some mappings, sets and byte strings as pairs of readings. These inputs are now rejected, even when iteration would produce integers in range.
* Passing a one-shot history iterator could change a one-error calculation on the second traversal. The implementation now uses the same history for both.

[Regression tests for histories](../../tests/test_history_inputs.py) and [batched actions](../../tests/test_batch_policy.py) keep these failures reproducible. The protocol controls what a policy sees over a stream. Untrusted agents still require process isolation by the evaluator.
