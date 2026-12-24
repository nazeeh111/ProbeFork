# Asking a language model about one probe

This [post-protocol experiment](../experiments/PROTOCOL.md) scores each informative action separately. It uses [two frozen causal language models](../experiments/text_policy.py) and trains a rank-eight adapter on only the last feed-forward down projection. The action logit is the model's next-token logit for ` Yes` minus its logit for ` No`. Both answer strings include the leading space. This difference equals the log ratio of their full-vocabulary probabilities. A softmax across legal actions determines the sampling distribution. There is no separate classifier, learned scaling, interpolation or numerical skip connection.

## What the model reads

The basic version has exactly 256 possible prompts. Here is one complete prompt.

```text
Will this binary probe help identify a single class before the budget runs out? Answer Yes or No.
Probes left including this one: 3
Remaining classes by outcome: 4 or 12
Answer:
```

The prompt ends at the final colon. It has no trailing space, newline, chat template, BOS or EOS. The budget includes the proposed probe. Each count is the number of distinct full response signatures consistent with that outcome among the current survivors. Sorted counts remove outcome polarity. Counts are positive integers with sum at most 16, and the horizon is between 1 and 4. The lookup covers every such triple, including combinations never seen in training.

The [native interpreter](../experiments/kernels.cpp) computes both branches from the public menu. The policy gets no hidden row, candidate identity, future observation, answer key, paired relationship, task domain or optimal probe label. It sees compact summaries in text. It does not read circuit diagrams or optical equations, generate a plan, maintain a history or certify a result. The interpreter performs elimination and checks the stopping condition. Equal prompts always have equal scores. In particular, the basic policy cannot distinguish matched first-step menus. Its use of a language model alone establishes no benefit from pretraining.

## Adding one higher-order count

The `--rich` version inserts one line immediately before the budget. For example, the line below represents three or more redundant follow-up cuts.

```text
Redundant informative follow-ups summed across outcomes (capped at three): 3
```

Within each possible branch, discard tests that would have a constant response. Count the remaining tests and subtract the number of distinct unordered bipartitions they induce on that branch. Two tests with opposite output polarities induce the same cut. Add the two excess counts and clip the sum at three. This yields four categories and 1,024 possible prompts. No branch is chosen using the true outcome. Counting distinct cuts can involve the joint responses of the current test and two possible follow-ups. A flag for guaranteed resolution in one more binary test would be determined already by whether a branch contains at most two signatures.

This choice was exploratory. We inspected feature variation on the pilot and the paired circuit training and validation data. The binary indicator of any redundancy changed at least one first-step prompt between arms on 547 of 1,536 training systems and 38 of 128 validation systems. Using the four categories raised those counts to 1,049 and 83. Of 10,752 corresponding actions in training, the unclipped count changed 1,777 and the clipped count changed 1,693. These observations show when the input can differ. They do not imply that the selected actions differ or improve. We did not use action values or rewards to choose the threshold.

In [native inputs](../experiments/native.py), zero-based columns 2 and 3 encode branch signature counts divided by 16. Column 32 encodes the remaining budget divided by 8. For `--rich`, columns 18 and 19 encode the informative-test counts divided by menu width, columns 20 and 21 encode distinct-cut counts with the same scaling, and column 33 encodes width divided by 25. The model receives only the resulting prompt. Both variants treat an interpreter-supplied terminal padding row as a single dummy action with zero log probability.

## Checkpoints and numerical path

Both GGUF files identify their license as Apache-2.0. Use licensed local copies. The builder verifies the entire file by SHA-256 before loading any tensor.

| Key | Checkpoint | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `smol` | [SmolLM2-135M-Instruct Q4_1](smol.md#get-the-exact-model) | 98,362,432 | `b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53` |
| `qwen` | [Qwen3-0.6B Q4_K_M](https://github.com/nazeeh111/Reflow/blob/55a51542f4322389948d91d565a8b9888f413af9/docs/native-arm.md#conditions-and-limitations) | 522,640,096 | `7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa` |

| Model | Blocks | Query / KV heads | Head width | RoPE base | RMS epsilon | Yes / No IDs | Trainable weights |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 | 30 | 9 / 3 | 64 | 100,000 | 1e-5 | 9230 / 2838 | 16,896 |
| Qwen3 | 28 | 16 / 8 | 128 | 1,000,000 | 1e-6 | 7414 / 2308 | 32,768 |

Both use float32 arithmetic on dequantized weights. SmolLM2 uses adjacent rotary pairs and the shared token embedding for the output. Qwen3 normalizes each query and key head, rotates half-width pairs and uses its separate output tensor. The code evaluates every transformer block. It shares identical causal prefixes, right pads attention paths, and retains only real token positions.

| Model | Prompt version | Prompts | Tokens | Distinct prefixes | Frozen tensor bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2 | Basic | 256 | 11,604 | 1,205 | 2,169,600 |
| SmolLM2 | With redundancy | 1,024 | 64,848 | 4,781 | 8,657,664 |
| Qwen3 | Basic | 256 | 11,092 | 1,200 | 4,206,592 |
| Qwen3 | With redundancy | 1,024 | 62,800 | 4,764 | 16,789,504 |

For each prompt the bank stores the final token's gated feed-forward activation `z` and residual `h` after the frozen down projection. It also stores the final RMSNorm weight and the two fixed output rows. The adapted residual is `h + B(Az)`. This is equivalent to adding `B @ A` to the final down projection since all downstream operations act independently at each token. Training initializes B to zero, recomputes the final RMSNorm and both answer logits, and backpropagates only into A and B. Adapting an earlier projection would invalidate the cache. After training a fixed policy can be tabulated. The finite grid and the deterministic interpreter substantially restrict what this experiment can establish.

The table counts only the four frozen tensors. Building them entails 106,168,320 dense projection multiply–accumulates per distinct prefix on SmolLM2 and 440,401,920 on Qwen3. These counts include the attention projections and three feed-forward matrices across all blocks. They exclude attention products, normalization, nonlinearities and data movement. Each subsequent forward call evaluates just the distinct prompt rows in the batch, including a placeholder for any padding. The two low-rank projections and two answer logits take 18,048 and 34,816 multiply–accumulates per row respectively. Counting training and inference also requires the public feature extraction and, for training, backpropagation and the optimizer.

## Reproduce locally

Use the repository's `train` and `test` dependencies and [gguf-py at aa16847](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98/gguf-py). The development environment used Python 3.12.13, NumPy 2.5.5 and PyTorch 2.15.0 on an Apple arm64 CPU. Set `PROBEFORK_SMOL_GGUF` and `PROBEFORK_QWEN_GGUF` to the local model files above. Run from the repository root with new output names. The builder refuses to replace an existing bank.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PROBEFORK_TEXT_BANKS="$PWD/work/text-policy"
python -m experiments.native
python -m experiments.text_policy smol "$PROBEFORK_SMOL_GGUF" "$PROBEFORK_TEXT_BANKS/smol.npz"
python -m experiments.text_policy qwen "$PROBEFORK_QWEN_GGUF" "$PROBEFORK_TEXT_BANKS/qwen.npz"
python -m experiments.text_policy smol "$PROBEFORK_SMOL_GGUF" "$PROBEFORK_TEXT_BANKS/smol-rich.npz" --rich
python -m experiments.text_policy qwen "$PROBEFORK_QWEN_GGUF" "$PROBEFORK_TEXT_BANKS/qwen-rich.npz" --rich
```

Each file records the checkpoint SHA-256, ordered contexts, hashes of prompt text and token IDs, answer token IDs and four frozen float32 tensors. The [training driver](../experiments/text_train.py) records the bank file digest. Preserve the bank with its adapter. The model's state dictionary contains only `lora_a.weight` and `lora_b.weight`. Check the digest when restoring, since the two input variants have identical parameter shapes.

The local builds used a single CPU thread. These times cover hashing the input, encoding the prompts, writing the bank and reopening it. They exclude Python startup and training. Other processes competed for the host, so elapsed times give little information about relative model speed. Different numerical backends may change the bank hashes.

| Bank | CPU seconds | Elapsed seconds | Local file SHA-256 |
| --- | ---: | ---: | --- |
| `smol.npz` | 6.67 | 90.69 | `2eec4ebe6afb57762c61fc62c8589c9e022603652f1fb1f3de451dc6028fbc82` |
| `smol-rich.npz` | 19.88 | 308.16 | `a24efaf927be28700eae8cd3dccc6f44baac548c2af6e35b2b00245f2bafb3ed` |
| `qwen.npz` | 24.18 | 395.07 | `0baded748b2e2e4f852e8511e355681a8ac89be903743172b14703bade9b2da2` |
| `qwen-rich.npz` | 79.24 | 1,782.74 | `ee770d751a1c8d971808cdcb9aed09b87687e90c949a7549f1e9761871af3b8f` |

```python
import torch
from experiments.native import inputs
from experiments.text_policy import agent, prompt
from probefork.generate import generate

torch.set_num_threads(1)
policy = agent("results/models/text/qwen-rich.npz", seed=101)
panel = generate(9, n=16, m=6).left.compile()
x, legal = inputs(16, [panel.columns], 3)
scores = policy(torch.from_numpy(x), torch.from_numpy(legal))
print(scores, scores.softmax(-1))
key = (3, 4, 12, 3)
print(prompt(key), policy.answer_logits()[policy.contexts.index(key)])
```

To reproduce the input variation counts from the [training cohorts](../experiments/train.json), compare aligned action slots before the first measurement.

```python
from experiments.native import inputs
from experiments.train import read_pairs

for cohort in ("matched", "validation"):
    n, pairs = read_pairs(f"results/datasets/{cohort}.jsonl.gz")
    m = pairs.shape[-1]
    x, mask = inputs(n, pairs.reshape(-1, m), 3)
    assert mask.all()
    d = ((x[..., 18:20] - x[..., 20:22]) * m).round().sum(-1)
    d = d.reshape(pairs.shape)
    for cap in (1, 3, None):
        counted = d if cap is None else d.clip(max=cap)
        changed = counted[:, 0] != counted[:, 1]
        print(cohort, cap, changed.any(axis=1).sum(), changed.sum())
```

## Independent checks

The [tests](../tests/test_text_policy.py) exercise cached token paths, dense rank-eight updates, gradients, adapter reload, polarity and action permutation, padding and masking. They also reconstruct counts directly from public signatures and unordered branch partitions. For the independent replay use a C++17 compiler and the CPU shared libraries and headers from the [same llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98). The local build used Accelerate, disabled CPU repacking and disabled GPU backends. Set `PROBEFORK_LLAMA_SRC` to the source root and `PROBEFORK_LLAMA_LIB` to the directory holding `libllama` and its shared dependencies. The replay requires temporary space for one float32 model, roughly 3 GB for the larger file.

```sh
python -m pytest -q -s tests/test_text_policy.py
```

The replay is optional. It calls `llama_tokenize` with automatic special tokens and special-token parsing disabled on every prompt and on both prompt-plus-answer strings. It checks that each answer appends exactly one token. For eight contexts per bank it clears the KV cache, runs the complete prompt through llama.cpp, and reads both entries in the full vocabulary output. It repeats the check with the trained adapter exported to GGUF with rank and alpha both eight. A separate test explicitly forms the matrix `B @ A` and recomputes the adapted logits on every prompt.

By default the replay trains for two diagnostic REINFORCE steps on generated circuit pairs using the native experiment kernels. Those checks contribute no study results. To check full runs instead, set `PROBEFORK_TEXT_WEIGHTS` to the directory holding the first paired seed's `.safetensors` files and matching `.jsonl` logs. The test checks seed 101, 384 completed steps and both the bank and adapter digests before loading each checkpoint.

### What matched

The 1,280 literal prompts matched both native tokenizers alone and with each answer appended, for 7,680 tokenizations. The reference used llama.cpp's own unpacker to expand the pinned quantized weights to float32. Before each logit comparison it cleared the key and value cache and decoded the full prompt with causal attention and float32 cache storage. Its adapter loader confirmed `blk.29.ffn_down.weight` for SmolLM2 and `blk.27.ffn_down.weight` for Qwen3.

The first three error columns below give maximum absolute differences from the full llama.cpp replay over eight prompts per bank. The margin is the Yes logit minus the No logit. The last column compares the two-factor update with the explicitly formed update matrix over **all** prompts. The trained rows use the final paired checkpoint at seed 101. These are numerical checks of the scoring paths.

| Bank | Frozen answer logits | Trained answer logits | Trained margin | Trained logits with explicit update matrix |
| --- | ---: | ---: | ---: | ---: |
| `smol` | 0.0000248 | 0.000225 | 0.000405 | 0.0000391 |
| `smol-rich` | 0.0000229 | 0.000443 | 0.000763 | 0.0000453 |
| `qwen` | 0.0000458 | 0.001062 | 0.001909 | 0.0000286 |
| `qwen-rich` | 0.0000553 | 0.000770 | 0.001262 | 0.0000620 |

For example, these are the cached next-token logits with a budget of three and possible class counts of four and twelve. The extended prompts specify one redundant follow-up. Action probabilities additionally depend on the scores of the other legal probes.

| Bank | Frozen Yes | Frozen No | Trained Yes | Trained No |
| --- | ---: | ---: | ---: | ---: |
| `smol` | 14.8485 | 16.5470 | 12.8444 | 12.7745 |
| `smol-rich` | 16.6121 | 17.4827 | 23.4024 | 9.3869 |
| `qwen` | 21.0061 | 19.0724 | 28.2374 | 11.0757 |
| `qwen-rich` | 20.0962 | 17.9409 | −0.3430 | 33.3995 |

**The numerical path matters.** A separate check ran the original quantized GGUFs directly in llama.cpp on the eight basic prompts without adapters. The maximum absolute answer-logit differences from the float32 bank were 0.156 on SmolLM2 and 0.146 on Qwen3. This study uses the float32 scoring path. Running the adapter with native quantized multiplication can change scores and potentially action order.
