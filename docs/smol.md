# SmolLM2 as a numerical action encoder

The optional [PyTorch policy](../experiments/smol.py) adapts the last feed-forward layer of **SmolLM2-135M-Instruct**. It uses the model to embed numbers. The action scorer sees normalized probe statistics through those embeddings. Only a shared neural scorer combines the statistics for a particular action.

This restricted input is useful for asking whether pretrained numerical representations help experiment selection. It cannot test whether a language model can read a circuit description, interpret a lab notebook, construct an ambiguity proof or reason in natural language. Report any use of a deterministic interpreter separately.

**At inference, the learned codes fit in a 17 × 4 lookup table.** Pretraining and low-rank adaptation determine those 68 numbers. The network processes no episode-specific text. A transfer result on this track concerns the optimization of a shared numerical representation and the supplied features. It provides no evidence that the transformer discovered a physical law.

## Get the exact model

The [original model](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) is by Hugging Face. The [plugin's provenance note](https://github.com/simonw/llm-smollm2/blob/afed0963b3a8bcca17c83f451a161eb2edbc59fe/README.md) links to [QuantFactory's Q4_1 conversion](https://huggingface.co/QuantFactory/SmolLM2-135M-Instruct-GGUF/blob/ab810cf68114990406fdf996510dd3d3c6adbdf5/SmolLM2-135M-Instruct.Q4_1.gguf). We used the file packaged in that plugin's source tree. Its metadata identifies the license as Apache-2.0. The policy reads the file locally and makes no inference requests.

Use an existing copy or download the pinned 98,362,432-byte file once. Set `PROBEFORK_SMOL_GGUF` to its path. The loader verifies the following SHA-256 digest before parsing it.

```text
b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53
```

```sh
mkdir -p work
export PROBEFORK_SMOL_GGUF="$PWD/work/SmolLM2-135M-Instruct.Q4_1.gguf"
curl --fail --location --output "$PROBEFORK_SMOL_GGUF" \
  https://raw.githubusercontent.com/simonw/llm-smollm2/afed0963b3a8bcca17c83f451a161eb2edbc59fe/llm_smollm2/SmolLM2-135M-Instruct.Q4_1.gguf
```

Use a Python 3.12 environment with NumPy, PyTorch, pytest and `gguf`. The dense reference test additionally needs `transformers==4.44.2`. The development run used [gguf-py at aa16847](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98/gguf-py).

```sh
python -m pip install numpy torch pytest gguf 'transformers==4.44.2'
OMP_NUM_THREADS=1 python -m pytest -q -s tests/test_smol.py
```

Without the environment variable, the checkpoint tests skip. The other tests exercise the random control, gradients, mask behavior, permutation symmetry, checkpoint reload and the absence of a direct feature bypass.

## Plug into training

Run from the repository root. This example uses the native experiment features. Build them once with `python -m experiments.native`. Cache the returned `Bank` outside all optimizer loops. A policy state dict includes the frozen tensors, so an existing run can be evaluated offline without rebuilding them.

```python
import os

import torch
from experiments.native import FEATURES, inputs
from experiments.smol import SmolPolicy, build_bank, random_bank
from probefork.core import Episode
from probefork.generate import generate

torch.set_num_threads(1)
bank = build_bank(os.environ["PROBEFORK_SMOL_GGUF"])
control = random_bank(seed=37, like=bank)
torch.manual_seed(12)
policy = SmolPolicy(n_features=FEATURES, bank=bank)
torch.manual_seed(12)
baseline = SmolPolicy(n_features=FEATURES, bank=control)

# x has shape [batch, actions, features]. The legal-action mask is boolean.
panel = generate(2026, domain="circuit").left
obs = Episode(panel, row=0, budget=3).measure(0)
x, legal = inputs(obs.table.n, [obs.table.columns], obs.remaining, [obs.live])
x, legal = torch.from_numpy(x), torch.from_numpy(legal)
actions = torch.distributions.Categorical(logits=policy(x, legal))
assert not legal[0, 0] and (actions.probs[~legal] == 0).all()
assert torch.allclose(actions.probs.sum(dim=1), torch.ones(1))
```

Pass finite values in [0, 1], including at padded entries, and at least one legal action per state. Stop terminal episodes before calling the policy. For an equally sized ablation, initialize both policies with the same seed, use the same action features and training schedule, and replace only the bank. The control draws independent Gaussian gate and residual tensors and uses a constant norm weight. Each tensor matches one aggregate RMS scale of the pretrained bank. The random generator is local to the control. It leaves the policy initialization stream unchanged and discards the pretrained mapping between numbers and hidden states. This is a control for the cached representation. It does not evaluate a full, randomly initialized transformer.

## What is cached and what learns

1. Run the 17 strings `"Value: 0.0000\n"` through `"Value: 1.0000\n"`, in increments of 1/16. These are literal value prompts with a trailing newline and no chat template or special tokens. Their 170 token IDs were checked against the checkpoint's native tokenizer. The forward pass uses float32 arithmetic on dequantized weights, 30 causal blocks, nine query heads, three key/value heads and rotary position embeddings.
2. Keep the last token's feed-forward intermediate $z_i$ and residual $h_i$ after the final frozen down projection, plus the final normalization weights. For a rank-$r$ adapter, the current representation is $u_i = \operatorname{RMSNorm}(h_i + B A z_i)$. Here $A$ has shape $r \times 1536$ and $B$ has shape $576 \times r$. Initialize $B$ to zero. The cached calculation is exact for this update because nothing downstream mixes token positions. Changing an earlier layer would invalidate the cache.
3. Learn a four-channel projection of each $u_i$. Center and scale each channel over the fixed grid. Interpolate adjacent projected codes for each scalar feature, concatenate them and apply the same two-layer SiLU scorer to every candidate. The model never receives raw feature values alongside the codes. If every grid row is identical, all legal action logits coincide. Interpolation supplies a continuity bias shared with the random control.

At rank 8 and hidden width 64, 34 input features give **28,033 trainable parameters**, including 16,896 LoRA parameters. The frozen cache holds 36,480 float32 elements. The initial dense projections require 18,048,614,400 multiply–accumulates, plus up to 58,752,000 for dense attention products. For a batch with $N$ action slots and $F$ input features, the default forward pass uses $326400 + 64N(4F+1)$ dense multiply–accumulates. This excludes interpolation, normalization, nonlinearities, masking, feature computation and backward passes. Report initial encoding separately from subsequent training and inference.

## Numerical validation

The [offline reference test](../tests/test_smol.py) reads the raw quantized blocks, unpacks them independently of `gguf.dequantize`, rearranges the query and key rows to Hugging Face's rotary layout and executes the corresponding Transformers Llama layers using eager attention. It checks all 17 fixed prompts before and after explicitly adding a nonzero $BA$ to the dense final projection.

A development comparison over **all 17 rows** gave relative Frobenius error of $9.92 \times 10^{-7}$ before adaptation and $1.10 \times 10^{-6}$ after merging a nonzero rank-8 update. A second comparison used [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98) directly on CPU, one prompt per cleared context, causal attention, float32 key/value cache, pooling disabled and last-token embeddings. The minimum row cosine was 0.99961, rounded. Subtracting each implementation's mean row before comparison reduced the minimum to 0.94931. The native quantized and dense paths differed by 0.0251 in relative Frobenius norm. These are implementation checks. Any claim about the value of pretraining requires the task-level control.
