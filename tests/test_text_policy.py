"""Prompt spelling, observation boundary, gradients and optional full llama.cpp replay."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
text = pytest.importorskip("experiments.text_policy")


@pytest.fixture(autouse=True)
def isolated_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        yield


def _bank(model="smol", rich=False):
    spec = text.MODELS[model]
    rng = np.random.default_rng(13)
    n = 1024 if rich else 256
    return dict(
        **text._metadata(model, rich),
        gate=rng.standard_normal((n, spec.ffn), dtype=np.float32),
        base=rng.standard_normal((n, spec.width), dtype=np.float32),
        norm=rng.random(spec.width, dtype=np.float32),
        head=rng.standard_normal((2, spec.width), dtype=np.float32) * 0.02,
    )


def _inputs(contexts):
    x = torch.zeros(len(contexts), 34)
    x[:, [32, 2, 3]] = torch.tensor(contexts) / torch.tensor([8, 16, 16])
    return x


@pytest.mark.parametrize("rich", [False, True])
def test_exact_grid_and_prompt_spelling(rich):
    assert len(text.CONTEXTS) == len(set(text.CONTEXTS)) == 256
    assert set(text.CONTEXTS) == {
        (h, a, total - a)
        for h in range(1, 5)
        for total in range(2, 17)
        for a in range(1, total // 2 + 1)
    }
    contexts = text.RICH_CONTEXTS if rich else text.CONTEXTS
    assert len(contexts) == (1024 if rich else 256)
    # Token hashes from llama_tokenize over all literal prompts.
    prompt_hash = (
        "341ed638147253cda36823681f2932099c6cbd1405034f4d5b70fa33f8b48165"
        if rich
        else "b67eeb520ee1560f4705dc6dc4ec396ba53cbdd83f5ec9a32602de6932f33ac2"
    )
    hashes = {
        ("smol", False): "bf8fc9d9ec4a438f306ff64854226dc0a31827c4fa40425ab427c73ee5c1f02e",
        ("qwen", False): "1c71537766fb6c44d70cbcb21b6cfeaaabed3cff479fd3df72bc87e30f27df89",
        ("smol", True): "8c454eac31b300fa7190c973be2d57d10a1fab26af2e35658378e4c648b67fa0",
        ("qwen", True): "a0088c26dad7004e3b223df5df1b3e12c33df57031c8727dcc8e90fad02be30c",
    }
    for name in ("smol", "qwen"):
        meta = text._metadata(name, rich)
        assert meta["prompt_sha256"] == prompt_hash
        assert meta["tokens_sha256"] == hashes[name, rich]
        ids, pos, paths, first, last = text._prefixes(name, rich)
        assert len(ids) == int(first.sum())
        assert paths[first].tolist() == list(range(len(ids)))
        for i, c in enumerate(contexts):
            tokens = text.token_ids(name, c)
            real = paths[i, : len(tokens)]
            assert ids[real].tolist() == tokens
            assert pos[real].tolist() == list(range(len(tokens)))
            assert last[i] == real[-1]


@pytest.mark.parametrize("model, count", [("smol", 16_896), ("qwen", 32_768)])
def test_answer_readout_and_update(model, count, tmp_path):
    saved = tmp_path / "test.npz"
    np.savez(saved, **_bank(model))
    state = torch.random.get_rng_state()
    policy = text.agent(saved, seed=93)
    assert torch.equal(state, torch.random.get_rng_state())
    assert set(policy.state_dict()) == {"lora_a.weight", "lora_b.weight"}
    assert sum(p.numel() for p in policy.parameters()) == count
    assert not torch.count_nonzero(policy.lora_b.weight)
    frozen = [p.clone() for p in policy.buffers()]
    x = _inputs(text.CONTEXTS).view(4, 64, 34)
    mask = torch.ones(4, 64, dtype=torch.bool)
    for step in range(2):
        y = policy(x, mask)
        with torch.no_grad():
            delta = policy.lora_b.weight @ policy.lora_a.weight
            h = policy.base + policy.gate @ delta.T
            h = torch.nn.functional.rms_norm(h, policy.norm.shape, policy.norm, eps=policy.eps)
            expected = h @ policy.head.T
            torch.testing.assert_close(policy.answer_logits(), expected, atol=5e-6, rtol=1e-5)
            torch.testing.assert_close(
                y.flatten(), expected[:, 0] - expected[:, 1], atol=5e-6, rtol=1e-5
            )
        policy.zero_grad()
        y[:, 0].sum().backward()
        assert policy.lora_b.weight.grad.norm() > 0
        if step:
            assert policy.lora_a.weight.grad.norm() > 0
        with torch.no_grad():
            for p in policy.parameters():
                p.add_(p.grad, alpha=-0.001)
    assert all(torch.equal(x, y) for x, y in zip(frozen, policy.buffers(), strict=True))
    other = text.agent(saved, seed=27)
    other.load_state_dict(policy.state_dict(), strict=True)
    torch.testing.assert_close(other(x, mask), policy(x, mask))


def test_prefix_attention_against_independent_causal_paths():
    ids, _, paths, first, _ = text._prefixes("smol")
    paths, first = paths[:35], first[:35]  # both prompt lengths, crossing a chunk boundary
    q = torch.randn(len(ids), 6, 8)
    k, v = torch.randn(2, len(ids), 2, 8)
    actual = text._attention(q, k, v, paths, first)
    keys = k[paths].repeat_interleave(3, dim=2)
    values = v[paths].repeat_interleave(3, dim=2)
    weights = torch.einsum("bthd,bshd->bhts", q[paths], keys) / (8**0.5)
    future = torch.ones(paths.shape[1], paths.shape[1], dtype=torch.bool).triu(1)
    probs = weights.masked_fill(future, -torch.inf).softmax(-1)
    expected = torch.einsum("bhts,bshd->bthd", probs, values)
    torch.testing.assert_close(actual, expected[first].flatten(1))


def test_no_extra_features_or_order_leak():
    policy = text.TextPolicy(_bank())
    x = _inputs([(1, 1, 8), (1, 3, 6), (1, 4, 5), (1, 1, 8)]).unsqueeze(0)
    mask = torch.tensor([[True, True, False, True]])
    x[:, 2] = float("nan")
    y = policy(x, mask)
    assert y.shape == mask.shape and y.softmax(-1)[~mask].item() == 0
    assert y[0, 0] == y[0, 3]
    perm = [3, 2, 0, 1]
    changed = torch.full_like(x, float("nan"))
    changed[..., [32, 2, 3]] = x[..., [32, 3, 2]]
    torch.testing.assert_close(policy(changed[:, perm], mask[:, perm]), y[:, perm])
    with torch.no_grad():
        policy.gate.zero_()
        policy.base.zero_()
        policy.lora_b.weight.fill_(1)
    assert not torch.count_nonzero(policy(x, mask)[mask])


def test_reject_wrong_bank_and_invalid_legal_inputs(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="SHA-256"):
        text.build_bank("qwen", bad)
    bank = _bank()
    policy = text.TextPolicy(bank)
    for key in ("contexts", "gguf_sha256", "tokens_sha256", "answer_ids", "head"):
        with pytest.raises(ValueError, match=key):
            text.TextPolicy({**bank, key: np.array([0])})
    x = _inputs([(1, 1, 1), (2, 1, 15)]).unsqueeze(1)
    mask = torch.ones(2, 1, dtype=torch.bool)
    for field, value in [(2, 1.1 / 16), (2, float("nan")), (3, 1), (32, 5 / 8), (32, 0)]:
        invalid = x.clone()
        invalid[-1, 0, field] = value
        with pytest.raises(ValueError):
            policy(invalid, mask)
    with pytest.raises(ValueError):
        policy(x, ~mask)
    with pytest.raises(ValueError):
        policy(x, mask.int())
    with pytest.raises(ValueError):
        policy(x[..., :33], mask)


def _native():
    from experiments import native

    if not native.OBJECT.is_file():
        pytest.skip("build the native kernels with python -m experiments.native")
    return native


def _public_context(table, live, col, h, rich):
    counts, redundant = [], 0
    for branch in (live & col, live & ~col):
        counts.append(sum(bool(s & branch) for s in table.blocks))
        splits = [
            frozenset((branch & probe, branch & ~probe))
            for probe in table.columns
            if 0 < (branch & probe) < branch
        ]
        redundant += len(splits) - len(set(splits))
    key = (h, *sorted(counts))
    return (*key, min(3, redundant)) if rich else key


@pytest.mark.parametrize("rich", [False, True])
def test_native_branch_counts_and_padded_trajectory(rich):
    from probefork.generate import generate

    native = _native()
    policy = text.TextPolicy(_bank(rich=rich))
    pair = generate(9, n=16, m=6)
    tables = [p.compile() for p in (pair.left, pair.right)]
    columns = [t.columns for t in tables]
    answers = policy.answer_logits()
    for h in range(4, 0, -1):
        live = [t.full for t in tables]
        if h <= 2:
            # Condition on one outcome of the first probe.
            live = [t.columns[0] if h == 2 else t.full ^ t.columns[0] for t in tables]
        x, mask = native.inputs(16, columns, h, live)
        padded = mask.copy()
        padded[~mask.any(axis=1), 0] = True
        y = policy(torch.from_numpy(x), torch.from_numpy(padded))
        if not rich and h >= 3:
            torch.testing.assert_close(y[0], y[1])
        for i, table in enumerate(tables):
            for j, col in enumerate(table.columns):
                if not mask[i, j]:
                    continue
                key = _public_context(table, live[i], col, h, rich)
                yes, no = answers[policy.contexts.index(key)]
                torch.testing.assert_close(y[i, j], yes - no)
    x, mask = native.inputs(16, columns, 1, [t.blocks[0] for t in tables])
    assert not mask.any()
    mask[:, 0] = True
    lp = policy(torch.from_numpy(x), torch.from_numpy(mask)).log_softmax(-1)
    assert not torch.count_nonzero(lp[:, 0])
    lp[:, 0].sum().backward()
    assert all(not torch.count_nonzero(p.grad) for p in policy.parameters())


def test_rich_redundancy_is_clipped_and_invariant():
    policy = text.TextPolicy(_bank(rich=True))
    # Five actions illustrate all categories, with two in the capped category.
    x = _inputs([(3, 4, 6)] * 5).unsqueeze(0)
    mask = torch.ones((1, 5), dtype=torch.bool)
    x[..., 33] = 7 / 25
    x[..., 18:20] = 5 / 7
    x[..., 20:22] = torch.tensor([[5, 5], [5, 4], [4, 4], [4, 3], [2, 3]]) / 7
    rows = [policy.contexts.index((3, 4, 6, min(i, 3))) for i in range(5)]
    yes, no = policy.answer_logits(rows).unbind(-1)
    y = policy(x, mask)
    torch.testing.assert_close(y[0], yes - no)
    assert y[0, -2] == y[0, -1]
    flipped = torch.full_like(x, float("nan"))
    flipped[..., [2, 3, 18, 19, 20, 21, 32, 33]] = x[..., [3, 2, 19, 18, 21, 20, 32, 33]]
    torch.testing.assert_close(policy(flipped, mask), y)
    bad = x.clone()
    bad[0, 3, 19] = 2.5 / 7
    with pytest.raises(ValueError, match="redundant"):
        policy(bad, mask)


# Build one temporary F32 GGUF with llama.cpp's own unpacker. This keeps native
# Q4/Q6 activation rounding separate from the model and prefix-cache check.
_REFERENCE = r"""
#include "llama.h"
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    llama_backend_init();
    auto qp = llama_model_quantize_default_params();
    qp.nthread = 1;
    qp.ftype = LLAMA_FTYPE_ALL_F32;
    qp.quantize_output_tensor = qp.allow_requantize = true;
    qp.max_buf_size = 64u << 20;
    if (llama_model_quantize(argv[1], argv[2], &qp)) return 2;
    auto m = llama_model_default_params();
    m.n_gpu_layers = 0;
    m.use_extra_bufts = false;
    auto model = llama_model_load_from_file(argv[2], m);
    if (!model) return 3;
    auto vocab = llama_model_get_vocab(model);
    auto c = llama_context_default_params();
    c.n_ctx = c.n_batch = c.n_ubatch = 128;
    c.n_threads = c.n_threads_batch = 1;
    c.type_k = c.type_v = GGML_TYPE_F32;
    c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    c.offload_kqv = false;
    auto ctx = llama_init_from_model(model, c);
    if (!ctx) return 4;
    auto batch = llama_batch_ext_init(ctx);
    if (!batch) return 10;
    std::vector<llama_token> ids(128);
    std::string line;
    std::cout << std::setprecision(9);
    bool adapted = false;
    while (std::getline(std::cin, line, '\0')) {
        if (line[0] == '*' && !adapted) {
            auto adapter = llama_adapter_lora_init(model, argv[3]);
            float scale = 1.0f;
            if (!adapter || llama_set_adapters_lora(ctx, &adapter, 1, &scale)) return 5;
            adapted = true;
        }
        int n = llama_tokenize(vocab, line.data()+1, line.size()-1, ids.data(), ids.size(), false, false);
        if (n < 1) return 6;
        for (int i=0; i<n; ++i) std::cout << ids[i] << " ";
        if (line[0] != '-') {
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch_ext_clear(batch);
            for (llama_pos pos=0; pos<n; ++pos) {
                int index = llama_batch_ext_add_token(batch, 0, ids[pos]);
                if (index != pos || !llama_batch_ext_set_pos(batch, index, &pos)) return 11;
            }
            if (!llama_batch_ext_set_output_logits(batch, n-1, true)) return 12;
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 7;
            auto logits = llama_get_logits_ith(ctx, -1);
            if (!logits) return 8;
            for (std::string answer : {" Yes", " No"}) {
                llama_token id;
                if (llama_tokenize(vocab, answer.data(), answer.size(), &id, 1, false, false) != 1) return 9;
                std::cout << logits[id] << " ";
            }
        }
        std::cout << std::endl;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
"""


def _two_updates(policy):
    """Diagnostic REINFORCE steps on generated circuits. No optimal probe labels."""
    from experiments.train import journey, schedule
    from probefork.generate import generate

    _native()
    pairs = np.asarray(
        [
            [p.left.compile().columns, p.right.compile().columns]
            for p in (generate(i, n=16, m=6) for i in (2, 5, 9, 17))
        ],
        np.uint32,
    )
    opt = torch.optim.Adam(policy.parameters(), lr=0.005)
    for _, cols, rows, h, noise, _, _ in schedule(101, 16, pairs, 8, 2, (3, 4)):
        reward, lp, entropy, _, _ = journey(policy, "text", 16, cols, rows, h, noise)
        opt.zero_grad()
        (-(lp * (reward - 0.5) + 0.005 * entropy).mean()).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()


def _load_final(policy, stem, bank, directory):
    """Replay the first paired seed if the full training artifacts are available."""
    from safetensors.torch import load_file

    prefix = Path(directory) / f"{stem}-paired-101"
    lines = prefix.with_suffix(".jsonl").read_text().splitlines()
    config = json.loads(lines[0])["config"]
    last = json.loads(lines[-1])
    weights = prefix.with_suffix(".safetensors")
    assert config["label"] == stem and config["seed"] == 101 and config["method"] == "paired"
    assert config["source"] == hashlib.sha256(bank.read_bytes()).hexdigest()
    assert last["step"] == config["steps"] == 384
    assert last["sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    policy.load_state_dict(load_file(str(weights)), strict=True)
    print(stem, "paired seed 101", last["sha256"])


def _export_adapter(policy, path):
    import gguf

    layer = text.MODELS[policy.model].layers - 1
    writer = gguf.GGUFWriter(str(path), "llama" if policy.model == "smol" else "qwen3")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 8.0)
    for key in ("lora_a", "lora_b"):
        writer.add_tensor(
            f"blk.{layer}.ffn_down.weight.{key}", getattr(policy, key).weight.detach().numpy()
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize("stem", ["smol", "qwen", "smol-rich", "qwen-rich"])
def test_full_native_replay(stem, tmp_path):
    """Independent tokenizer plus full-vocabulary logits, before and after fitting."""
    name = stem.split("-")[0]
    gguf_path = os.getenv(f"PROBEFORK_{name.upper()}_GGUF")
    bank_dir = os.getenv("PROBEFORK_TEXT_BANKS")
    source = os.getenv("PROBEFORK_LLAMA_SRC")
    library = os.getenv("PROBEFORK_LLAMA_LIB")
    if not all((gguf_path, bank_dir, source, library)):
        pytest.skip("see docs/text-policy.md for the local llama.cpp replay")
    with open(gguf_path, "rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == text.MODELS[name].sha256
    bank = Path(bank_dir) / f"{stem}.npz"
    policy = text.agent(bank, seed=101)
    assert policy.rich == stem.endswith("-rich")
    before = policy.answer_logits().detach().numpy()
    if directory := os.getenv("PROBEFORK_TEXT_WEIGHTS"):
        _load_final(policy, stem, bank, directory)
    else:
        _two_updates(policy)
    after = policy.answer_logits().detach().numpy()
    assert np.max(np.abs(after - before)) > 0.01
    with torch.no_grad():
        delta = policy.lora_b.weight @ policy.lora_a.weight
        updated = policy.base + policy.gate @ delta.T
        normalized = torch.nn.functional.rms_norm(
            updated, policy.norm.shape, policy.norm, eps=policy.eps
        )
        merged = (normalized @ policy.head.T).numpy()
        print(stem, "all prompts, max merged update error", np.max(np.abs(after - merged)))
        np.testing.assert_allclose(after, merged, atol=2e-3, rtol=0)
    _export_adapter(policy, tmp_path / "adapter.gguf")
    cpp = tmp_path / "check.cpp"
    cpp.write_text(_REFERENCE)
    binary = tmp_path / "check"
    subprocess.run(
        [
            os.getenv("CXX", "c++"),
            "-std=c++17",
            f"-I{source}/include",
            f"-I{source}/ggml/include",
            str(cpp),
            f"-L{library}",
            f"-Wl,-rpath,{library}",
            "-lllama",
            "-o",
            str(binary),
        ],
        check=True,
    )
    checks = [
        (1, 1, 1),
        (1, 1, 15),
        (2, 2, 8),
        (2, 6, 10),
        (3, 1, 9),
        (3, 4, 12),
        (4, 2, 14),
        (4, 8, 8),
    ]
    if policy.rich:
        checks = [(*c, i % 4) for i, c in enumerate(checks)]
    prompts = [text.prompt(c) for c in policy.contexts]
    requests = ["-" + p + ending for p in prompts for ending in ("", *text.ANSWERS)]
    requests.extend(stage + text.prompt(c) for stage in ("+", "*") for c in checks)
    output = tmp_path / "native.txt"
    with (
        tempfile.NamedTemporaryFile(dir=tmp_path, suffix=".gguf") as dense,
        (tmp_path / "llama.log").open("w") as log,
        output.open("w") as report,
    ):
        subprocess.run(
            [binary, gguf_path, dense.name, tmp_path / "adapter.gguf"],
            input="\0".join(requests),
            stdout=report,
            stderr=log,
            text=True,
            check=True,
        )
    lines = iter(output.read_text().splitlines())
    for c in policy.contexts:
        ids = text.token_ids(name, c)
        assert list(map(int, next(lines).split())) == ids
        for answer in text.MODELS[name].answers:
            assert list(map(int, next(lines).split())) == [*ids, answer]
    for stage, cached in (("frozen", before), ("trained", after)):
        reference = []
        for c in checks:
            fields = next(lines).split()
            assert list(map(int, fields[:-2])) == text.token_ids(name, c)
            reference.append(list(map(float, fields[-2:])))
        expected = np.array(reference)
        actual = cached[[policy.contexts.index(c) for c in checks]]
        print(stem, stage, "max absolute logit error", np.max(np.abs(actual - expected)))
        print(stem, stage, "max absolute margin error", np.max(np.abs(np.diff(actual - expected))))
        np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=0)
    assert next(lines, None) is None
