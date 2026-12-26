"""Fast policy tests and an opt-in, offline comparison with Hugging Face Llama."""

import os

import pytest

np = pytest.importorskip("numpy")

torch = pytest.importorskip("torch")

from experiments.smol import Bank, SmolPolicy, build_bank, random_bank


@pytest.fixture(autouse=True)
def isolated_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        yield


def test_random_control_and_permutations():
    state = torch.random.get_rng_state()
    bank = random_bank(8)
    other = random_bank(6, like=bank)
    assert torch.equal(state, torch.random.get_rng_state())
    assert not torch.equal(bank.gate, other.gate)
    for x, y in zip(bank, other):
        torch.testing.assert_close(x.square().mean(), y.square().mean())
    model = SmolPolicy(3, bank)
    x = torch.rand(2, 4, 3)
    x[0, 0] = torch.tensor([0.0, 0.5, 1.0])
    mask = torch.tensor([[True, True, False, True], [False, True, False, True]])
    perm = [1, 3, 2, 0]
    y = model(x, mask)
    assert y.shape == (2, 4)
    assert torch.all(y.softmax(dim=-1)[~mask] == 0)
    torch.testing.assert_close(model(x[:, perm], mask[:, perm]), y[:, perm])
    torch.testing.assert_close(model(x[:1], mask[:1]), y[:1])
    restored = SmolPolicy(3, other)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(x, mask), y)


def test_constant_bank_forbids_numeric_bypass():
    z, h, weight = random_bank(5)
    model = SmolPolicy(4, Bank(z[0].expand_as(z), h[0].expand_as(h), weight))
    x = torch.rand(2, 5, 4)
    y = model(x, torch.ones(2, 5, dtype=torch.bool))
    torch.testing.assert_close(y, y[0, 0].expand_as(y))


def test_bad_file_and_invalid_inputs(tmp_path):
    path = tmp_path / "incorrect.gguf"
    path.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="SHA-256"):
        build_bank(path)
    model = SmolPolicy(2, random_bank())
    x = torch.rand(2, 3, 2)
    mask = torch.ones(2, 3, dtype=torch.bool)
    for invalid in (float("nan"), -0.01, 1.01):
        with pytest.raises(ValueError):
            model(torch.full_like(x, invalid), mask)
    with pytest.raises(ValueError):
        model(x[:, :, :1], mask)
    with pytest.raises(ValueError):
        model(x, ~mask)


def _update(bank):
    model = SmolPolicy(3, bank)
    assert sum(p.numel() for p in model.parameters()) == 20_097
    frozen = [t.clone() for t in model.buffers()]
    initial = model.hidden_grid().detach()
    x = torch.rand(5, 4, 3)
    mask = torch.ones(5, 4, dtype=torch.bool)
    action = x[:, :, 0].argmax(dim=1)
    for step in range(2):
        model.zero_grad()
        torch.nn.functional.cross_entropy(model(x, mask), action).backward()
        assert model.lora_b.weight.grad.norm() > 0
        if step:
            assert model.lora_a.weight.grad.norm() > 0
        with torch.no_grad():
            for param in model.parameters():
                assert torch.isfinite(param.grad).all()
                param.add_(param.grad, alpha=-0.01)
    assert not torch.equal(model.hidden_grid(), initial)
    for before, after in zip(frozen, model.buffers()):
        assert torch.equal(before, after)


def test_update_on_random_control():
    _update(random_bank(51))


@pytest.fixture(scope="module")
def pretrained():
    path = os.environ.get("PROBEFORK_SMOL_GGUF")
    if not path:
        pytest.skip("set PROBEFORK_SMOL_GGUF for offline checkpoint tests")
    return path, build_bank(path)


def test_update_on_real_checkpoint(pretrained):
    _, bank = pretrained
    _update(bank)


def _unpack(tensor, ids):
    """Decode bytes directly, independently of gguf.dequantize."""
    name = tensor.tensor_type.name
    if name == "F32":
        return torch.from_numpy(tensor.data.copy())
    if name == "Q8_0":
        raw = tensor.data[ids].reshape(-1, 34)
        scale = raw[:, :2].view("<f2").astype(np.float32)
        return torch.from_numpy(
            (scale * raw[:, 2:].view(np.int8)).reshape(*ids.shape, 576)
        )
    assert name == "Q4_1"
    raw = tensor.data.reshape(-1, 20)
    scale = raw[:, :2].view("<f2").astype(np.float32)
    offset = raw[:, 2:4].view("<f2").astype(np.float32)
    nibble = np.hstack((raw[:, 4:] & 15, raw[:, 4:] >> 4))
    return torch.from_numpy((scale * nibble + offset).reshape(*tensor.shape[::-1]))


@torch.no_grad()
def test_checkpoint_against_dense_transformers(pretrained):
    """Compare both unmodified and explicitly merged weights, one layer at a time."""
    import gguf

    hf = pytest.importorskip("transformers")
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm

    path, bank = pretrained
    model = SmolPolicy(3, bank)
    tensors = {t.name: t for t in gguf.GGUFReader(str(path)).tensors}
    # Native llama_tokenize on each fixed prompt, without special tokens.
    ids = np.array(
        [
            [9763, 42, 216, 32, 30, 32, 32, 32, 32, 198],
            [9763, 42, 216, 32, 30, 32, 38, 34, 37, 198],
            [9763, 42, 216, 32, 30, 33, 34, 37, 32, 198],
            [9763, 42, 216, 32, 30, 33, 40, 39, 37, 198],
            [9763, 42, 216, 32, 30, 34, 37, 32, 32, 198],
            [9763, 42, 216, 32, 30, 35, 33, 34, 37, 198],
            [9763, 42, 216, 32, 30, 35, 39, 37, 32, 198],
            [9763, 42, 216, 32, 30, 36, 35, 39, 37, 198],
            [9763, 42, 216, 32, 30, 37, 32, 32, 32, 198],
            [9763, 42, 216, 32, 30, 37, 38, 34, 37, 198],
            [9763, 42, 216, 32, 30, 38, 34, 37, 32, 198],
            [9763, 42, 216, 32, 30, 38, 40, 39, 37, 198],
            [9763, 42, 216, 32, 30, 39, 37, 32, 32, 198],
            [9763, 42, 216, 32, 30, 40, 33, 34, 37, 198],
            [9763, 42, 216, 32, 30, 40, 39, 37, 32, 198],
            [9763, 42, 216, 32, 30, 41, 35, 39, 37, 198],
            [9763, 42, 216, 33, 30, 32, 32, 32, 32, 198],
        ]
    )
    cfg = hf.LlamaConfig(
        vocab_size=49152,
        hidden_size=576,
        intermediate_size=1536,
        num_hidden_layers=30,
        num_attention_heads=9,
        num_key_value_heads=3,
        max_position_embeddings=8192,
        rope_theta=100000.0,
        rms_norm_eps=1e-5,
    )
    cfg._attn_implementation = "eager"
    positions = torch.arange(10).unsqueeze(0)
    mask = torch.full((1, 1, 10, 10), float("-inf")).triu(1)
    h = _unpack(tensors["token_embd.weight"], ids)
    torch.manual_seed(423)
    for i in range(30):
        layer = LlamaDecoderLayer(cfg, layer_idx=i).eval()
        attn = layer.self_attn
        for param, key, heads in [
            (layer.input_layernorm, "attn_norm", 0),
            (layer.post_attention_layernorm, "ffn_norm", 0),
            (attn.q_proj, "attn_q", 9),
            (attn.k_proj, "attn_k", 3),
            (attn.v_proj, "attn_v", 0),
            (attn.o_proj, "attn_output", 0),
            (layer.mlp.gate_proj, "ffn_gate", 0),
            (layer.mlp.up_proj, "ffn_up", 0),
            (layer.mlp.down_proj, "ffn_down", 0),
        ]:
            matrix = _unpack(tensors[f"blk.{i}.{key}.weight"], ids)
            if heads:
                matrix = (
                    matrix.reshape(heads, 32, 2, 576).transpose(1, 2).reshape_as(matrix)
                )
            param.weight.copy_(matrix)
        before = h
        h = layer(before, attention_mask=mask, position_ids=positions)[0]
    norm = LlamaRMSNorm(576, eps=1e-5)
    norm.weight.copy_(_unpack(tensors["output_norm.weight"], ids))

    def compare(stage, expected):
        actual = model.hidden_grid()
        err = (actual - expected).norm() / expected.norm()
        print(f"{stage} relative Frobenius error {err.item():.9g}")
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)

    compare("frozen", norm(h[:, -1]))
    model.lora_a.weight.copy_(torch.randn(8, 1536) * 0.02)
    model.lora_b.weight.copy_(torch.randn(576, 8) * 0.01)
    layer.mlp.down_proj.weight.add_(model.lora_b.weight @ model.lora_a.weight)
    adapted = layer(before, attention_mask=mask, position_ids=positions)[0]
    compare("merged adapter", norm(adapted[:, -1]))
