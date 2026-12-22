# Author: Rajib Dash
import pytest
import torch
from torch import nn

from aimlops.models.baseline_dl_isac import BASELINES
from aimlops.models.dds_transformer import DDSTransformer, SpatialAttention
from aimlops.models.llm_isac_backbone import LLMISAC
from aimlops.models.lora import LoRALinear
from aimlops.training.common import (build_model, joint_loss, load_checkpoint, predict,
                                     save_checkpoint)
from aimlops.training.stage1_pretrain_dds import MaskedDDS

LOSS = {"range": 1.0, "velocity": 1.0, "comm": 0.5, "aux": 0.1}


def test_encoder_shape_and_gradients(source, spec):
    encoder = DDSTransformer(spec, d_model=32, n_heads=2, n_blocks=1)
    out = encoder(source.batch(2, 0).cube)
    assert out.shape == (2, 4, 32, 32)  # batch, antennas, 8x4 patches, features
    out.square().sum().backward()
    unused = [n for n, p in encoder.named_parameters() if p.grad is None]
    assert unused == ["mask_token"]


def test_patchify_matches_patch_layout(spec):
    encoder = DDSTransformer(spec, d_model=32, n_heads=2)
    cube = torch.zeros(1, 2, 4, 64, 32)
    cube[0, 1, 2, 8 * 3 + 5, 8 * 2 + 1] = 1.0  # imaginary part, antenna 2, patch (3, 2)
    patches = encoder.patchify(cube)
    assert patches[0, 2, 3 * 4 + 2, 64 + 5 * 8 + 1] == 1.0
    assert patches.sum() == 1.0


def test_masked_patches_do_not_leak(spec):
    model = MaskedDDS(DDSTransformer(spec, d_model=32, n_heads=2, n_blocks=1)).eval()
    a, b = torch.randn(1, 2, 4, 64, 32), torch.randn(1, 2, 4, 64, 32)
    everything = torch.ones(1, 4, 32, dtype=torch.bool)
    assert torch.equal(model.encoder(a, everything), model.encoder(b, everything))


def test_spatial_bias_prefers_near_antennas():
    attention = SpatialAttention(8, 1, 4)
    bias = -attention.gamma[:, None, None] * attention.log_distance
    assert bias[0, 0, 0] == 0 and bias[0, 0, 1] > bias[0, 0, 3]


def test_lora_starts_as_identity_and_keeps_base_frozen():
    base = nn.Linear(6, 5)
    x = torch.randn(3, 6)
    expected, before = base(x), base.weight.clone()
    layer = LoRALinear(base, rank=2, alpha=4)
    assert torch.equal(layer(x), expected)
    optimizer = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        layer(x).square().sum().backward()
        optimizer.step()
    assert torch.equal(base.weight, before)
    assert not torch.equal(layer(x), expected)


def test_llm_isac_trains_only_lora_inside_the_llm(source, spec, smoke_config):
    model = LLMISAC(spec, **smoke_config["model"])
    batch = source.batch(4, 0)
    loss, _ = joint_loss(predict(model, source, batch), batch, LOSS)
    loss.backward()
    trainable = [n for n, p in model.llm.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith((".a", ".b")) for n in trainable)
    assert all(p.grad is None for p in model.llm.parameters() if not p.requires_grad)
    assert model.encoder.embed.weight.grad.abs().sum() > 0


def test_prompt_changes_the_prediction(source, spec, smoke_config):
    model = LLMISAC(spec, **smoke_config["model"]).eval()
    batch = source.batch(2, 0)
    outs = [model(batch.cube, batch.equalized, batch.snr_db, p)["range"]
            for p in ("urban canyon 20 m/s", "highway 50 m/s")]
    assert not torch.allclose(*outs)


@pytest.mark.parametrize("name", ["llm_isac", *BASELINES])
def test_models_output_shapes_and_checkpoint_round_trip(name, source, spec, smoke_config, tmp_path):
    batch = source.batch(2, 0)
    model = build_model(name, spec, smoke_config["model"]).eval()
    out = predict(model, source, batch)
    assert ("range" in out) == model.sensing and ("logits" in out) == model.comm
    if model.sensing:
        assert out["velocity"].shape == (2, 3)
    if model.comm:
        assert out["logits"].shape == (2, 64, 32, 32)

    save_checkpoint(tmp_path / "m.pt", model, {})
    torch.manual_seed(0)
    other = build_model(name, spec, smoke_config["model"])
    load_checkpoint(tmp_path / "m.pt", other)
    again = predict(other.eval(), source, batch)
    assert all(torch.allclose(out[k], again[k], atol=1e-5) for k in out)
