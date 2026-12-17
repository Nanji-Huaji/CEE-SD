"""CPU regression tests for local SpecDec++ acceptance heads."""

import json

import pytest
import torch
from safetensors.torch import save_file, save_model

from src.baselines_helpers import load_acceptance_prediction_head
from src.SpecDec_pp.specdec_pp.wrap_model import AcceptancePredictionHead


@pytest.fixture
def head(tmp_path):
    config = {"hidden_size": 8, "num_layers": 3}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield AcceptancePredictionHead(config)


def test_tied_checkpoint_restores_every_block_independently_of_seed(tmp_path, head):
    # Match the 68M checkpoint: save_model stores two blocks only as aliases.
    head.model[1] = head.model[2] = head.model[0]
    save_model(head, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    x = torch.randn(2, 8)
    for seed in (1234, 2345):
        torch.random.default_generator.manual_seed(seed)
        loaded = load_acceptance_prediction_head(str(tmp_path))
        torch.testing.assert_close(
            loaded.state_dict(), head.state_dict(), rtol=0, atol=0
        )
        torch.testing.assert_close(loaded(x), head(x), rtol=0, atol=0)
        legacy = load_acceptance_prediction_head(str(tmp_path), legacy_aliases=True)
        assert not torch.equal(
            legacy.model[1].linear.weight, head.model[1].linear.weight
        )
        torch.testing.assert_close(
            legacy.model[0].linear.weight, head.model[0].linear.weight
        )


@pytest.mark.parametrize("binary", [False, True])
def test_untied_heads_keep_distinct_weights(tmp_path, head, binary):
    if binary:
        torch.save(head.state_dict(), tmp_path / "pytorch_model.bin")
    else:
        save_file(head.state_dict(), tmp_path / "model.safetensors")
    loaded = load_acceptance_prediction_head(str(tmp_path))
    torch.testing.assert_close(loaded.state_dict(), head.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "source", [None, "not_saved", "model.1.linear.weight", "model.0.linear.bias"]
)
def test_missing_or_incompatible_alias_fails_even_with_valid_bin(
    tmp_path, head, source
):
    torch.save(head.state_dict(), tmp_path / "pytorch_model.bin")
    state = head.state_dict()
    key = "model.1.linear.weight"
    del state[key]
    metadata = {key: source} if source else None
    save_file(state, tmp_path / "model.safetensors", metadata=metadata)
    with pytest.raises(RuntimeError, match=r"model\.1\.linear\.weight"):
        load_acceptance_prediction_head(str(tmp_path))


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("extra", torch.zeros(1)),
        ("model.3.bias", torch.zeros(3)),
        ("model.3.bias", torch.zeros(2, dtype=torch.int64)),
    ],
)
def test_unexpected_or_incompatible_tensor_fails(tmp_path, head, binary, key, value):
    state = head.state_dict()
    state[key] = value
    if binary:
        torch.save(state, tmp_path / "pytorch_model.bin")
    else:
        save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match=key):
        load_acceptance_prediction_head(str(tmp_path))
