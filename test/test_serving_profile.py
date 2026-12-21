"""Exercise the benchmark's actual forward inputs on a tiny, offline CPU Qwen2."""

import json
from itertools import product
from statistics import median

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from tools import serving_profile as profile


@pytest.fixture(scope="module")
def model():
    config = Qwen2Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        attn_implementation="sdpa",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        tiny = Qwen2ForCausalLM(config).eval()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield tiny
    finally:
        torch.set_num_threads(threads)


@torch.inference_mode()
@pytest.mark.parametrize("q", [1, 6, 16])
def test_cached_forward_matches_full_context_without_growing(model, q):
    kv = 128
    ids = torch.randint(97, (3, kv + q), generator=torch.Generator().manual_seed(5))
    # Identical query tokens after different prefixes must see different histories.
    ids[1:, kv:] = ids[0, kv:]
    inputs = profile.prepare_forward(model, ids, kv, logits_to_keep=q)
    cache = inputs["past_key_values"]
    assert cache.get_seq_length() == kv
    assert cache.get_max_cache_shape() == kv + q
    for _ in range(3):
        output = model(**inputs)
        assert output.past_key_values is cache
        for layer in range(model.config.num_hidden_layers):
            assert cache.get_seq_length(layer) == kv + q
        assert output.logits.shape == (3, q, 97)
        assert not torch.allclose(output.logits[0], output.logits[1])
        reference = model(ids, use_cache=False).logits[:, -q:]
        torch.testing.assert_close(output.logits, reference, rtol=1e-4, atol=1e-6)
        # Overwrite the suffix, including the last token. Stale slots must not leak.
        ids[:, -1].add_(1).remainder_(97)
        inputs["input_ids"] = ids[:, kv:].contiguous()


@torch.inference_mode()
@pytest.mark.parametrize("key,keep", [("rows", 1), ("prefill_verify", 16)])
def test_prefill_overwrites_whole_prompt_and_projects_only_tail(model, key, keep):
    points = [p for p in profile.GRIDS[key] if p.kv == 0]
    assert [(p.batch, p.q, p.logits_to_keep) for p in points] == [
        (1, q, keep) for q in (256, 320, 384, 448, 576)
    ]
    point = points[0]
    ids = torch.arange(point.q)[None] % 97
    inputs = profile.prepare_forward(model, ids, point.kv, point.logits_to_keep)
    assert inputs["past_key_values"].get_seq_length() == 0
    for _ in range(2):
        output = model(**inputs)
        assert output.past_key_values.get_seq_length() == point.q
        assert output.logits.shape == (1, keep, 97)
        reference = model(ids, use_cache=False).logits[:, -keep:]
        torch.testing.assert_close(output.logits, reference, rtol=1e-4, atol=1e-6)
        ids.add_(1).remainder_(97)
        inputs["input_ids"] = ids


def test_lut_and_holdout_use_disjoint_grids_and_all_query_logits():
    assert list(profile.MODELS.items()) == [
        ("edge", "Qwen1.5-1.8B-Chat"),
        ("cloud", "Qwen1.5-7B-Chat"),
    ]
    grid = product((1, 2, 4, 8, 16), (128, 256, 384, 576), (1, 2, 4, 8, 12, 16))
    extra = product((3, 6, 12), (320,), (1, 6, 10))
    assert sorted(p for p in profile.GRIDS["rows"] if p.kv) == [
        (b, kv, q, q) for b, kv, q in grid
    ]
    assert sorted(profile.GRIDS["holdout"]) == [(b, kv, q, q) for b, kv, q in extra]


@pytest.mark.parametrize("key", ["rows", "holdout", "prefill_verify"])
def test_measure_point_emits_raw_samples_and_batch_median(model, key):
    point = profile.GRIDS[key][-1]
    row = profile.measure_point(model, "edge", point)
    assert json.loads(json.dumps(row, allow_nan=False)) == row
    assert row["device"] == "edge"
    assert (row["batch"], row["kv"], row["q"], row["logits_to_keep"]) == point
    assert len(row["samples_ms"]) == 7
    assert all(isinstance(ms, float) and ms > 0 for ms in row["samples_ms"])
    assert row["ms"] == median(row["samples_ms"])


def test_three_pass_samples_and_fresh_holdout(monkeypatch):
    from collections import Counter

    from tools import serving_profile as profile

    calls = Counter()

    def measured(_model, _device, point):
        calls[point] += 1
        # Each block has 7 timed calls. Pool the samples, not batch means.
        ms = float(calls[point])
        return {"samples_ms": [ms] * 7, "ms": ms}

    monkeypatch.setattr(profile, "measure_point", measured)
    data = {key: [] for key in profile.GRIDS}
    profile.profile_model(None, "edge", data, passes=3)
    assert len(calls) == 148 and set(calls.values()) == {3}
    assert len(data["holdout"]) == 18
    assert {r["kv"] for r in data["holdout"]} == {320, 416}
    assert all(r["kv"] not in (320, 416) for r in data["rows"])
    for rows in data.values():
        assert all(r["ms"] == 2 and len(r["samples_ms"]) == 21 for r in rows)
