"""CPU correctness/accounting only. These tests do not measure latency."""

import json
from types import SimpleNamespace

import pytest

from scripts import validate_edge_stage as v

LAYOUT = dict(
    requested_mode="graph",
    capacity_tokens=768,
    cache_class="StaticCache",
    captured_sizes=[1, 4, 8],
)
STEP = dict(
    context_tokens=309,
    input_tokens=4,
    operation="verify",
    effective_mode="graph_replay",
    graph_bucket_k=4,
)


def cell(ctx, k):
    row = v.bench.base_row(ctx, "graph", 768, ("calibration", "verify", k))
    row.update(**LAYOUT, effective_mode="graph_replay", graph_bucket_k=4)
    row["timings"] = {clock: v.bench.summarize([1.0, 3.0]) for clock in v.bench.CLOCKS}
    return row


def table(*cells):
    rows = [
        dict(record_type="run_start", args=dict(contexts=[192, 320, 448], reps=2)),
        dict(record_type="device"),
        dict(record_type="model"),
        *cells,
        dict(record_type="run_end", status="ok"),
    ]
    return v.Calibration(
        json.dumps(dict(schema=v.bench.SCHEMA, run_id="cpu-fixture", **row))
        for row in rows
    )


def test_lookup_uses_nearest_context_and_exact_route_not_validation():
    r = cell(320, 4)
    cal = table(r, {**r, "record_type": "validation", "timings": {}})
    got = cal.match(STEP, LAYOUT)
    assert got["nearest_context_tokens"] == 320
    assert got["table_ms"] == {c: 2.0 for c in v.bench.CLOCKS}
    assert v.sum_cells([got, got]) == {c: 4.0 for c in v.bench.CLOCKS}
    # No farther-cell fallback, extrapolation, or rounding ties upward.
    for ctx in [120, 192, 256, 480]:
        assert cal.match({**STEP, "context_tokens": ctx}, LAYOUT)["table_ms"] is None
    with pytest.raises(ValueError, match="duplicate"):
        table(r, r)


@pytest.mark.parametrize(
    "patch",
    [
        dict(graph_bucket_k=8),
        dict(effective_mode="eager_static_fallback"),
        dict(capacity_tokens=1024),
        dict(captured_sizes=[1, 8]),
        dict(status="oom"),
        dict(input_tokens=3),
        dict(cached_tokens_before=0),
        dict(cache_class="DynamicCache"),
    ],
)
def test_unmatched_cell_never_enters_aggregate(patch):
    cal = table({**cell(320, 4), **patch})
    bad = cal.match(STEP, LAYOUT)
    assert bad["unmatched"] and bad["table_ms"] is None and v.sum_cells([bad]) is None


def test_incomplete_samples_are_not_used():
    r = cell(320, 4)
    r["timings"]["sync_wall_ms"]["raw"].pop()
    assert table(r).match(STEP, LAYOUT)["table_ms"] is None


def test_pretokenized_inputs_and_fingerprints():
    docs = sorted(
        (v.ROOT / "experiments/edge_device_model/holdout/inputs").glob("*.json")
    )
    if not docs and not (v.ROOT / "experiments/edge_device_model/holdout/inputs").exists():
        pytest.skip("private pretokenized edge holdout not installed")
    assert len(docs) == 3
    all_sources = []
    for path in docs:
        data = json.loads(path.read_bytes())
        a = SimpleNamespace(block=4, rounds=4)
        samples = v.load_inputs(path, data["config_sha256"], a)["samples"]
        all_sources.append([(s["id"], s["prompt_text_sha256"]) for s in samples])
        assert [s["source"]["archive_row"] for s in samples] == [0, 20, 40, 60]
        assert all(s["proposal_tokens"] == 32 for s in samples)
        if path.stem == "tiny-llama-1.1b":
            assert [s["prompt_tokens"] for s in samples] == [
                s["source"]["prompt_len"] for s in samples
            ]
        data["samples"][0]["input_ids"][0] += 1
        with pytest.raises(ValueError, match="invalid input_ids"):
            v.load_inputs(
                SimpleNamespace(read_text=lambda doc=data, **_: json.dumps(doc)),
                data["config_sha256"],
                a,
            )
    assert all_sources[0] == all_sources[1] == all_sources[2]


def test_real_cpu_cache_accept_reject_rollback_and_uncached_draw():
    # From config only, no checkpoint/tokenizer lookup. A zero output head makes
    # the *actual* model law delta(0), giving both acceptance branches exactly.
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from src.model_gpu import KVCacheModel

    cfg = LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        output_hidden_states=True,
    )
    model = LlamaForCausalLM(cfg).eval().to("cpu")
    with torch.inference_mode():
        model.lm_head.weight.zero_()
        cache = KVCacheModel(model, temperature=0.0, max_length=32)
        prompt = torch.tensor([[2, 3]], device="cpu")
        cache.forward_context(prompt)
        blocks = v.prepare_blocks(
            torch, cache, [0, 0, 0, 0, 0, 1, 7], rounds=2, block=4
        )
        with v.trace_steps(cache) as trace:
            output, rounds = v.edge_stage(torch, cache, prompt, blocks, gamma=2)
        assert [(r["accepted"], r["rollback_tokens"]) for r in rounds] == [
            (4, 0),
            (1, 2),
        ]
        assert [(r["context_tokens"], r["input_tokens"]) for r in trace] == [
            (2, 4),
            (6, 1),
            (7, 1),
            (8, 4),
            (10, 1),
            (11, 1),
        ]
        assert all(
            r["effective_mode"] == "eager_dynamic" and r["graph_bucket_k"] is None
            for r in trace
        )
        assert output.tolist() == [[2, 3] + [0] * 11]
        assert cache.current_length == 12 == output.shape[1] - 1
