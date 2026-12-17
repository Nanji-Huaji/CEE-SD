"""CPU integration: real tiny attention/KV, mocked hardware counters, real bills."""

import hashlib
import json
import sys
from itertools import permutations
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.baselines.cee import CeeSdMixin
from src.baselines.operations import SharedOperations
from src.model_gpu import KVCacheModel
from tools import cee_phase1 as runner
from tools import cee_phase1_report as report
from tools.cee_phase1_plan import ROUTES, dimensions, plans


def test_phase1_design():
    smoke, full = plans("smoke"), plans("full")
    assert (len(smoke), len(full)) == (9, 21)
    assert set(smoke) <= set(full)
    assert dimensions("smoke") == (1, 1) and dimensions("full") == (32, 2)
    for short in ROUTES[1:]:
        assert {p.window for p in full if p.routes == (short,)} == set(range(5, 12))
    assert {p.routes for p in smoke if len(p.routes) > 1} == set(
        permutations(ROUTES, 2)
    )
    assert len({p.name for p in full}) == len(full)


def test_cpu_is_default_and_output_is_exclusive(monkeypatch, tmp_path):
    def forbidden(*args):
        pytest.fail("CPU-only preflight must not initialize CUDA or load a decoder")

    checks = []
    monkeypatch.setattr(runner, "ModelStore", forbidden)
    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    monkeypatch.setattr(runner, "arguments", lambda out: (None, []))
    monkeypatch.setattr(
        runner, "prepare", lambda _, data: (checks.append(data), [], [])
    )
    args = ["check", "--data", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    runner.main()
    assert checks == [tmp_path]
    for flags in (["--suite", "full"], ["--suite", "smoke", "--out", str(tmp_path)]):
        monkeypatch.setattr(sys, "argv", args + flags)
        with pytest.raises(SystemExit):
            runner.main()
    assert not list(tmp_path.iterdir())


class TinyDecoder(CeeSdMixin, SharedOperations):
    vocab_size = 40
    args = SimpleNamespace(
        use_cuda_graph=True,
        max_tokens=14,
        temp=0,
        transfer_top_k=32,
        disable_eos_stop=True,
        seed=1234,
    )
    tokenizer = SimpleNamespace(eos_token_id=39, decode=lambda *a, **kw: "sample")

    def __init__(self):
        cfg = Qwen2Config(
            vocab_size=self.vocab_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
        self.caches = {
            role: KVCacheModel(Qwen2ForCausalLM(cfg).eval(), temperature=0, top_k=32)
            for role in ("little", "draft", "target")
        }

    def _acquire_three_layer_caches(self, attr, graph, k, *, cache_kwargs):
        assert attr == "_adaptive_tridecoding_caches" and k == 32
        assert graph["verify_graph_sizes"] == [4, 8, 16]
        assert cache_kwargs["max_length"] == 608
        for cache in self.caches.values():
            cache.reset_for_new_sample()
        return self.caches


class Event:
    ticks = 0

    def __init__(self, enable_timing):
        assert enable_timing

    def record(self):
        self.tick = Event.ticks
        Event.ticks += 1

    def elapsed_time(self, end):
        return end.tick - self.tick


@torch.no_grad()
def test_tiny_qwen_switches_with_replay_and_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(runner, "seed_everything", lambda seed: None)
    monkeypatch.setattr(runner, "gpu_stats", lambda: {})
    monkeypatch.setattr(runner, "_graphs", lambda decoder: {})
    x = torch.tensor([[3, 4, 1]])
    splits = [["test", 1, "tiny", x.size(1)]]
    meta = dict(
        splits=splits,
        gpu="fixture",
        torch="fixture",
        cuda="fixture",
        topk=32,
        capacity=608,
        trace_sha256=runner.TRACE_SHA256,
    )
    digest = hashlib.sha256(json.dumps(splits).encode()).hexdigest()
    monkeypatch.setattr(report, "SPLIT_SHA256", digest)
    root = tmp_path / "smoke"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4321)
        decoder = TinyDecoder()
        task = SimpleNamespace(
            tokenizer=decoder.tokenizer, is_correct=lambda *args: False
        )
        rows = [("test", 1, "tiny", x, "gold")]
        runner.run_suite("smoke", root, decoder, task, rows, meta, {})
        # Independent full attention, no cached positions, no draft history.
        target = decoder.caches["target"]._model
        reference = x
        for _ in range(decoder.args.max_tokens):
            logits = target(reference, use_cache=False).logits[:, -1]
            reference = torch.cat((reference, logits.argmax(-1, keepdim=True)), 1)
        ids = reference[0, x.size(1) :].tolist()
        observed = list(map(json.loads, (root / "rows.jsonl").read_text().splitlines()))
        assert len(observed) == 9 and all(r["gen_ids"] == ids for r in observed)
        assert all(r["first_compute_s"] == 0.001 for r in observed)
        assert sum(r["sync_s"] for r in observed) == 0.004
        # Check a previously used but suspended KV against a fresh forward.
        aba = runner.Plan("resume", ("full", "edge_cloud", "full"), 5)
        assert runner.measure(decoder, x, aba)["gen_ids"] == ids
        for cache in decoder.caches.values():
            n = cache.current_length
            fresh = cache._model(reference[:, :n], use_cache=False).logits
            torch.testing.assert_close(
                cache.logits_history, fresh, atol=1e-5, rtol=1e-4
            )
    summary = json.loads((root / "report.json").read_text())
    assert sum(p["per_pass"]["switches"] for p in summary["plans"].values()) == 6


def test_graph_guard_checks_captured_sizes_and_logical_history():
    graph = SimpleNamespace(
        graph=True, verify_graphs={4, 8, 16}, capture_count=4, max_len=608, nnz=5
    )
    cache = SimpleNamespace(
        _graph_runner=graph, debug_state=lambda: {"tracked_seq_len": 5}
    )
    decoder = SimpleNamespace(_adaptive_tridecoding_caches={"little": cache})
    assert runner._graphs(decoder) == {"little": id(graph)}
    graph.nnz = 4
    with pytest.raises(RuntimeError, match="Graph"):
        runner._graphs(decoder)
    graph.nnz = 5
    graph.verify_graphs.remove(16)
    with pytest.raises(RuntimeError, match="Graph"):
        runner._graphs(decoder)
