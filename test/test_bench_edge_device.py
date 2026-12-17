"""CPU-only contract checks (fake event clock is never used in the executable)."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import bench_edge_device as bench


def options(*extra):
    return bench.arguments(
        ["--model", "/unused", "--output", "unused.jsonl", "--smoke", *extra]
    )


class FakeEvent:
    def __init__(self, enable_timing):
        assert enable_timing

    def record(self):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 2.0


class EdgeBenchTest(unittest.TestCase):
    def test_smoke_explicit_overrides_and_step_only_graph(self):
        a = options(
            "--contexts",
            "25,12,25",
            "--lengths",
            "5,2",
            "--graph-sizes",
            "none",
            "--warmup",
            "0",
        )
        self.assertEqual(a.contexts, [12, 25])
        self.assertEqual(a.lengths, [1, 2, 5])
        self.assertEqual(a.graph_sizes, [])
        self.assertEqual((a.mode, a.dtype, a.warmup, a.reps), ("both", "bf16", 0, 2))
        self.assertEqual(a.validation_lengths, [1, 1, 5, 1])

    def test_dispatch_observes_real_call_not_configured_ladder(self):
        class Handle:
            def __init__(self):
                self.count = 0

            def replay(self):
                self.count += 1

        step, padded = Handle(), Handle()
        runner = SimpleNamespace(graph=step, verify_graphs={8: padded})
        cache = SimpleNamespace(
            _graph_runner=runner, _decode_step=lambda _: padded.replay()
        )
        self.assertEqual(bench.probe_step(cache, 4), ("graph_replay", 8))
        self.assertEqual(padded.count, 1)
        cache._decode_step = lambda _: step.replay()
        self.assertEqual(bench.probe_step(cache, 1), ("graph_replay", 1))
        # Same graph requested and captured, but no replay (e.g. too near bucket end).
        cache._decode_step = lambda _: None
        self.assertEqual(bench.probe_step(cache, 4), ("eager_static_fallback", None))
        cache._graph_runner = None
        self.assertEqual(bench.probe_step(cache, 4), ("eager_dynamic", None))

    def test_oom_checkpoint_contains_no_made_up_measurements(self):
        rows = []

        def oom(*args, **kwargs):
            raise MemoryError("insufficient memory")

        bench.run_grid(None, None, oom, options(), 16, "graph", rows.append)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["status"], "oom")
            self.assertIsNone(row["effective_mode"])
            self.assertEqual(
                row["timings"]["sync_wall_ms"],
                {"raw": [], "mean": None, "median": None},
            )

    def test_prediction_uses_matching_route_and_separate_clocks(self):
        step = dict(length=4, effective_mode="graph_replay", graph_bucket_k=8)
        table = {
            4: dict(
                status="ok",
                timings={
                    c: bench.summarize([x, x + 1])
                    for c, x in zip(bench.CLOCKS, [2, 9], strict=True)
                },
                **step,
            )
        }
        result, reason = bench.prediction(table, [step, step])
        self.assertEqual(result, dict(cuda_event_ms=5, sync_wall_ms=19))
        self.assertIsNone(reason)
        for other in [
            dict(step, length=2),
            dict(step, effective_mode="eager_static_fallback"),
            dict(step, graph_bucket_k=16),
        ]:
            result, reason = bench.prediction(table, [other])
            self.assertIsNone(result)
            self.assertTrue(reason)

    def test_start_and_partial_rows_survive_interruption_without_overwrite(self):
        class Sink(io.StringIO):
            def fileno(self):
                return 42

            def close(self):
                pass

        sink = Sink()
        original_open = Path.open

        def open_for_test(path, mode="r", **kwargs):
            if path.name == "unused.jsonl":
                self.assertEqual(mode, "x")
                return sink
            return original_open(path, mode, **kwargs)

        def interrupted(a, emit):
            emit(bench.base_row(16, "eager", 512, ("calibration", "prefill", 16)))
            raise KeyboardInterrupt

        argv = ["--model", "/unused", "--output", "unused.jsonl", "--smoke"]
        with (
            patch.object(Path, "open", open_for_test),
            patch.object(bench.os, "fsync") as sync,
            patch.object(bench, "benchmark", interrupted),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(KeyboardInterrupt):
                bench.main(argv)
        rows = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual([r["record_type"] for r in rows], ["run_start", "calibration"])
        self.assertEqual(rows[0]["schema"], rows[1]["schema"])
        self.assertEqual(rows[0]["run_id"], rows[1]["run_id"])
        self.assertEqual(sync.call_count, len(rows))
        with (
            patch.object(Path, "open", side_effect=FileExistsError),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(bench.main(argv), 2)

    def test_eager_grid_with_real_cpu_model_and_production_cache(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        from src.model_gpu import KVCacheModel

        a = options("--warmup", "0", "--max-length", "32")
        # No weights/tokenizer download, no CUDA calls. Substitute ONLY the
        # event/sync layer of the stopwatch; these aren't benchmark results.
        cpu = SimpleNamespace(
            Generator=torch.Generator,
            randint=torch.randint,
            cuda=SimpleNamespace(Event=FakeEvent, synchronize=lambda: None),
        )
        model = (
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    max_position_embeddings=64,
                )
            )
            .cpu()
            .eval()
        )
        prefills = []

        def record_prompt(module, args, kwargs):
            if kwargs["input_ids"].shape[1] == 16:
                prefills.append(kwargs["input_ids"].tolist())

        model.register_forward_pre_hook(record_prompt, with_kwargs=True)
        rows = []
        with torch.inference_mode():
            bench.run_grid(cpu, model, KVCacheModel, a, 16, "eager", rows.append)
        self.assertEqual(
            [r["operation"] for r in rows],
            ["prefill", "decode", "verify", "cached_sequence"],
        )
        for row in rows:
            self.assertEqual(row["status"], "ok", row["error"])
            self.assertEqual(row["effective_mode"], "eager_dynamic")
            self.assertEqual(len(row["input_ids_sha256"]), 64)
            self.assertIn(row["last_argmax_id"], range(32))
            for clock in bench.CLOCKS:
                self.assertEqual(len(row["timings"][clock]["raw"]), 2)
        held = rows[-1]
        self.assertEqual([s["context_tokens"] for s in held["steps"]], [16, 17, 18, 22])
        self.assertNotEqual(held["seed"], rows[1]["seed"])
        self.assertNotEqual(prefills[-1], prefills[0])
        self.assertIsNone(held["prediction_unavailable_reason"])
        for clock in bench.CLOCKS:
            self.assertAlmostEqual(
                held["predicted_ms"][clock],
                3 * rows[1]["timings"][clock]["median"]
                + rows[2]["timings"][clock]["median"],
            )
            self.assertEqual(
                held["observed_ms"][clock], held["timings"][clock]["median"]
            )


if __name__ == "__main__":
    unittest.main()
