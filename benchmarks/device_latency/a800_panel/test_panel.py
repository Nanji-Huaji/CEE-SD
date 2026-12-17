"""Offline tests. No weight access or CUDA. Optional tiny BF16 eager path: PANEL_TINY=1."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import collector
import plan as p
import verify as v


def fake(s):
    cap, kv, q, k = s
    return [
        2_000_000 + 100 * kv + 300 * q + 200 * k,
        1.0,
        kv + q,
        k if kv and cap else -q,
    ]


def smoke(cap):
    return dict(
        cache="StaticCache" if cap else "DynamicCache",
        first=[1_000_000, 1.0],
        suffix_challenge=True,
        capacity=cap,
        captures=len(p.BUCKETS) if cap else 0,
        graphs=list(p.BUCKETS) if cap else [],
        witness=[fake(s) for s in v.smoke_shapes(cap)],
    )


def fixture(label, spec):
    if label.startswith("grid-"):
        return [
            dict(
                shape=list(s),
                warm=p.repeats(s)[0],
                samples=[fake(s)] * sum(p.repeats(s)),
            )
            for s in spec
        ]
    name, i, shapes = spec
    return dict(
        name=name,
        request=i,
        shapes=shapes,
        runs=[[[fake(s), 100] for s in shapes] for _ in range(p.REPLAYS)],
    )


class Panel(unittest.TestCase):
    def test_plan(self):
        w = p.describe()
        self.assertEqual(
            (
                w["shapes_per_model"],
                w["timed"],
                w["workload_groups"],
                w["known_calls"],
                w["held_requests"],
            ),
            (8540, 133182, 33, 101489, 99),
        )
        for c in p.CAPS:
            seen = set(p.grid(c))
            for q in range(1, 65):
                k = p.physical(c, 1, q)
                for end in [1, (c or p.LIMIT) - k]:
                    self.assertIn((c, end, q, k), seen)
            self.assertIn((c, 0, 1, 1), seen)
            top = c - 1 if c else 4096
            self.assertIn((c, 0, top, top), seen)
        for bad in [
            (768, 762, 5, 8),
            (0, 4096, 1, 1),
            (0, 4, 1, 4),
            (512, 0, 512, 512),
            (512, 3, 3, 3),
        ]:
            with self.assertRaises(ValueError):
                p.check_shape(bad)

    def test_refuse_busy_wrong_or_hot_gpu(self):
        uuid = "GPU-12345678-90ab-1234-5678-123456789abc"
        idle = f"{uuid}, {p.SKU}, 81920, 3, 0, 38, 123.4"
        with patch.object(collector, "smi", side_effect=[idle, ""]):
            self.assertEqual(collector.check_gpu(uuid, idle=True), (38, "123.4"))
        for state, apps in [
            (idle, "424242"),
            (idle.replace("A800", "A100"), ""),
            (idle.replace(", 38,", ", 86,"), ""),
            (idle.replace(", 0,", ", 90,"), ""),
        ]:
            with (
                patch.object(collector, "smi", side_effect=[state, apps]),
                self.assertRaises(ValueError),
            ):
                collector.check_gpu(uuid, idle=True)

    def test_invalid_measurements(self):
        shape = [768, 400, 2, 4]
        for sample in (
            [100, 1, 402, -2],
            [100, 1, 404, 4],
            [0, 1, 402, 4],
            [1, float("nan"), 402, 4],
        ):
            with self.assertRaises(ValueError):
                v.validate_sample(sample, shape)
        seq = [[0, 0, 20, 20], [0, 18, 2, 2]]
        spec = ("trial", 0, seq)
        for i in range(2):
            data = fixture("validation", spec)
            if i == 0:
                data["runs"].pop()
            else:
                data["runs"][0].pop()
            with self.assertRaises(ValueError):
                list(v.records("llama", 0, "validation", spec, data))

    def test_immutable_resume(self):
        label = "grid-000"
        spec = [(0, 0, 1, 1)]
        run = "test-only"
        body = dict(
            id=v.payload_id(run, "llama", 0, label),
            utc="2026-12-14T00:30:00Z",
            elapsed_s=0.1,
            temp_C=44,
            peak_bytes=1,
            probe=smoke(0),
            data=fixture(label, spec),
        )
        blob = p.encoded(dict(body=body, sha256=p.digest(p.encoded(body))))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.json"
            p.publish(path, blob)
            with self.assertRaises(FileExistsError):
                p.publish(path, b"new")
            self.assertEqual(len(v.unpack(path, run, "llama", 0, label, spec)), 1)
            with self.assertRaises(ValueError):
                v.unpack(path, "wrong", "llama", 0, label, spec)
            path.write_bytes(blob.replace(b'"temp_C":44', b'"temp_C":45'))
            with self.assertRaises(ValueError):
                v.unpack(path, run, "llama", 0, label, spec)

    def test_all_records_and_accuracy_gate(self):
        workloads = p.groups()
        rows = []
        trials = []
        for family in p.FAMILIES:
            for cap in p.CAPS:
                v.validate_probe(cap, smoke(cap))
                for label, spec in p.jobs(family, cap, workloads):
                    dest = rows if label.startswith("grid-") else trials
                    dest.extend(
                        v.records(family, cap, label, spec, fixture(label, spec))
                    )
        self.assertEqual((len(rows), len(trials)), (25620, 16275))
        report = v.analyze(rows, trials, workloads)
        self.assertEqual(sum(x["exact_calls"] for x in report["coverage"]), 83424)
        self.assertEqual(
            sum(x["interpolated_calls"] for x in report["coverage"]), 18065
        )
        self.assertEqual(len(report["holdout"]), 84)
        self.assertTrue(report["passed"])
        self.assertEqual(sum(x["calls"] for x in report["coverage"]), 101489)
        self.assertTrue(
            all(r["wall_ms"]["rel_error"] < 1e-12 for r in report["holdout"])
        )
        trials[-1]["wall_ms"] += 10000
        self.assertFalse(v.analyze(rows, trials, workloads)["passed"])

    @unittest.skipUnless(os.getenv("PANEL_TINY") == "1", "CPU tiny models opt-in")
    def test_tiny_eager(self):
        self.assertEqual(os.getenv("CUDA_VISIBLE_DEVICES"), "")
        import torch
        from transformers import (
            AutoModelForCausalLM,
            LlamaConfig,
            Qwen2Config,
            Qwen3Config,
        )

        if not (p.HERE / "src").exists():
            sys.path.insert(0, str(p.HERE.parents[2]))
        from src.model_gpu import KVCacheModel

        class CPUClock:
            def __init__(self):
                self.torch = SimpleNamespace(
                    cuda=SimpleNamespace(synchronize=lambda: None)
                )

            def call(self, method, *args):
                return method(*args), [1_000_000, 1.0]

        with torch.inference_mode():
            torch.manual_seed(1234)
            torch.set_num_threads(1)
            for config in (LlamaConfig, Qwen2Config, Qwen3Config):
                cfg = config(
                    vocab_size=256,
                    hidden_size=32,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    num_hidden_layers=2,
                    intermediate_size=64,
                    max_position_embeddings=4096,
                )
                lm = (
                    AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
                    .bfloat16()
                    .eval()
                )
                probe = collector.Probe(lm, 0, CPUClock(), KVCacheModel)
                try:
                    probe.prime()
                    seq = [[0, 0, 38, 38], [0, 37, 4, 4], [0, 38, 2, 2], [0, 40, 1, 1]]
                    spec = ("test", 0, seq)
                    data = probe.block("validation-000", spec, lambda: None)
                    self.assertEqual(
                        len(list(v.records("test", 0, "validation-000", spec, data))),
                        12,
                    )
                    for kv, q in [(1, 1), (250, 9), (4032, 64)]:
                        probe.measure((0, kv, q, q))
                finally:
                    probe.close()
                self.assertFalse(lm._forward_hooks)


if __name__ == "__main__":
    unittest.main()
