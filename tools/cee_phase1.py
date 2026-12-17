"""Qwen1.5 WAN20 readiness check and gated single-GPU routing experiment."""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from datasets import Dataset
from safetensors import safe_open

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.decoder import ModelStore
from eval.eval_gsm8k import Gsm8kTask
from src.graph_decode import graph_mode_cache_kwargs
from src.model_runtime import load_tokenizer
from src.utils import seed_everything
from tools.arp_gpu_experiment import encode, gpu_stats
from tools.arp_rl_experiment import CAPACITY, TRACE, digest, split_indices
from tools.cee_phase1_plan import Plan, dimensions, plans
from tools.cee_route_audit import replay
from tools.cee_route_experiment import TOPK, WINDOW, arguments, check_native
from tools.cee_route_report import SPLIT_SHA256
from tools.cee_routes import decode_plan

TRACE_SHA256 = "aa59a3a4b37dc5320dab322790d1bcd703cb04cf38b50986baf07b9066f1c419"
VERIFY_SIZES = {4, 8, 16}


def prepare(args, data):
    """CPU only. Read the local Arrow files directly; no Hub lookup or cache lock."""
    if digest(TRACE) != TRACE_SHA256:
        raise ValueError("WAN20 trace changed")
    for folder in map(Path, (args.little_model, args.draft_model, args.target_model)):
        index = folder / "model.safetensors.index.json"
        files = (
            set(json.loads(index.read_text())["weight_map"].values())
            if index.is_file()
            else {"model.safetensors"}
        )
        if not files or not (folder / "config.json").is_file():
            raise ValueError(f"Missing local model: {folder}")
        for shard in files:
            with safe_open(folder / shard, framework="pt", device="cpu") as f:
                if not f.keys():
                    raise ValueError(f"No weights in {folder / shard}")
    task = Gsm8kTask(args, load_tokenizer(args, print_fn=lambda *_: None))
    train, test = (
        Dataset.from_file(str(data / f"gsm8k-{s}.arrow")) for s in ("train", "test")
    )
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError("Unexpected GSM8K splits")
    parts = {
        name: [(i, (test if name == "test" else train)[i]) for i in indices]
        for name, indices in split_indices().items()
    }
    rows = encode(task, parts)
    splits = [(s, i, pid, x.size(1)) for s, i, pid, x, _ in rows]
    if hashlib.sha256(json.dumps(splits).encode()).hexdigest() != SPLIT_SHA256:
        raise ValueError("Changed prompt manifest")
    longest = max(n for _, _, _, n in splits)
    if longest + args.max_tokens + max(VERIFY_SIZES) > CAPACITY:
        raise ValueError("Insufficient cache capacity for padded verification")
    print(f"Offline checks OK: {len(rows)} prompts, longest {longest}, cap {CAPACITY}")
    return task, rows, splits


def _graphs(decoder):
    """A new request may reset lengths but must not recapture a different graph."""
    ids = {}
    for role, cache in decoder._adaptive_tridecoding_caches.items():
        g = cache._graph_runner
        if (
            g is None
            or g.graph is None
            or set(g.verify_graphs) != VERIFY_SIZES
            or g.capture_count != len(VERIFY_SIZES) + 1
            or g.max_len != CAPACITY
            or g.nnz != cache.debug_state()["tracked_seq_len"]
        ):
            raise RuntimeError(f"Invalid CUDA Graph state: {role}")
        ids[role] = id(g)
    return ids


@torch.no_grad()
def measure(decoder, x, plan, *, audit=False):
    caches = decoder._acquire_three_layer_caches(
        "_adaptive_tridecoding_caches",
        graph_mode_cache_kwargs(decoder.args, cap=2 * WINDOW + 4),
        TOPK,
        cache_kwargs={"max_length": CAPACITY},
    )
    if any(c.current_length for c in caches.values()):
        raise RuntimeError("Nonempty request cache")
    target = caches["target"]
    start, first, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    sync = []

    def mark(role, phase):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        sync.append((role, phase, event))

    torch.cuda.synchronize()
    t0 = perf_counter()
    start.record()
    seq, rounds = decode_plan(
        decoder,
        x,
        caches,
        plan.routes,
        window=plan.window,
        on_first=first.record,
        on_sync=mark,
    )
    end.record()
    torch.cuda.synchronize()
    elapsed = perf_counter() - t0
    markers = [(k, m) for r in rounds for k in r["catchup"] for m in ("start", "end")]
    if [(k, m) for k, m, _ in sync] != markers:
        raise RuntimeError("Incomplete catch-up timing")
    sync_ms = sum(
        sync[i][2].elapsed_time(sync[i + 1][2]) for i in range(0, len(sync), 2)
    )
    n = x.size(1)
    ids = seq[0, n:].tolist()
    if target.current_length != seq.size(1) - 1 or any(
        c.current_length > target.current_length for c in caches.values()
    ):
        raise RuntimeError("Incorrect cache endpoint")
    argmax = target.logits_history[0, n - 1 : target.current_length].argmax(-1).tolist()
    if not 0 < len(ids) <= decoder.args.max_tokens or ids != argmax:
        raise RuntimeError("Committed IDs disagree with verifier")
    if audit:
        # Destroy the completed target cache only AFTER reading its true argmax.
        for fill in (0, 1):
            logits = replay(target, x.to(target.device), ids, rounds, fill)
            if logits.argmax(-1).tolist() != ids:
                raise RuntimeError(f"Verifier replay differs: {plan.name}, {fill=}")
    return dict(
        plan=plan.name,
        gen_ids=ids,
        argmax=argmax,
        rounds=rounds,
        time=elapsed,
        computation_time=start.elapsed_time(end) / 1000,
        first_compute_s=start.elapsed_time(first) / 1000,
        sync_s=sync_ms / 1000,
    )


def warmup(decoder, rows):
    x = rows[0][3]
    full = measure(decoder, x, plans("smoke")[0])
    graphs = _graphs(decoder)
    native = check_native(decoder, x, full)
    # Also try the longest prefix and a warm re-entry for each suspended role.
    longest = max(rows, key=lambda row: row[3].size(1))[3]
    checks = list(plans("smoke"))
    for short in ("end_cloud", "edge_cloud"):
        checks.append(Plan(f"resume-{short}", ("full", short, "full"), WINDOW))
    for plan in checks:
        result = measure(decoder, longest, plan, audit=True)
        if len(result["rounds"]) < len(plan.routes) or _graphs(decoder) != graphs:
            raise RuntimeError(f"Incomplete stress check or recapture: {plan.name}")
    print(
        "Native warmup, longest prompt and both replay fills passed",
        gpu_stats(),
        flush=True,
    )
    return graphs, native


def run_suite(suite, root, decoder, task, rows, meta, graphs):
    from tools.cee_phase1_report import make_report

    count, repeats = dimensions(suite)
    design = plans(suite)
    tests = [r for r in rows if r[0] == "test"][:count]
    manifest = dict(meta, suite=suite, plans=[asdict(p) for p in design])
    root.mkdir(exist_ok=False)
    (root / "inputs.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    seed_everything(decoder.args.seed)
    with (root / "rows.jsonl").open("x") as stream:
        for repeat in range(1, repeats + 1):
            order = design if repeat == 1 else design[::-1]
            for _, index, pid, x, gold in tests:
                for p in order:
                    row = measure(decoder, x, p, audit=suite == "smoke")
                    if _graphs(decoder) != graphs:
                        raise RuntimeError("Unexpected graph recapture")
                    if suite == "smoke" and len(row["rounds"]) < len(p.routes):
                        raise RuntimeError(f"Smoke did not exercise {p.name}")
                    text = task.tokenizer.decode(
                        row["gen_ids"], skip_special_tokens=True
                    )
                    row.update(
                        repeat=repeat,
                        index=index,
                        prompt_id=pid,
                        correct=task.is_correct(text.strip(), gold),
                    )
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(suite, repeat, index, "complete", flush=True)
    (root / "peak.json").write_text(json.dumps(gpu_stats(), indent=2))
    report = make_report(root)
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"Validated {suite}: {count * repeats * len(design)} requests", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="GSM8K Arrow directory"
    )
    parser.add_argument("--suite", choices=("check", "smoke", "full"), default="check")
    parser.add_argument("--out", type=Path, help="new output directory (GPU only)")
    opt = parser.parse_args()
    gpu = opt.suite != "check"
    if gpu != (opt.out is not None) or (gpu and opt.out.exists()):
        parser.error("GPU suites require a new --out; omit it for CPU check")
    if any(
        v and (k.endswith("_TRACE") or k == "ARP_CALIB_MAP")
        for k, v in os.environ.items()
    ):
        parser.error("Unset tracing and calibration overrides")
    args, argv = arguments(opt.out or Path("cee-phase1-check"))
    task, rows, splits = prepare(args, opt.data)
    if not gpu:
        return
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        parser.error("Expose one idle BF16 GPU")
    if torch.cuda.mem_get_info()[0] < 22 * 2**30:
        parser.error("Need at least 22 GiB free before loading models")
    opt.out.mkdir(parents=True, exist_ok=False)
    seed_everything(args.seed)
    decoder = ModelStore().new_decoder(args, "gsm8k")
    graphs, native = warmup(decoder, rows)
    meta = dict(
        splits=splits,
        argv=argv,
        topk=TOPK,
        capacity=CAPACITY,
        native_check=native,
        trace_sha256=TRACE_SHA256,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        source_sha256={
            p.name: digest(p)
            for p in map(
                Path,
                (
                    __file__,
                    "tools/cee_phase1_plan.py",
                    "tools/cee_routes.py",
                    "tools/cee_route_cost.py",
                    "tools/cee_phase1_report.py",
                ),
            )
        },
    )
    # Never enter the timed sweep unless all six changes and the report pass.
    run_suite("smoke", opt.out / "smoke", decoder, task, rows, meta, graphs)
    if opt.suite == "full":
        run_suite("full", opt.out / "full", decoder, task, rows, meta, graphs)


if __name__ == "__main__":
    main()
