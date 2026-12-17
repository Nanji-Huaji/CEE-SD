"""Paired greedy Qwen1.5 route measurements. Replay network costs outside the timer."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.decoder import ModelStore
from eval.eval_gsm8k import Gsm8kTask
from src.graph_decode import graph_mode_cache_kwargs
from src.utils import parse_arguments, seed_everything
from tools.arp_gpu_experiment import gpu_stats
from tools.arp_rl_experiment import CAPACITY, TRACE, digest, prompts
from tools.cee_routes import decode_route

ROUTES = ("full", "end_cloud", "edge_cloud")
WINDOW, TOPK = 5, 32


def arguments(out):
    # tridecoding loads all three models, but neither policy nor acceptance head.
    argv = ["--exp_name", str(out), "--eval_mode", "tridecoding"]
    argv += "--temp 0 --seed 1234 --num_shots 3 --max_tokens 128".split()
    argv += ["--gamma1", str(WINDOW), "--gamma2", str(WINDOW)]
    argv += "--model_source local --model_dtype bf16 --use_cuda_graph".split()
    argv += "--disable_rl_update --num_samples_per_task 1 --eval_data_num 32".split()
    for role, size in (("little", "0.5"), ("draft", "1.8"), ("target", "7")):
        argv += [f"--{role}_model", f"models/Qwen/Qwen1.5-{size}B-Chat"]
        argv += [f"--{role}_quantization", "none"]
    argv += "--protocol honest --use_stochastic_comm --comm_trace_mode static".split()
    argv += "--comm_bw_model fluid --min_bandwidth_mbps 2 --batch_delay 0.05".split()
    argv += "--edge_cloud_bandwidth 20 --edge_end_bandwidth 563".split()
    argv += ["--cloud_end_bandwidth", "20"]
    argv += "--ntt_ms_edge_cloud 50 --ntt_ms_edge_end 0.317".split()
    argv += ["--transfer_top_k", str(TOPK)]
    args = parse_arguments(argv)
    args.probe_cache_max_length = CAPACITY
    return args, argv


@torch.no_grad()
def measure(decoder, x, route):
    caches = decoder._acquire_three_layer_caches(
        "_adaptive_tridecoding_caches",
        graph_mode_cache_kwargs(decoder.args, cap=2 * WINDOW + 4),
        TOPK,
        cache_kwargs={"max_length": CAPACITY},
    )
    if any(cache.current_length for cache in caches.values()):
        raise RuntimeError("Nonempty request cache")
    start, first, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    torch.cuda.synchronize()
    t0 = perf_counter()
    start.record()
    seq, rounds = decode_route(
        decoder, x, caches, route, window=WINDOW, on_first=first.record
    )
    end.record()
    torch.cuda.synchronize()
    elapsed = perf_counter() - t0
    # Token and cache checks, CPU copies and all network simulation are untimed.
    n = x.size(1)
    ids = seq[0, n:].tolist()
    target = caches["target"]
    if target.current_length != n + len(ids) - 1:
        raise RuntimeError("Incorrect target endpoint")
    argmax = target.logits_history[0, n - 1 : n - 1 + len(ids)].argmax(-1).tolist()
    if not 0 < len(ids) <= decoder.args.max_tokens or ids != argmax:
        raise RuntimeError("Committed tokens disagree with their verifier")
    inactive = {"end_cloud": "draft", "edge_cloud": "little"}.get(route)
    if inactive and caches[inactive].current_length:
        raise RuntimeError("Inactive model was used")
    return dict(
        route=route,
        gen_ids=ids,
        argmax=argmax,
        rounds=rounds,
        time=elapsed,
        computation_time=start.elapsed_time(end) / 1000,
        first_compute_s=start.elapsed_time(first) / 1000,
    )


def check_native(decoder, x, row):
    """Match the repository's static three-tier decoder on the excluded warmup."""
    result, metrics = decoder.tridecoding(
        x,
        transfer_top_k=TOPK,
        use_stochastic_comm=True,
        ntt_ms_edge_cloud=50,
        ntt_ms_edge_end=0.317,
    )
    if result[0, x.size(1) :].tolist() != row["gen_ids"]:
        raise RuntimeError("Full route diverged from native static warmup")
    rounds = row["rounds"]
    expected = {"target_forward_times": len(rounds)}
    for key, name in [
        ("little_generated_tokens", "inner"),
        ("little_accepted_tokens", "inner_accepted"),
        ("draft_generated_tokens", "outer"),
        ("draft_accepted_tokens", "outer_accepted"),
    ]:
        expected[key] = sum(r[name] for r in rounds)
    if any(metrics[k] != v for k, v in expected.items()):
        raise RuntimeError(
            "Full route verification counts diverged from native static warmup"
        )
    return {
        **expected,
        "native_edge_cloud_bytes": metrics["edge_cloud_data_bytes"],
        "native_edge_end_bytes": metrics["edge_end_data_bytes"],
        "rounds": rounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out.resolve()
    if torch.cuda.device_count() != 1 or any(
        v and (k.endswith("_TRACE") or k == "ARP_CALIB_MAP")
        for k, v in os.environ.items()
    ):
        parser.error("Expose one idle GPU and unset tracing/calibration overrides")
    out.mkdir(parents=True, exist_ok=False)
    args, argv = arguments(out)
    seed_everything(args.seed)
    decoder = ModelStore().new_decoder(args, "gsm8k")
    task = Gsm8kTask(args, decoder.tokenizer)
    rows, splits = prompts(task)
    if max(n for _, _, _, n in splits) + args.max_tokens + 16 > CAPACITY:
        raise ValueError("Insufficient prompt capacity")
    x = rows[0][3]
    warmup = {r: measure(decoder, x, r) for r in ROUTES}
    native = check_native(decoder, x, warmup["full"])
    if not all(
        c._graph_runner.graph is not None
        for c in decoder._adaptive_tridecoding_caches.values()
    ):
        raise RuntimeError("Expected graph replay for all three models")
    meta = dict(
        splits=splits,
        argv=argv,
        window=WINDOW,
        topk=TOPK,
        capacity=CAPACITY,
        trace_sha256=digest(TRACE),
        native_check=native,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    (out / "inputs.json").write_text(json.dumps(meta, indent=2))
    seed_everything(args.seed)
    print("Checked native warmup", gpu_stats(), flush=True)
    with (out / "rows.jsonl").open("x") as stream:
        for repeat, order in enumerate((ROUTES, ROUTES[::-1]), 1):
            for split, i, pid, x, gold in rows:
                if split != "test":
                    continue
                for route in order:
                    row = measure(decoder, x, route)
                    text = decoder.tokenizer.decode(
                        row["gen_ids"], skip_special_tokens=True
                    ).strip()
                    row.update(
                        repeat=repeat,
                        index=i,
                        prompt_id=pid,
                        correct=task.is_correct(text, gold),
                    )
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(f"Pass {repeat} finished test {i}", flush=True)
    stats = gpu_stats()
    (out / "peak.json").write_text(json.dumps(stats, indent=2))
    print("Completed both passes", stats, flush=True)


if __name__ == "__main__":
    main()
