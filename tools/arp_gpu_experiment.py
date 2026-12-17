"""Single-GPU Qwen1.5 experiment. Run one arm at a time from the repo root."""

import argparse
import hashlib
import json
import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from datasets import load_dataset

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.decoder import ModelStore
from eval.eval_gsm8k import Gsm8kTask
from eval.runner import EvaluationRun
from src.utils import parse_arguments, seed_everything

TRAIN, VALID, TEST = 128, 32, 32
HEADS = Path("src/SpecDec_pp/checkpoints/acc_head")
LITTLE = "qwen1.5-0.5b-chat--to--qwen1.5-1.8b-chat"
MAIN = "qwen1.5-1.8b-chat--to--qwen1.5-7b-chat"


def arguments(opt):
    mode = "target_only" if opt.arm == "target" else "adaptive_tridecoding"
    argv = ["--exp_name", str(opt.out), "--eval_mode", mode]
    argv += "--temp 0 --seed 1234 --num_shots 3 --max_tokens 128".split()
    argv += "--gamma1 5 --gamma2 5".split()
    n = TRAIN + VALID if opt.arm == "collect" else TEST
    seed = 20261213 if opt.arm == "collect" else 1241
    argv += ["--eval_data_num", str(n), "--random_sample", "--sample_seed", str(seed)]
    argv += "--model_source local --model_dtype bf16 --num_samples_per_task 1".split()
    for role, size in (("little", "0.5"), ("draft", "1.8"), ("target", "7")):
        argv += [f"--{role}_model", f"models/Qwen/Qwen1.5-{size}B-Chat"]
        argv += [f"--{role}_quantization", "none"]
    if opt.arm != "target":
        argv += "--protocol honest --edge_end_bandwidth 563".split()
        argv += "--edge_cloud_bandwidth 20 --cloud_end_bandwidth 20".split()
        argv += "--min_bandwidth_mbps 2 --comm_bw_model fluid".split()
        argv += "--ntt_ms_edge_cloud 50 --ntt_ms_edge_end 0.317".split()
        bw, latency = ("linear", "linear") if opt.legacy_linear else ("log", "centi")
        argv += ["--state_bw_scaling", bw, "--state_latency_scaling", latency]
        argv += "--batch_delay 0.05 --transfer_top_k 300".split()
        argv += "--small_draft_threshold 0.6 --draft_target_threshold 0.7".split()
        argv += (
            "--use_rl_adapter --disable_rl_update --arp_stop_mode cumulative".split()
        )
        argv += [
            "--small_draft_acc_head_path",
            str(HEADS / LITTLE / "exp-weight-layer3"),
        ]
        argv += [
            "--draft_target_acc_head_path",
            str(HEADS / MAIN / "exp-weight6-layer3"),
        ]
        for role, pair in (("main", MAIN), ("little", LITTLE)):
            ckpt = Path("checkpoints/rl") / role / pair / "latest.pth"
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
            argv += [
                f"--{role}_rl_path",
                str(ckpt),
                f"--{role}_rl_best_path",
                str(ckpt),
            ]
        argv += ["--arp_predictor", str(opt.predictor) if opt.predictor else "head"]
        if not opt.eager:
            argv += ["--use_cuda_graph"]
    args = parse_arguments(argv)
    if args.use_stochastic_comm or args.use_precise or args.temp != 0:
        raise ValueError("Expected fixed-bandwidth greedy protocol")
    args.probe_cache_max_length = opt.capacity
    return args, argv


def split_data():
    train, test = (load_dataset("gsm8k", "main", split=k) for k in ("train", "test"))
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError("Unexpected GSM8K splits")
    ids = random.Random(20261213).sample(range(len(train)), TRAIN + VALID + 1)
    test_ids = random.Random(1241).sample(range(len(test)), TEST)
    if set(test_ids) & set(random.Random(1234).sample(range(len(test)), 80)):
        raise ValueError("Test rows overlap with historical demo")
    parts = {
        "warmup": [(ids[0], train[ids[0]])],
        "train": [(i, train[i]) for i in ids[1 : TRAIN + 1]],
        "valid": [(i, train[i]) for i in ids[TRAIN + 1 :]],
        "test": [(i, test[i]) for i in test_ids],
    }
    questions = [d["question"] for part in parts.values() for _, d in part]
    if len(set(questions)) != len(questions):
        raise ValueError("Duplicate question across splits")
    return parts


def encode(task, parts):
    rows = []
    for name, samples in parts.items():
        for i, datum in samples:
            x = task._encode(task.preprocess(datum["question"]))
            digest = hashlib.sha256(x[0].numpy().astype("<i8").tobytes()).hexdigest()
            rows.append((name, i, digest, x, datum["answer"]))
    if len({r[2] for r in rows}) != len(rows):
        raise ValueError("Duplicate encoded prompt")
    return rows


def gpu_stats():
    return {
        "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "free_mib": torch.cuda.mem_get_info()[0] / 2**20,
    }


def verifier_rows(decoder, prompt_len, generated):
    """Read committed target rows after rollback. This is NOT a timing run."""
    cache = decoder._adaptive_tridecoding_caches["target"]
    start = prompt_len - 1
    logits = cache.logits_history[0, start : start + len(generated)]
    if logits.shape[0] != len(generated):
        raise ValueError("incomplete committed verifier history")
    values, indices = logits.topk(2)
    # argmax uses the first tied ID; topk does not guarantee stable tie order.
    winner = logits.argmax(-1)
    other = torch.where(indices[:, 0] == winner, indices[:, 1], indices[:, 0])
    gaps = values[:, 0].float() - values[:, 1].float()
    return {"argmax": winner.tolist(), "other": other.tolist(), "gap": gaps.tolist()}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["collect", "head", "fit", "target"])
    parser.add_argument("--predictor", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--capacity", type=int, default=608)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--audit-target", action="store_true")
    parser.add_argument(
        "--legacy-linear",
        action="store_true",
        help="reproduce linear/linear RL state scaling instead of v3 log/centi",
    )
    return parser


def main():
    parser = build_parser()
    opt = parser.parse_args()
    if opt.audit_target and (opt.eager or opt.arm not in ("head", "fit")):
        parser.error("--audit-target requires a graph-backed head or fit run")
    if (opt.arm == "fit") != bool(opt.predictor):
        parser.error("only the fit arm requires --predictor")
    if torch.cuda.device_count() != 1:
        parser.error("expose exactly one free GPU via CUDA_VISIBLE_DEVICES")
    if any(
        v and (k.endswith("_TRACE") or k == "ARP_CALIB_MAP")
        for k, v in os.environ.items()
    ):
        parser.error("unset external tracing and calibration before starting")
    opt.out = opt.out.resolve()
    opt.out.mkdir(parents=True, exist_ok=False)
    args, argv = arguments(opt)
    parts = split_data()
    if opt.arm == "collect":
        os.environ["ARP_FIT_TRACE"] = str(opt.out / "warmup.jsonl")
    decoder = ModelStore().new_decoder(args, "gsm8k")
    task = Gsm8kTask(args, decoder.tokenizer)
    rows = encode(task, parts)
    longest = max(x.size(1) for _, _, _, x, _ in rows)
    print(f"max={longest}, cap={opt.capacity}, gpu={torch.cuda.get_device_name()}")
    if longest + args.max_tokens + 16 > opt.capacity:
        raise ValueError("increase the common history capacity before running")
    agents = []
    if opt.arm != "target":
        for policy, adapter in (
            (decoder.little_rl_adapter, decoder.small_draft_adapter),
            (decoder.rl_adapter, decoder.draft_target_adapter),
        ):
            if policy.gamma_dim != 1 or not args.disable_rl_update:
                raise ValueError("expected fixed-window frozen policies")
            agents.append(
                (policy, adapter, policy.state_history.copy(), adapter.threshold)
            )
    meta = {
        "argv": argv,
        "arm": opt.arm,
        "audit_target": opt.audit_target,
        "capacity": opt.capacity,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "max_prompt": longest,
        "splits": [(s, i, p, int(x.size(1))) for s, i, p, x, _ in rows],
    }
    (opt.out / "inputs.json").write_text(json.dumps(meta, indent=2))
    with ExitStack() as stack:
        run = EvaluationRun(decoder, opt.out / "rows.jsonl", stack)
        seed_everything(args.seed)
        run.generate(rows[0][3], record=False)
        for policy, adapter, history, threshold in agents:
            policy.state_history = history
            adapter.threshold = threshold
            adapter.reset_step()
        seed_everything(args.seed)
        print("warmup complete", gpu_stats(), flush=True)
        if args.use_cuda_graph:
            caches = decoder._adaptive_tridecoding_caches
            if not all(c._graph_runner.graph is not None for c in caches.values()):
                raise RuntimeError("Not all graphs were captured")
        wanted = {"train", "valid"} if opt.arm == "collect" else {"test"}
        for s, i, pid, x, gold in rows:
            if s not in wanted:
                continue
            if opt.arm == "collect":
                os.environ["ARP_FIT_TRACE"] = str(opt.out / f"{s}.jsonl")
            output, metrics, elapsed = run.generate(x)
            ids = output[0, x.size(1) :].tolist()
            if len(ids) != metrics["generated_tokens"]:
                raise ValueError("Unexpected token count")
            text = decoder.tokenizer.decode(ids, skip_special_tokens=True).strip()
            row = {
                "split": s,
                "index": i,
                "prompt_id": pid,
                "gen_ids": ids,
                "correct": task.is_correct(text, gold),
                "time": elapsed,
            }
            if opt.audit_target:
                row["verifier"] = verifier_rows(decoder, x.size(1), ids)
            row.update({k: v for k, v in metrics.items() if type(v) in (int, float)})
            run.write(row)
            if run.measured_decodes % 8 == 0 or run.measured_decodes == 1:
                print(
                    f"{opt.arm} {s}: {run.measured_decodes}, last={elapsed:.3f}s",
                    gpu_stats(),
                    flush=True,
                )
        summary = decoder.metrics_dumper.get_save_dict(run.metrics)
        summary.update(peak=gpu_stats(), rows=run.measured_decodes)
        (opt.out / "metrics.json").write_text(json.dumps(summary, indent=2))
        print("complete", opt.arm, run.measured_decodes, gpu_stats(), flush=True)


if __name__ == "__main__":
    main()
