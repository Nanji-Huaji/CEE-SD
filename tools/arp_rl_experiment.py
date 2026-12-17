"""Isolated Qwen1.5 DDQN retraining and frozen WAN20 evaluation on GSM8K."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.decoder import ModelStore
from eval.eval_gsm8k import Gsm8kTask
from eval.runner import EvaluationRun
from src.rl_agent_registry import DEFAULT_TOPK_CANDIDATES
from src.utils import parse_arguments, seed_everything
from tools.arp_gpu_experiment import (
    HEADS,
    LITTLE,
    MAIN,
    encode,
    gpu_stats,
    verifier_rows,
)
from tools.cee_credit import COMMITTED, FULL_MIXED, RoundCredit, compute_costs

PAIRS = {"main": MAIN, "little": LITTLE}
FIXED_K = (1, 32, 128)
THRESHOLDS = {
    "main": [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.99],
    "little": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
}
V3 = {
    "main": "719cac1624b05accc96ba3291f730b605da02b2c017a6fdbda9d57ef5148e5db",
    "little": "e8defeec93bdec4004058352f21c50eae7db1b76e78d27aead0380f501cd8900",
}
PREDICTOR = Path("configs/arp/qwen15-greedy-v2.json")
TRACE = Path(
    "data/sigcomm-5gmemu-5g-mmWave-uplink-data/throughput/static/5g/away_p1.list"
)
COST = Path("configs/compute_cost_model_qwen15_orin4090.json")
LEGACY_COST = Path("configs/compute_cost_model_qwen15.json")
CAPACITY = 608
TRAIN, TEST = 400, 32


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_indices():
    # Reserve all ARP fit/validation/warmup prompts and the historical evaluations.
    used = set(random.Random(20261213).sample(range(7473), 161))
    tr = random.Random(20261214).sample(
        [i for i in range(7473) if i not in used], TRAIN + 1
    )
    old = set(random.Random(1234).sample(range(1319), 80))
    old.update(random.Random(1241).sample(range(1319), 32))
    te = random.Random(1242).sample([i for i in range(400, 1319) if i not in old], TEST)
    return {"warmup": tr[:1], "train": tr[1:], "test": te}


def prompts(task):
    train, test = (load_dataset("gsm8k", "main", split=k) for k in ("train", "test"))
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError("Unexpected GSM8K splits")
    parts = {
        name: [(i, (test if name == "test" else train)[i]) for i in indices]
        for name, indices in split_indices().items()
    }
    rows = encode(task, parts)
    splits = [(s, i, p, x.size(1)) for s, i, p, x, _ in rows]
    # Also pins task formatting, tokenizer, order, and the disjoint prompt IDs.
    if hashlib.sha256(json.dumps(splits).encode()).hexdigest() != (
        "052c2baaa0d61e163ff3340f60b8d03cdc4153f3b6861ce6c0b89795a9d7e59c"
    ):
        raise ValueError("GSM8K prompt manifest changed; recheck splits and capacity")
    return rows, splits


class _PolicyView:
    """Forward decoder reads and its per-request acceptance reset to the policy."""

    def __init__(self, policy):
        self.policy = policy

    def __getattr__(self, name):
        return getattr(self.policy, name)

    @property
    def acceptance_ema(self):
        return self.policy.acceptance_ema

    @acceptance_ema.setter
    def acceptance_ema(self, value):
        self.policy.acceptance_ema = value


class FixedTransfer(_PolicyView):
    """Frozen ablation: keep the unconstrained joint argmax, replace only wire k."""

    def __init__(self, policy, k):
        if not policy.frozen or k not in FIXED_K:
            raise ValueError("Expected a frozen policy and a supported transfer k")
        super().__init__(policy)
        self.k = k

    def select_config(self, *args, **kwargs):
        _, threshold = self.policy.select_config(*args, **kwargs)
        return self.k, threshold


class NextDraft(_PolicyView):
    """Reproduce pre-reply training, pairing actions with the next draft only."""

    def __init__(self, policy):
        if policy.frozen or not policy.arp_summary or policy.gamma_dim != 1:
            raise ValueError("Expected a trainable fixed-window summary agent")
        super().__init__(policy)
        self.episode = []

    def step(self, reward):
        # Do not call policy.step: its same-round flush would double-store.
        p = self.policy
        if (
            p.last_reward is not None
            or p.last_state_seq is None
            or p.last_action is None
        ):
            raise RuntimeError("Expected one fresh action before verification")
        if not math.isfinite(reward) or not np.isfinite(p.last_state_seq).all():
            raise ValueError("Non-finite DDQN observation or reward")
        self.episode.append((p.last_state_seq, p.last_action, reward))
        p.last_state_seq = p.last_action = None

    def save(self, current_tps=None):
        for i, (state, action, _) in enumerate(self.episode[:-1]):
            next_state, _, reward = self.episode[i + 1]
            self.agent.store_transition(
                state, action, reward, next_state, done=i + 2 == len(self.episode)
            )
            self.agent.update()
        self.episode.clear()
        self.policy.save(current_tps)


def checkpoint(root, role):
    return root / role / PAIRS[role] / "latest.pth"


def arguments(
    arm,
    out,
    trained=None,
    *,
    credit=COMMITTED,
    compute_cost_json=None,
    legacy_joint=False,
    fixed_k=None,
):
    training = arm == "train"
    if arm not in ("train", "v3", "new") or (arm == "new") != (trained is not None):
        raise ValueError("Only the new arm requires --trained TRAIN_RUN_DIR")
    if legacy_joint and (not training or credit != COMMITTED):
        raise ValueError("--legacy-joint requires committed-credit training")
    threshold_only = training and credit == COMMITTED and not legacy_joint
    if trained is not None:
        saved = json.loads((trained / "metrics.json").read_text())["policies"]
        # Older metrics have no grid. They used joint heads and started at 300.
        threshold_only = saved["main"].get("topk_candidates") == [1]
        expected = [1] if threshold_only else DEFAULT_TOPK_CANDIDATES
        for role in PAIRS:
            grid = saved[role].get("topk_candidates", DEFAULT_TOPK_CANDIDATES)
            if grid != expected or any(type(k) is not int for k in grid):
                raise ValueError("Inconsistent or unsupported top-k grids")
    if fixed_k is not None and (training or fixed_k not in FIXED_K):
        raise ValueError("--fixed-k requires frozen evaluation with k=1, 32 or 128")
    initial_k = fixed_k if fixed_k is not None else (1 if threshold_only else 300)
    argv = ["--exp_name", str(out), "--eval_mode", "adaptive_tridecoding"]
    argv += "--temp 0 --seed 1234 --num_shots 3 --max_tokens 128".split()
    argv += "--gamma1 5 --gamma2 5".split()
    argv += [
        "--eval_data_num",
        str(TRAIN if training else TEST),
        "--random_sample",
        "--sample_seed",
        "20261214" if training else "1242",
    ]
    argv += "--model_source local --model_dtype bf16".split()
    argv += "--num_samples_per_task 1 --use_cuda_graph".split()
    for role, size in (("little", "0.5"), ("draft", "1.8"), ("target", "7")):
        argv += [
            f"--{role}_model",
            f"models/Qwen/Qwen1.5-{size}B-Chat",
            f"--{role}_quantization",
            "none",
        ]
    argv += "--protocol honest --edge_end_bandwidth 563".split()
    argv += "--edge_cloud_bandwidth 20 --cloud_end_bandwidth 20".split()
    argv += "--min_bandwidth_mbps 2 --comm_bw_model fluid".split()
    argv += "--use_stochastic_comm --comm_trace_mode static".split()
    argv += "--ntt_ms_edge_cloud 50 --ntt_ms_edge_end 0.317".split()
    argv += ["--batch_delay", "0.05", "--transfer_top_k", str(initial_k)]
    argv += "--state_bw_scaling log --state_latency_scaling centi".split()
    argv += "--small_draft_threshold 0.6 --draft_target_threshold 0.7".split()
    argv += [
        "--small_draft_acc_head_path",
        str(HEADS / LITTLE / "exp-weight-layer3"),
        "--draft_target_acc_head_path",
        str(HEADS / MAIN / "exp-weight6-layer3"),
        "--arp_predictor",
        str(PREDICTOR),
        "--arp_stop_mode",
        "cumulative",
    ]
    argv += "--use_rl_adapter --rl_init_seed 73 --rl_action_space topk_thr".split()
    argv += "--rl_epsilon_decay 0.9997 --rl_buffer_size 20000".split()
    argv += ["--rl_threshold_candidates", ",".join(map(str, THRESHOLDS["main"]))]
    argv += "--rl_reward_mode lagrangian --rl_reward_lambda 33".split()
    argv += "--rl_compute_time_mode model --rl_charge_queue".split()
    argv += "--rl_comm_cost_mode nominal --rl_byte_price 0".split()
    cost = LEGACY_COST
    if training and credit == COMMITTED:
        cost = Path(compute_cost_json or COST)
        compute_costs(json.loads(cost.read_bytes()))
    elif compute_cost_json is not None:
        raise ValueError("Only committed-credit training accepts a price override")
    argv += ["--rl_compute_cost_json", str(cost)]
    if arm != "v3":
        argv += ["--rl_arp_summary"]
    if training:
        argv += [
            "--rl_init_strategy",
            "fresh",
            "--rl_output_dir",
            str(out / "policies"),
        ]
    else:
        argv += ["--rl_init_strategy", "resume", "--disable_rl_update"]
        source = trained / "policies" if trained else Path("checkpoints/rl")
        for role in PAIRS:
            # Load only a private copy, not a replay buffer or an alternative best.
            path = checkpoint(out / "policies", role)
            path.parent.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(checkpoint(source, role), path)
            expected = saved[role]["sha256"] if trained else V3[role]
            if digest(path) != expected:
                raise ValueError(f"Unexpected {arm} {role} checkpoint")
            argv += [
                f"--{role}_rl_path",
                str(path),
                f"--{role}_rl_best_path",
                str(path),
            ]
    args = parse_arguments(argv)
    args.probe_cache_max_length = CAPACITY
    args.rl_threshold_only = threshold_only
    return args, argv


def check_policy(policy, adapter, role, arm, out):
    summary = arm != "v3"
    path = checkpoint(out / "policies", role)
    grid = [1] if policy.args.rl_threshold_only else DEFAULT_TOPK_CANDIDATES
    if (
        Path(policy.model_path).resolve() != path.resolve()
        or policy.gamma_dim != 1
        or policy.arp_summary != summary
        or policy.feature_dim != (14 if summary else 10)
        or adapter.keep_head_feature == summary
        or policy.threshold_candidates != THRESHOLDS[role]
        or policy.topk_candidates != grid
        or policy.action_dim != len(grid) * len(THRESHOLDS[role])
    ):
        raise ValueError(f"Wrong {role} path, grid or observation schema")
    if arm == "train":
        if (
            policy.frozen
            or policy.agent.update_count
            or policy.agent.memory
            or path.exists()
        ):
            raise ValueError("Expected fresh training with an empty replay buffer")
    elif policy.agent.update_count <= 0:
        raise RuntimeError("Expected trained weights, not a random fallback")
    return policy.state_history.copy(), adapter.threshold


def reset_request(policy, adapter, initial):
    if any(
        x is not None
        for x in (policy.last_state_seq, policy.last_action, policy.last_reward)
    ):
        raise RuntimeError("Unsettled previous episode")
    history, threshold = initial
    policy.state_history = history.copy()
    policy.acceptance_ema = 0.5
    adapter.threshold = threshold
    adapter.reset_step()


def audit_actions(policy, role, start, rounds):
    """Read this request's actual decisions, excluding any preheat or prior rows."""
    if policy._action_calls - start != rounds or not 0 < rounds <= len(
        policy._thr_hist
    ):
        raise RuntimeError(f"Incomplete {role} action history")
    actions = {
        "threshold": [
            policy.threshold_candidates[i] for i in list(policy._thr_hist)[-rounds:]
        ]
    }
    # CEE only applies the main agent's k. Retain the terminal decisions here;
    # the report drops unused terminal thresholds separately for each request.
    if role == "main":
        actions["topk"] = [
            policy.topk_candidates[i] for i in list(policy._topk_hist)[-rounds:]
        ]
        if isinstance(policy, FixedTransfer):
            actions["policy_topk"] = actions["topk"]
            actions["topk"] = [policy.k] * rounds
    return actions


def verify_checkpoint(policy, before, expected, original):
    path = Path(policy.model_path)
    sha = digest(path)
    if original and sha != original:
        raise RuntimeError("Frozen checkpoint changed on disk")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        data.get("topk_candidates") != policy.topk_candidates
        or data.get("threshold_candidates") != policy.threshold_candidates
    ):
        raise RuntimeError("Checkpoint action grid does not match the policy")
    if data["update_count"] != expected or policy.agent.update_count != expected:
        raise RuntimeError(
            f"Unexpected number of updates: {policy.agent.update_count} != {expected}"
        )
    for name in ("policy_net", "target_net"):
        for key, value in getattr(policy.agent, name).state_dict().items():
            if not torch.isfinite(value).all() or not torch.equal(
                data[name][key], value.cpu()
            ):
                raise RuntimeError(f"Invalid or changed parameter {name}.{key}")
    return dict(
        before=before,
        after=expected,
        sha256=sha,
        feature_dim=policy.feature_dim,
        topk_candidates=policy.topk_candidates,
        epsilon=data["epsilon"],
        init_seed=data["init_seed"],
    )


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["train", "v3", "new"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--audit-target", action="store_true")
    parser.add_argument(
        "--fixed-k",
        type=int,
        choices=FIXED_K,
        help="Frozen only: use k from round one without reselecting thresholds.",
    )
    parser.add_argument(
        "--legacy-joint",
        action="store_true",
        help="Replay committed-credit training with joint k/threshold actions.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--round-credit",
        dest="credit",
        action="store_const",
        const=COMMITTED,
        help="Train on committed tokens and complete round costs (default).",
    )
    modes.add_argument(
        "--legacy-credit",
        dest="credit",
        action="store_const",
        const="pre_reply",
        help="Reproduce the historical 400-prompt run (pre-reply, single-card costs).",
    )
    modes.add_argument(
        "--legacy-round-credit",
        dest="credit",
        action="store_const",
        const=FULL_MIXED,
        help="Reproduce the full_mixed experiment (formerly --round-credit).",
    )
    parser.add_argument(
        "--compute-cost-json",
        type=Path,
        help=f"Per-forward seconds for committed-credit training (default: {COST}).",
    )
    opt = parser.parse_args(argv)
    if opt.arm == "train":
        opt.credit = opt.credit or COMMITTED
        if opt.audit_target or opt.fixed_k is not None:
            parser.error("--audit-target and --fixed-k are for frozen runs only")
    elif opt.credit is not None:
        parser.error("credit flags are training-only")
    if opt.legacy_joint and opt.credit != COMMITTED:
        parser.error("--legacy-joint requires committed-credit training")
    if opt.compute_cost_json is not None and opt.credit != COMMITTED:
        parser.error("--compute-cost-json requires committed-credit training")
    return opt


def main():
    opt = parse_options()
    training = opt.arm == "train"
    round_credit = opt.credit in (COMMITTED, FULL_MIXED)
    if torch.cuda.device_count() != 1:
        raise SystemExit("expose one idle GPU")
    if any(
        v and (k.endswith("_TRACE") or k == "ARP_CALIB_MAP")
        for k, v in os.environ.items()
    ):
        raise SystemExit("unset tracing and calibration overrides")
    out = opt.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    args, argv = arguments(
        opt.arm,
        out,
        opt.trained,
        credit=opt.credit,
        compute_cost_json=opt.compute_cost_json,
        legacy_joint=opt.legacy_joint,
        fixed_k=opt.fixed_k,
    )
    cost = Path(args.rl_compute_cost_json)
    cost_data = cost.read_bytes()
    if opt.credit == COMMITTED:
        profile = json.loads(cost_data)
        (out / "compute_cost.json").write_bytes(cost_data)
    if (
        args.disable_rl_update == training
        or not args.use_stochastic_comm
        or args.temp != 0
    ):
        raise RuntimeError("Wrong learning, WAN20 or temperature setting")
    seed_everything(args.seed)
    decoder = ModelStore().new_decoder(args, "gsm8k")
    task = Gsm8kTask(args, decoder.tokenizer)
    rows, splits = prompts(task)
    longest = max(row[-1] for row in splits)
    if longest + args.max_tokens + 16 > CAPACITY:
        raise ValueError("Insufficient common history capacity for these prompts")
    # The generic GSM8K evaluator samples test. This driver uses prompts() only.
    measured_split = "train" if training else "test"
    meta = dict(
        arm=opt.arm,
        measured_split=measured_split,
        argv=argv,
        capacity=CAPACITY,
        splits=splits,
        audit_target=opt.audit_target,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        max_prompt=longest,
        inputs_sha256={
            str(PREDICTOR): digest(PREDICTOR),
            str(cost): hashlib.sha256(cost_data).hexdigest(),
            str(TRACE): digest(TRACE),
        },
    )
    if round_credit:
        meta["training_credit"] = opt.credit
    if opt.fixed_k is not None:
        meta["fixed_k"] = opt.fixed_k
    (out / "inputs.json").write_text(json.dumps(meta, indent=2))
    agents = {
        "main": (decoder.rl_adapter, decoder.draft_target_adapter),
        "little": (decoder.little_rl_adapter, decoder.small_draft_adapter),
    }
    initial, before, original = {}, {}, {}
    for role, (p, adapter) in agents.items():
        initial[role] = check_policy(p, adapter, role, opt.arm, out)
        if opt.credit == COMMITTED and p.reward_shaper.cfg.compute_cost_s != profile:
            raise RuntimeError(
                f"{role} compute costs differ from the training snapshot"
            )
        before[role] = p.agent.update_count
        original[role] = None if training else digest(Path(p.model_path))
        p.frozen = True
    if opt.fixed_k is not None:
        decoder.rl_adapter = FixedTransfer(decoder.rl_adapter, opt.fixed_k)
    with ExitStack() as stack:
        run = EvaluationRun(decoder, out / "rows.jsonl", stack)
        args.disable_rl_update = True
        run.generate(rows[0][3], record=False)
        if not all(
            c._graph_runner.graph is not None
            for c in decoder._adaptive_tridecoding_caches.values()
        ):
            raise RuntimeError("Missing CUDA graph")
        for role, (p, _) in agents.items():
            if (
                p.agent.update_count != before[role]
                or p.agent.memory
                or (training and Path(p.model_path).exists())
            ):
                raise RuntimeError("Warmup changed a policy")
        if training:
            args.disable_rl_update = False
            for p, _ in agents.values():
                p.frozen = False
            if not round_credit:
                decoder.rl_adapter = NextDraft(decoder.rl_adapter)
                decoder.little_rl_adapter = NextDraft(decoder.little_rl_adapter)
        print("warmup complete", gpu_stats(), flush=True)
        seed_everything(args.seed)
        transitions = dict.fromkeys(PAIRS, 0)
        for s, i, pid, x, gold in rows:
            if s != measured_split:
                continue
            for role, (p, adapter) in agents.items():
                reset_request(p, adapter, initial[role])
            if opt.audit_target:
                starts = {r: p._action_calls for r, (p, _) in agents.items()}
            credit = (
                RoundCredit(
                    decoder.rl_adapter, decoder.little_rl_adapter, mode=opt.credit
                )
                if round_credit
                else None
            )
            output, metrics, elapsed = run.generate(x, _round_credit=credit)
            ids = output[0, x.size(1) :].tolist()
            if (
                len(ids) != metrics["generated_tokens"]
                or not 0 < len(ids) <= args.max_tokens
                or (
                    opt.credit == COMMITTED
                    and credit.totals["committed_tokens"] != len(ids)
                )
            ):
                raise RuntimeError("Unexpected token count")
            for role in PAIRS:
                # The final threshold is never used. Only a joint Main action
                # can still affect the final rejection reply.
                dropped = 0 if credit and credit.learn_k and role == "main" else 1
                transitions[role] += metrics["target_forward_times"] - dropped
            steps = {r: p.agent.update_count for r, (p, _) in agents.items()}
            expected = {
                r: max(0, transitions[r] - p.agent.batch_size + 1)
                if training
                else before[r]
                for r, (p, _) in agents.items()
            }
            if steps != expected:
                raise RuntimeError(
                    f"DDQN update count mismatch: {steps}, expected {expected}"
                )
            text = decoder.tokenizer.decode(ids, skip_special_tokens=True).strip()
            row = dict(
                split=s,
                index=i,
                prompt_id=pid,
                gen_ids=ids,
                time=elapsed,
                updates=steps,
                correct=task.is_correct(text, gold),
            )
            if credit:
                row["credit"] = credit.totals
            if opt.audit_target:
                row["verifier"] = verifier_rows(decoder, x.size(1), ids)
                rounds = metrics["target_forward_times"]
                row["actions"] = {
                    "main": audit_actions(
                        decoder.rl_adapter, "main", starts["main"], rounds
                    ),
                    "little": audit_actions(
                        decoder.little_rl_adapter, "little", starts["little"], rounds
                    ),
                }
            # CEE's throughput uses simulated wall_time. Only time is the
            # synchronized local duration (including training if enabled).
            row.update({k: v for k, v in metrics.items() if type(v) in (int, float)})
            run.write(row)
            if run.measured_decodes % 8 == 0 or run.measured_decodes <= 2:
                print(
                    opt.arm,
                    run.measured_decodes,
                    steps,
                    f"{elapsed:.3f}s",
                    gpu_stats(),
                    flush=True,
                )
        summary = decoder.metrics_dumper.get_save_dict(run.metrics)
        summary.update(
            peak=gpu_stats(),
            rows=run.measured_decodes,
            policies={
                r: verify_checkpoint(p, before[r], expected[r], original[r])
                for r, (p, _) in agents.items()
            },
        )
        if round_credit:
            summary["training_credit"] = opt.credit
        if opt.fixed_k is not None:
            summary["fixed_k"] = opt.fixed_k
        (out / "metrics.json").write_text(json.dumps(summary, indent=2))
        print(
            "complete", opt.arm, run.measured_decodes, summary["policies"], flush=True
        )


if __name__ == "__main__":
    main()
