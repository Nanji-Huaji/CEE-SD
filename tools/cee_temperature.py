"""Isolated single-GPU CEE temperature experiments. Run from the repository root."""

import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil
import sys
from contextlib import ExitStack

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.decoder import ModelStore
from eval.eval_gsm8k import Gsm8kTask
from eval.runner import EvaluationRun
from src.baselines.runtime import _validate_arp_options
from src.arp_predictor import model_pair
from src.baselines.cee import _append_arp_trace
from src.sampling_arp import INPUTS
from tools.fit_sampling_arp import fit
from src.utils import parse_arguments, seed_everything
from tools import arp_rl_experiment as old
from tools.arp_gpu_experiment import HEADS, LITTLE, MAIN, encode, gpu_stats

TEMPS = (0., .2, .5, .7, 1.)
UNSEEN = (.3, .6, .8)
CAPACITY = 704
SPLIT_SEED = 20261215
V3_ARMS = ('v3', 'v3cal')
RL_ARMS = (*V3_ARMS, 'train', 'new')
TEST_ARMS = ('fixed', 'v3', 'calibrated', 'v3cal', 'new')
ARMS = (('fixed', 'token_match'), ('v3', 'rejection'),
        ('fixed', 'rejection'), ('v3', 'token_match'))


def split_indices():
    """Reserve disjoint prompts, including previous experiments and warmup."""
    prior = old.split_indices()
    used = set(random.Random(20261213).sample(range(7473), 161))
    used.update(prior['warmup'] + prior['train'])
    ids = random.Random(SPLIT_SEED).sample(sorted(set(range(7473)) - used), 613)
    used = set(prior['test'])
    for seed, count in [(1234, 80), (1241, 32)]:
        used.update(random.Random(seed).sample(range(1319), count))
    test = random.Random(1243).sample(sorted(set(range(400, 1319)) - used), 24)
    return dict(warmup=ids[:1], pilot=ids[1:13], fit=ids[13:173],
                valid=ids[173:213], train=ids[213:], test=test)


def prompts(task):
    train, test = [load_dataset('gsm8k', 'main', split=s) for s in ('train', 'test')]
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError('Unexpected GSM8K revision')
    parts = {s: [(i, (test if s == 'test' else train)[i]) for i in idx]
             for s, idx in split_indices().items()}
    rows = encode(task, parts)
    manifest = [(s, i, pid, x.size(1)) for s, i, pid, x, _ in rows]
    longest = max(r[-1] for r in manifest)
    if longest + 128 + 16 > CAPACITY:
        raise ValueError(f'Increase history capacity: max prompt length {longest}')
    return {s: [r for r in rows if r[0] == s] for s in parts}, manifest


def seed_for(index, temp):
    return 10_000_000 + 100 * index + round(10 * temp)


def configure(out, arm, verification, temp, *, predictor=None, trained=None, network=None):
    # Rejection compares the production sparse proposal law, not a dense residual.
    # At T=0 the fixed arm uses k=1; the v3 arm keeps its historical k actions.
    k = 1 if (arm == 'fixed' and temp == 0) or arm in ('train', 'new', 'calibrated') else 300
    argv = ['--exp_name', str(out), '--eval_mode', 'adaptive_tridecoding',
            '--cee_verification', verification, '--temp', str(temp)]
    argv += '--seed 1234 --top_k 0 --top_p 0 --num_shots 3 --max_tokens 128'.split()
    argv += '--gamma1 5 --gamma2 5 --model_source local --model_dtype bf16'.split()
    argv += '--num_samples_per_task 1 --use_cuda_graph --protocol honest'.split()
    for role, size in [('little', '0.5'), ('draft', '1.8'), ('target', '7')]:
        argv += [f'--{role}_model', f'models/Qwen/Qwen1.5-{size}B-Chat',
                 f'--{role}_quantization', 'none']
    if network is None:
        argv += '--edge_end_bandwidth 563 --edge_cloud_bandwidth 20 --cloud_end_bandwidth 20'.split()
        argv += '--min_bandwidth_mbps 2 --comm_bw_model fluid --use_stochastic_comm --comm_trace_mode static'.split()
        argv += '--ntt_ms_edge_cloud 50 --ntt_ms_edge_end 0.317 --batch_delay 0.05'.split()
    else:
        argv += network.argv()
    argv += '--state_bw_scaling log --state_latency_scaling centi --arp_stop_mode cumulative'.split()
    argv += '--small_draft_threshold 0.6 --draft_target_threshold 0.7'.split()
    argv += ['--small_draft_acc_head_path', str(HEADS / LITTLE / 'exp-weight-layer3'),
             '--draft_target_acc_head_path', str(HEADS / MAIN / 'exp-weight6-layer3'),
             '--transfer_top_k', str(k), '--prob_payload_bits', '16',
             '--arp_predictor', str(predictor) if arm in ('train', 'calibrated', 'v3cal', 'new') else 'head']
    if arm != 'train':
        argv.append('--disable_rl_update')
    if arm in RL_ARMS:
        argv += '--use_rl_adapter --rl_init_seed 73 --rl_action_space topk_thr'.split()
        argv += ['--rl_threshold_candidates', ','.join(map(str, old.THRESHOLDS['main']))]
        if arm not in V3_ARMS:
            argv += '--rl_arp_summary --rl_epsilon_decay 0.9997 --rl_buffer_size 20000'.split()
            argv += '--rl_reward_mode lagrangian --rl_reward_lambda 33 --rl_compute_time_mode model'.split()
            argv += '--rl_charge_queue --rl_comm_cost_mode nominal --rl_byte_price 0'.split()
            argv += ['--rl_compute_cost_json', str(old.COST)]
        if arm == 'train':
            argv += ['--rl_init_strategy', 'fresh', '--rl_output_dir', str(out / 'policies')]
        else:
            argv += ['--rl_init_strategy', 'resume']
            source = Path('checkpoints/rl') if arm in V3_ARMS else trained / 'policies'
            expected = frozen_hashes(arm, trained, predictor)
            for role in old.PAIRS:
                src = old.checkpoint(source, role)
                path = old.checkpoint(out / arm / 'policies', role)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, path)
                if old.digest(path) != expected[role]:
                    raise RuntimeError(f'Wrong {arm} {role} checkpoint')
                argv += [f'--{role}_rl_path', str(path), f'--{role}_rl_best_path', str(path)]
    elif arm == 'trace':
        # Collect to the full depth instead of letting the old head censor
        # low-confidence proposals. Unreached rows are not negative labels.
        for flag in ('--small_draft_threshold', '--draft_target_threshold'):
            argv[argv.index(flag) + 1] = '1.0'
    elif arm not in ('fixed', 'calibrated'):
        raise ValueError(arm)
    args = parse_arguments(argv)
    args.probe_cache_max_length = CAPACITY
    _validate_arp_options(args)
    if network is not None:
        network.check_args(args)
    if not ((network is not None or args.use_stochastic_comm) and args.disable_rl_update == (arm != 'train')
            and args.temp == temp and args.use_rl_adapter == (arm in RL_ARMS)
            and args.comm_round_trip_mode == 'per_round'):
        raise RuntimeError('Incorrect experiment settings')
    return args, argv


def frozen_hashes(arm, trained, predictor):
    if arm in V3_ARMS:
        return old.V3
    record = json.loads((trained / 'metrics.json').read_bytes())
    run, = record['runs']
    if (record['stage'] != 'train' or record['predictor_sha256'] != old.digest(predictor)
            or run['rows'] != 400 or run['arm'] != 'train'):
        raise RuntimeError('Incomplete or mismatched temperature training run')
    return {s: policy['sha256'] for s, policy in run['policies'].items()}


def curriculum(n):
    # Eight independently shuffled passes. Each temperature block shares a
    # warm graph, but all blocks share the very same agents and replay buffers.
    if n % (8 * len(TEMPS)):
        raise ValueError('Unbalanced training size')
    rng = random.Random(SPLIT_SEED + 1)
    return [t for _ in range(8) for t in rng.sample(TEMPS, len(TEMPS))
            for _ in range(n // (8 * len(TEMPS)))]


@torch.no_grad()
def audit_target(cache, prompt_len, ids, seed, temp):
    """After timing: replay the final Target trajectory, independent of rounds.

    Use the exact batched verifier rows after rollback; BF16 computation may
    differ from running another forward with a different window shape. Build
    the output-position noise from scratch in increasing order, with no access
    to the sampler's cached pages, proposal lengths or agents.
    """
    start = prompt_len - 1
    source = cache.prob_history if temp else cache.logits_history
    rows = source[0, start:start + len(ids)]
    if len(rows) != len(ids):
        raise RuntimeError('Missing committed Target rows')
    cpu = torch.Generator(device='cpu').manual_seed(seed)
    nonce = int(torch.empty((), dtype=torch.long, device='cpu').random_(generator=cpu).item())
    actual, gaps = [], []
    for i, block in enumerate(rows.split(32)):
        scores = block.float()
        if temp:
            gen = torch.Generator(device=rows.device)
            gen.manual_seed((nonce + i * 0x9E3779B97F4A7C15) % (1 << 64))
            noise = torch.empty((32, rows.size(1)), device=rows.device, dtype=torch.float32)
            noise.exponential_(generator=gen).clamp_min_(torch.finfo(torch.float32).tiny)
            scores = (scores / scores.sum(1, keepdim=True)) / noise[:len(block)]
        actual.append(scores.argmax(1))
        top = scores.topk(2, dim=1).values
        gaps.append(top[:, 0] - top[:, 1])
    if torch.cat(actual).tolist() != ids:
        raise RuntimeError('A committed ID differs from its Target replay')
    return dict(verified=len(ids), score_gap=torch.cat(gaps).tolist())


class CalibrationTrace:
    """Only label positions the verifier reached, including the first mismatch."""

    def __init__(self, path, args, split, prompt_id):
        self.path = path
        self.meta = dict(split=split, prompt_id=prompt_id, verification=args.cee_verification,
                         top_k=args.top_k, top_p=args.top_p)
        self.pairs = {s: model_pair(args, s) for s in ('little', 'draft')}
        self.counts = dict.fromkeys(self.pairs, 0)

    def __call__(self, stage, adapter, count, offset, result):
        if count != len(adapter.step_samples) or result.skipped:
            raise RuntimeError('Inconsistent proposal trace')
        proposer, verifier = self.pairs[stage]
        rows = [dict(self.meta, proposer=proposer, verifier=verifier, arp=prob,
                     **dict(zip(INPUTS, features, strict=True)))
                for features, prob in zip(adapter.step_samples, adapter.step_acc_probs, strict=True)]
        _append_arp_trace(self.path, rows, stage, offset, result)
        self.counts[stage] += len(rows)


def measure(store, out, rows, warmup, arm, verification, temp, *, predictor=None, trained=None,
            network=None):
    training = arm == 'train'
    schedule = curriculum(len(rows)) if training else [temp] * len(rows)
    args, argv = configure(out, arm, verification, schedule[0], predictor=predictor, trained=trained,
                           network=network)
    seed_everything(args.seed)
    decoder = store.new_decoder(args, 'gsm8k')
    task = Gsm8kTask(args, decoder.tokenizer)
    agents = {}
    if arm == 'trace':
        for adapter in (decoder.small_draft_adapter, decoder.draft_target_adapter):
            if adapter.threshold != 1.0 or adapter.predictor is not None:
                raise ValueError('Need original heads with full-depth proposals')
            adapter.needs_sample = True
    initial, before, original = {}, {}, {}
    if args.use_rl_adapter:
        agents = {'main': (decoder.rl_adapter, decoder.draft_target_adapter),
                  'little': (decoder.little_rl_adapter, decoder.small_draft_adapter)}
        if not training:
            original = frozen_hashes(arm, trained, predictor)
    for role, (p, adapter) in agents.items():
        root = out if training else out / arm
        summary = arm not in V3_ARMS
        if (adapter.keep_head_feature != (arm == 'v3cal')
                or p.arp_summary != summary or p.temperature_state != summary
                or p.feature_dim != (16 if summary else 10)
                or bool(p.agent.update_count) == training or p.agent.memory
                or p.threshold_candidates != old.THRESHOLDS[role]
                or p.topk_candidates != ([1] if summary else old.DEFAULT_TOPK_CANDIDATES)
                or Path(p.model_path).resolve() != old.checkpoint(root / 'policies', role).resolve()):
            raise ValueError(f'Unexpected {arm} agent: {role}')
        if training and p.reward_shaper.cfg.compute_cost_s != json.loads(old.COST.read_bytes()):
            raise RuntimeError('Incorrect training compute profile')
        initial[role] = p.state_history.copy(), adapter.threshold
        before[role] = p.agent.update_count
    transitions, expected = 0, before.copy()
    with ExitStack() as stack:
        run = EvaluationRun(decoder, out / 'rows.jsonl', stack)
        last_temp = None
        for temp, (split, i, pid, x, gold) in zip(schedule, rows, strict=True):
            if temp != last_temp:
                args.temp = temp
                args.disable_rl_update = True
                for role, (p, adapter) in agents.items():
                    p.frozen = True
                    old.reset_request(p, adapter, initial[role])
                seed_everything(args.seed)
                run.generate(warmup[3], record=False)
                if not all(c._temperature == temp and c._graph_runner.graph is not None
                           for c in decoder._adaptive_tridecoding_caches.values()):
                    raise RuntimeError('CUDA graph warmup or temperature switch failed')
                for role, (p, _) in agents.items():
                    if (p.agent.update_count != expected[role] or len(p.agent.memory) != transitions
                            or p.args.temp != temp):
                        raise RuntimeError('Temperature switch altered policy or buffer')
                    p.frozen = not training
                args.disable_rl_update = not training
                last_temp = temp
            for role, (p, adapter) in agents.items():
                old.reset_request(p, adapter, initial[role])
            start = {r: p._action_calls for r, (p, _) in agents.items()}
            seed = seed_for(i, temp)
            seed_everything(seed)
            observer = (CalibrationTrace(out / 'trace.jsonl', args, split, pid)
                        if arm == 'trace' else None)
            credit = old.RoundCredit(decoder.rl_adapter, decoder.little_rl_adapter) if training else None
            output, metrics, elapsed = run.generate(x, _proposal_observer=observer, _round_credit=credit)
            if observer and any(n != 5 * metrics['target_forward_times'] for n in observer.counts.values()):
                raise RuntimeError('Calibration did not observe full depth')
            ids = output[0, x.size(1):].tolist()
            if len(ids) != metrics['generated_tokens'] or not 0 < len(ids) <= args.max_tokens:
                raise RuntimeError('Invalid output length')
            rounds = metrics['target_forward_times']
            actions = {r: old.audit_actions(p, r, start[r], rounds) for r, (p, _) in agents.items()}
            text = decoder.tokenizer.decode(ids, skip_special_tokens=True).strip()
            row = dict(split=split, index=i, prompt_id=pid, prompt_len=x.size(1), arm=arm,
                       verification=verification, temp=temp, repeat=1, seed=seed, gen_ids=ids,
                       time=elapsed, correct=task.is_correct(text, gold), actions=actions)
            row.update({k: v for k, v in metrics.items() if type(v) in (int, float)})
            if network is not None:
                row.update(network.audit(metrics, agents))
            if split == 'test' and verification == 'shared_match':
                row['target_audit'] = audit_target(
                    decoder._adaptive_tridecoding_caches['target'], x.size(1), ids, seed, temp
                )
            if training:
                if (credit.learn_k or credit.totals['reply_k_bytes'] or
                        credit.totals['committed_tokens'] != len(ids) or
                        credit.totals['main_bytes'] != row['edge_end_data_bytes'] + row['edge_cloud_data_bytes']
                        or abs(credit.totals['main_comm_s'] - row['communication_time']) > 1e-6):
                    raise RuntimeError('Reward disagrees with output or billed links')
                transitions += rounds - 1
                for role, (p, _) in agents.items():
                    expected[role] = max(0, transitions - p.agent.batch_size + 1)
                    if (p.agent.update_count != expected[role] or
                            abs(p.state_history[-1][-2] - temp) > 1e-6):
                        raise RuntimeError(f'Wrong state or DDQN update count: {role}')
                row.update(credit=credit.totals, updates=expected.copy())
            run.write(row)
            print('row', split, arm, verification, temp, i, rounds, len(ids), round(elapsed, 3), flush=True)
        policies = {r: old.verify_checkpoint(p, before[r], expected[r], original.get(r))
                    for r, (p, _) in agents.items()}
        return dict(argv=argv, arm=arm, verification=verification, temp=None if training else temp,
                    curriculum=schedule if training else None, transitions=transitions,
                    policies=policies, rows=run.measured_decodes, peak=gpu_stats())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preflight', 'pilot', 'coupling', 'calibrate', 'train', 'test', 'legacy'])
    parser.add_argument('--verification', choices=['token_match', 'shared_match'])
    parser.add_argument('--predictor', type=Path, help='Fitted sampling coefficients for train/test')
    parser.add_argument('--trained', type=Path, help='Completed train directory for test')
    parser.add_argument('--out', required=True, type=Path)
    opt = parser.parse_args()
    if any(v and (k.endswith('_TRACE') or k == 'ARP_CALIB_MAP') for k, v in os.environ.items()):
        raise RuntimeError('Disable trace overrides before measuring')
    if (opt.stage in ('train', 'test')) != bool(opt.predictor) or (opt.stage == 'test') != bool(opt.trained):
        parser.error('Supply --predictor only for train/test and --trained only for test')
    if opt.verification and opt.stage not in ('calibrate', 'train', 'test'):
        parser.error('The other stages have fixed verification protocols')
    if opt.predictor:
        spec = json.loads(opt.predictor.read_bytes())
        if any(spec['stages'][s]['temperatures'] != list(TEMPS) for s in ('little', 'draft')):
            parser.error('Expected a joint five-temperature calibration')
        if opt.verification and opt.verification != spec['verification']:
            parser.error('Verification must match fitted coefficients')
        opt.verification = spec['verification']
    out = opt.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    args, _ = configure(out, 'fixed', 'token_match', 0.)
    tok = AutoTokenizer.from_pretrained(args.target_model, local_files_only=True)
    rows, manifest = prompts(Gsm8kTask(args, tok))
    (out / 'splits.json').write_text(json.dumps(manifest, indent=1))
    print('splits', old.digest(out / 'splits.json'), {s: len(rr) for s, rr in rows.items()},
          'longest', max(r[-1] for r in manifest))
    if opt.stage == 'preflight':
        for arm, verification in ARMS:
            configure(out, arm, verification, 0.7)
        print('preflight complete')
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose one idle GPU')
    store, runs = ModelStore(), []
    arms = ARMS if opt.stage == 'pilot' else [('fixed', 'shared_match'), ('v3', 'shared_match')]
    if opt.stage == 'calibrate':
        if not opt.verification:
            parser.error('--verification required for calibration')
        arms = [('trace', opt.verification)]
    temperatures = TEMPS
    if opt.stage == 'train':
        arms = [('train', opt.verification)]
        temperatures = (None,)
    if opt.stage == 'test':
        if old.digest(opt.trained / 'splits.json') != old.digest(out / 'splits.json'):
            raise RuntimeError('Training and test split manifests disagree')
        frozen_hashes('new', opt.trained, opt.predictor)
        arms = [(a, opt.verification) for a in TEST_ARMS]
        temperatures = sorted(TEMPS + UNSEEN)
    if opt.stage == 'legacy':
        # Separate from the five ID-only arms: the legacy sampler consumes
        # different random draws. Pair on question/seed, not the sample path.
        arms = [('v3', 'rejection')]
        temperatures = sorted(TEMPS + UNSEEN)
    for j, temp in enumerate(temperatures):
        selected = rows['test'] if opt.stage == 'legacy' else rows.get(opt.stage, rows['pilot'])
        if opt.stage == 'calibrate':
            selected = rows['fit'][j::len(TEMPS)] + rows['valid'][j::len(TEMPS)]
        order = arms if j % 2 == 0 else list(reversed(arms))
        if opt.stage == 'test':
            # Alternate forward and backward rotations across temperatures.
            offset = (j // 2) % len(arms)
            order = arms[offset:] + arms[:offset]
            if j % 2:
                order.reverse()
        for arm, verification in order:
            runs.append(measure(store, out, selected, rows['warmup'][0], arm, verification, temp,
                                predictor=opt.predictor, trained=opt.trained))
            gc.collect()
            torch.cuda.empty_cache()
    store.close()
    if opt.stage == 'calibrate':
        with (out / 'trace.jsonl').open() as stream:
            config, report = fit(map(json.loads, stream))
        for name, data in [('predictor', config), ('validation', report)]:
            (out / f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    meta = dict(stage=opt.stage, runs=runs, capacity=CAPACITY, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                inputs={str(p): old.digest(p) for p in [old.COST, old.TRACE, out / 'splits.json']})
    if opt.predictor:
        meta['predictor_sha256'] = old.digest(opt.predictor)
    (out / 'metrics.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
    print('done', opt.stage, len(runs), sum(r['rows'] for r in runs))


if __name__ == '__main__':
    main()
