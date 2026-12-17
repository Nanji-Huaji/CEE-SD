"""Frozen, paired, single-GPU CEE-SD network sweep. Run from the repo root."""

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tools import cee_temperature as ct

DATA = Path('data/sigcomm-5gmemu-5g-mmWave-uplink-data')
PING = DATA / 'ping/driving/5g/ping.list'
DRIVE = DATA / 'throughput/driving/5g/throughput.list'
ARMS = ('v3', 'fixed', 'calibrated', 'new')
TEMPS = (0.2, 0.8, 0., 0.5, 0.7, 1.)


def require_close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise RuntimeError(f'{label}: {actual} != {expected}')


@dataclass(frozen=True)
class Network:
    bw_mbps: int
    ntt_ms: int
    queue_ms: int = 50
    mode: str = 'constant'

    @property
    def name(self):
        return f'{self.mode}-b{self.bw_mbps}-n{self.ntt_ms}-q{self.queue_ms}'

    @property
    def floor(self):
        return 0 if self.mode == 'constant' else max(.5, self.bw_mbps / 10)

    def argv(self):
        bw = str(self.bw_mbps)
        argv = ['--edge_end_bandwidth', '563', '--ntt_ms_edge_end', '0.317',
                '--edge_cloud_bandwidth', bw, '--cloud_end_bandwidth', bw,
                '--min_bandwidth_mbps', str(self.floor), '--comm_bw_model', 'fluid',
                '--ntt_ms_edge_cloud', str(self.ntt_ms), '--batch_delay', str(self.queue_ms/1000)]
        if self.mode != 'constant':
            argv += ['--use_stochastic_comm', '--comm_trace_mode', self.mode]
        if self.mode == 'driving':
            argv += ['--ntt_trace_file', str(PING), '--ntt_trace_scale', '1']
        return argv

    def check_args(self, a):
        if not (a.disable_rl_update and not a.use_precise and not a.stochastic_ntt
                and a.edge_cloud_bandwidth == a.cloud_end_bandwidth == self.bw_mbps
                and a.ntt_ms_edge_cloud == self.ntt_ms and a.batch_delay == self.queue_ms / 1000
                and a.min_bandwidth_mbps == self.floor and a.comm_bw_model == 'fluid'
                and a.edge_end_bandwidth == 563 and a.ntt_ms_edge_end == .317
                and a.use_stochastic_comm == (self.mode != 'constant')
                and (not a.use_stochastic_comm or a.comm_trace_mode == self.mode)
                and a.ntt_trace_file == (str(PING) if self.mode == 'driving' else '')
                and a.ntt_trace_scale == 1):
            raise ValueError(f'Unexpected network configuration: {self.name}')

    def audit(self, metrics, agents):
        """Check bills after synchronized timing, and retain per-round wire data."""
        r = metrics['target_forward_times']
        wire = metrics['comm_trace_edge_cloud']
        bw = metrics['edge_cloud_bandwidth_history']
        latency = metrics['edge_cloud_ntt_history']
        calls = metrics['connect_times']
        if (not r or calls != dict(edge_end=r+1, edge_cloud=r, cloud_end=0)
                or len(wire) != r or len(bw) != r or metrics['cloud_end_data_bytes']
                or len(latency) != (0 if self.mode == 'constant' else r)):
            raise RuntimeError(f'Unexpected link counts: {r}, {calls}, {len(wire)}, {len(bw)}, {len(latency)}')
        if self.mode == 'constant':
            for b in bw:
                require_close(b, self.bw_mbps, 'WAN Mbps')
        if self.mode != 'driving':
            for ms in latency:
                require_close(ms, self.ntt_ms, 'WAN NTT')
        elif len(set(latency)) < 2 and r > 1:
            raise RuntimeError('Inactive driving ping trace')
        require_close(sum(size for size, _ in wire), metrics['edge_cloud_data_bytes'], 'WAN bytes')
        lan = metrics['edge_end_data_bytes']*8/563e6 + (r+1)*.000317
        wan = sum(size*8/b/1e6 for (size, _), b in zip(wire, bw, strict=True))
        wan += (sum(latency) if latency else r*self.ntt_ms)/1000
        require_close(metrics['edge_end_comm_time'], lan, 'LAN time')
        require_close(metrics['communication_time'], lan+wan, 'both links')
        require_close(metrics['queuing_time'], r*self.queue_ms/1000, 'queue')
        require_close(metrics['wall_time'], metrics['computation_time']+lan+wan+r*self.queue_ms/1000, 'time')
        features = {}
        for role, (p, _) in agents.items():
            if not p.frozen or p.agent.memory or p.bw_scaling != 'log' or p.latency_scaling != 'centi':
                raise RuntimeError('Expected frozen log/centi policies')
            states = list(p.state_history)[-r:]
            features[role] = [s[:2].tolist() for s in states]
            for step, (b, ms) in enumerate(features[role], r-len(states)):
                if role == 'little' or self.mode == 'constant' or not step:
                    expected_b, expected_ms = (563, .317) if role == 'little' else (self.bw_mbps, self.ntt_ms)
                    require_close(b, p._scale_bandwidth(expected_b), 'policy bandwidth')
                else:
                    # Selection precedes this round's flush. Fluid service rate
                    # need not equal the bandwidth at the start of the last send.
                    expected_ms = latency[step-1]
                require_close(ms, min(expected_ms/100, 1), 'policy latency')
        return dict(scenario=self.name, network=asdict(self), connect_times=calls,
                    comm_trace_edge_cloud=wire, edge_cloud_bandwidth_history=bw,
                    edge_cloud_ntt_history=latency, policy_network_tail=features)


PANEL = [Network(20, 50), Network(1, 150), Network(100, 10), Network(20, 50, mode='driving')]
GRID = [Network(b, n) for b in (1, 5, 20, 100) for n in (10, 50, 100, 150)]
EXTRA = [Network(20, 50, mode='static'), Network(20, 50, 0), Network(20, 50, 100)]
SCENARIOS = {n.name: n for n in PANEL + EXTRA + GRID}


def indices():
    # Test split, excluding the historical demos, original v3 evaluation and
    # previous temperature evaluation. All scenarios share the same ordering.
    exclude = set(ct.old.split_indices()['test']) | set(ct.split_indices()['test'])
    for seed, n in ((1234, 80), (1241, 32)):
        exclude.update(random.Random(seed).sample(range(1319), n))
    return random.Random(20261216).sample(sorted(set(range(400, 1319))-exclude), 256)


def prompts(task, start, count):
    train, test = [ct.load_dataset('gsm8k', 'main', split=s) for s in ('train', 'test')]
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError('Unexpected dataset')
    warm, = ct.split_indices()['warmup']
    ids = indices()[start:start+count]
    rows = ct.encode(task, dict(warmup=[(warm, train[warm])], test=[(i, test[i]) for i in ids]))
    if len(rows) != count+1 or max(x.size(1) for _, _, _, x, _ in rows)+128+16 > ct.CAPACITY:
        raise ValueError('Invalid question range or excessive prompt length')
    return rows[0], rows[1:]


def plan(scenarios, temps, start):
    if not scenarios or not temps or len(set(scenarios)) != len(scenarios) or len(set(temps)) != len(temps):
        raise ValueError('Duplicate or empty sweep')
    for temp in temps:
        for network in scenarios:
            j = (list(SCENARIOS).index(network.name) + TEMPS.index(temp) + start) % len(ARMS)
            for arm in ARMS[j:]+ARMS[:j]:
                yield network, temp, arm, 'rejection' if arm == 'v3' else 'shared_match'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--trained', type=Path, required=True)
    ap.add_argument('--predictor', type=Path, default=Path('configs/arp/qwen15-shared-v1.json'))
    ap.add_argument('--scenarios', choices=SCENARIOS, nargs='+', default=list(SCENARIOS))
    ap.add_argument('--temps', type=float, choices=TEMPS, nargs='+', default=TEMPS)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=8)
    ap.add_argument('--preflight', action='store_true')
    o = ap.parse_args()
    if o.start < 0 or o.count <= 0 or o.start+o.count > len(indices()):
        ap.error('invalid question interval')
    if any(v and (k.endswith('_TRACE') or k == 'ARP_CALIB_MAP') for k, v in os.environ.items()):
        raise RuntimeError('Disable trace overrides')
    networks = [SCENARIOS[k] for k in o.scenarios]
    jobs = list(plan(networks, o.temps, o.start))
    out = o.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    kw = dict(trained=o.trained, predictor=o.predictor)
    args, _ = ct.configure(out, 'fixed', 'shared_match', 0., network=networks[0], **kw)
    tokenizer = ct.AutoTokenizer.from_pretrained(args.target_model, local_files_only=True)
    warm, rows = prompts(ct.Gsm8kTask(args, tokenizer), o.start, o.count)
    inputs = [ct.old.COST, o.predictor, o.trained/'metrics.json', o.trained/'splits.json']
    if any(n.mode == 'driving' for n in networks):
        inputs.extend((DRIVE, PING))
    if any(n.mode == 'static' for n in networks):
        inputs.append(ct.old.TRACE)
    prior = json.loads((o.trained/'splits.json').read_bytes())
    if {r[2] for r in rows} & {r[2] for r in prior}:
        raise ValueError('Previous question reused')
    meta = dict(inputs={str(p): ct.old.digest(p) for p in inputs},
                splits=[(s, i, pid, x.size(1)) for s, i, pid, x, _ in [warm, *rows]],
                start=o.start, count=o.count, capacity=ct.CAPACITY,
                jobs=[(n.name, t, a, v) for n,t,a,v in jobs])
    (out/'plan.json').write_text(json.dumps(meta, indent=2))
    print('planned', len(jobs), 'groups', len(rows)*len(jobs), 'decodes', meta['splits'])
    if o.preflight:
        for network in networks:
            for arm in ARMS:
                ct.configure(out, arm, 'rejection' if arm == 'v3' else 'shared_match', .2,
                             network=network, **kw)
        print('preflight complete')
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one idle GPU')
    store = ct.ModelStore()
    meta.update(runs=[], gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    for i, (network, temp, arm, verification) in enumerate(jobs, 1):
        print('start', i, 'of', len(jobs), network.name, temp, arm, flush=True)
        result = ct.measure(store, out, rows, warm, arm, verification, temp, network=network, **kw)
        if result['rows'] != len(rows):
            raise RuntimeError('Incomplete run')
        result.update(scenario=network.name, network=asdict(network))
        with (out/'completed.jsonl').open('a') as f:
            print(json.dumps(result, allow_nan=False), file=f)
        meta['runs'].append(result)
        gc.collect()
        torch.cuda.empty_cache()
    store.close()
    (out/'metrics.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
    print('done', len(jobs), len(rows)*len(jobs))


if __name__ == '__main__':
    main()
