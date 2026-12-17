#!/usr/bin/env python3
"""Reproduce the offline CPU replay and figure. Run from any directory, without -O."""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import sys
import tempfile
from collections import deque
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
# Keep library caches/temporaries here too; hide CUDA before importing PyTorch.
_tmp = tempfile.TemporaryDirectory(prefix='.replay-tmp-', dir=OUT)
os.environ.update(CUDA_VISIBLE_DEVICES='', TMPDIR=_tmp.name, XDG_CACHE_HOME=_tmp.name,
                  MPLCONFIGDIR=_tmp.name, MPLBACKEND='Agg')
import numpy as np
import torch
from src.rl_adapter import KNOWN_TASKS, RLNetworkAdapter, RecurrentQNetwork
from src.rl_agent_registry import DEFAULT_TOPK_CANDIDATES, default_threshold_candidates_for_role

BW = (0.5, 1, 5, 10, 20, 46)
HI = (1, 2, 4, 6, 8, 10)
BINS = ('[0,1]', '(1,2]', '(2,4]', '(4,6]', '(6,8]', '(8,10]')
EXPECTED_N = [803, 342, 221, 36, 8, 0]
T = 8
TRACE = 'experiments/exp_logs/trace_eval_c3_rl3s_agent.jsonl'
PAIR = 'main/tiny-llama-1.1b--to--llama-2-13b/latest.pth'
PAPER, CAMP = 'checkpoints/rl_agents/' + PAIR, 'checkpoints/rl_3shot_nobp/' + PAIR
PINS = {TRACE: '51842606d2999b10d72e307e3933e3b971fe5b58a98dd3ceb0b981f74336681b',
        PAPER: 'e3df8c7f3bc5decf6a01fac4673dd3f077f3d1d4449fd1e43564419891e88c84',
        CAMP: '072855873c40cf024a1e04b06f7a30c8a3bdd591b1e296c837fc710f121532cc'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_contexts():
    with (ROOT / TRACE).open() as f:
        rows = [dict(json.loads(line), source_line=i) for i, line in enumerate(f, 1)]
    data = [r for r in rows if r['agent'] == 'rl_adapter_main' and r['task'] == 'gsm8k'
            and r['training'] is False]  # retain original order, NOT checkpoint step order
    assert len(rows) == 2820 and len(data) == 1410
    assert all((r['bw_mbps'], r['ntt_ms'], r['step'], r['gamma']) == (0.5, 20, 12211, 16) for r in data)
    assert all(0 <= r['entropy'] <= 10 and 0 <= r['last_acc'] <= 1 for r in data)
    bins = np.searchsorted(HI, [r['entropy'] for r in data], side='left')
    assert np.bincount(bins, minlength=len(BINS)).tolist() == EXPECTED_N
    return data, bins


class Encoder(RLNetworkAdapter):
    """Use the repository feature methods, but never invoke the adapter's checkpoint lifecycle."""
    def __init__(self, bw_scale, lat_scale):
        self.bw_scaling, self.latency_scaling = bw_scale, lat_scale
        self.max_bandwidth, self.max_latency = 1000., 500.
        self.task_dim, self.include_gamma_in_state = len(KNOWN_TASKS) + 1, False


def windows(data, bw, encoder):
    dim = 4 + encoder.task_dim
    history = deque((np.zeros(dim, np.float32) for _ in range(T)), maxlen=T)
    x = np.empty((len(data), T, dim), dtype=np.float32)
    for i, r in enumerate(data):
        history.append(encoder._get_current_feature_vector(
            bw, r['ntt_ms'], r['entropy'], r['last_acc'], r['task']))
        x[i] = list(history)
    valid = x[:, :, 4:].sum(-1) == 1  # real slots carry a task one-hot; padding does not
    expected_valid = np.arange(T)[None, :] >= np.maximum(0, T - np.arange(1, len(data) + 1))[:, None]
    assert np.array_equal(valid, expected_valid) and (x[~valid] == 0).all()
    assert (x[:, :, 0][valid] == np.float32(encoder._scale_bandwidth(bw))).all()
    assert np.array_equal(x[1:, :-1], x[:-1, 1:])  # no question resets or hidden-state carry
    return x


def load_policy(path):
    ck = torch.load(ROOT / path, weights_only=True, map_location='cpu')
    if path == PAPER:
        # Both labels HAVE to come from the checkpoint; no registry fallback here.
        ks, thrs = ck['topk_candidates'], ck['threshold_candidates']
        source = 'embedded topk_candidates and threshold_candidates'
    else:
        assert path == CAMP and 'topk_candidates' not in ck and 'threshold_candidates' not in ck
        ks, thrs = list(DEFAULT_TOPK_CANDIDATES), default_threshold_candidates_for_role('main')
        source = 'src/rl_agent_registry.py: main role (no embedded grid)'
    model = RecurrentQNetwork(4 + len(KNOWN_TASKS) + 1, len(ks) * len(thrs)).cpu()
    model.load_state_dict(ck['policy_net'], strict=True)  # not target_net
    model.requires_grad_(False).eval()
    meta = dict(path=path, resolved_path=str((ROOT / path).resolve().relative_to(ROOT)),
                sha256=PINS[path], update_count=ck['update_count'], grid_source=source,
                topk_candidates=ks, threshold_candidates=thrs)
    return model, meta


@torch.inference_mode()
def evaluate(net, x):
    ids = []
    # Same call shape and greedy tie break as DDQNAgent.select_action. A larger
    # batch can perturb float32 ties (observed in the log/centi diagnostic).
    for window in torch.from_numpy(x):
        q = net(window.unsqueeze(0))
        assert torch.isfinite(q).all()
        ids.append(q.argmax().item())
    return np.array(ids)


def csv_write(path, rows):
    def emit(f):
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    if path.suffix == '.gz':
        with path.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf-8', newline='') as text:
                emit(text)
    else:
        with path.open('w', encoding='utf-8', newline='') as text:
            emit(text)


def means(k, threshold):
    return dict(n=len(k), mean_topk=math.fsum(k) / len(k) if len(k) else 'NA',
                mean_threshold=math.fsum(threshold) / len(k) if len(k) else 'NA')


def replay(data, bins, label, folder, policy, scales):
    net, meta = policy
    encoder = Encoder(*scales)
    ks, thrs = np.array(meta['topk_candidates']), np.array(meta['threshold_candidates'])
    raw, binned, summary = [], [], []
    matched = None
    for bw in BW:
        x = windows(data, bw, encoder)
        ids = evaluate(net, x)
        k, t = ks[ids // len(thrs)], thrs[ids % len(thrs)]
        if bw == BW[0]:
            fixed = x[:, :, 1:].copy()
            id0, k0, t0 = ids, k, t
            if meta['path'] == CAMP:
                matched = {field: sum(float(v) == r[field] for v, r in zip(values, data))
                           for field, values in [('action_idx', ids), ('topk', k), ('threshold', t)]}
                assert all(n == len(data) for n in matched.values()), matched
        else:
            assert np.array_equal(x[:, :, 1:], fixed)  # the only changed feature is bandwidth
        key = dict(variant=label, bandwidth_mbps=bw)
        for i, r in enumerate(data):
            raw.append(dict(**key, decision=i + 1, source_line=r['source_line'],
                            valid_window_steps=min(i + 1, T), trace_step=r['step'],
                            trace_bw_mbps=r['bw_mbps'], ntt_ms=r['ntt_ms'], task=r['task'],
                            entropy=r['entropy'], entropy_bin=BINS[bins[i]], last_acc=r['last_acc'],
                            archived_action_idx=r['action_idx'], archived_topk=r['topk'],
                            archived_threshold=r['threshold'], action_idx=ids[i], topk=k[i], threshold=t[i]))
        for j, name in enumerate(BINS):
            m = bins == j
            binned.append(dict(**key, entropy_bin=name, **means(k[m], t[m])))
        summary.append(dict(**key, **means(k, t), distinct_actions=len(set(ids)),
                            changed_actions_vs_0p5=int((ids != id0).sum()),
                            changed_topk_vs_0p5=int((k != k0).sum()),
                            changed_threshold_vs_0p5=int((t != t0).sum())))
    folder.mkdir(exist_ok=True)
    csv_write(folder / 'decisions.csv.gz', raw)
    csv_write(folder / 'entropy_bins.csv', binned)
    csv_write(folder / 'bandwidth_summary.csv', summary)
    print(label, '  0.5 Mbps:', summary[0], '\n', ' ' * len(label), ' 46 Mbps:', summary[-1])
    return dict(directory=str(folder.relative_to(OUT)), checkpoint=meta['path'],
                bandwidth_encoding=scales[0], latency_encoding=scales[1],
                decision_rows=len(raw), binned_rows=len(binned), **(
                    {'exact_matches_at_archived_bandwidth': matched} if matched else {}))


def main():
    if not __debug__:
        raise RuntimeError('Do not use python -O; checks must remain enabled.')
    for path, expected in PINS.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f'Input hash changed: {path}. Refusing to relabel a different experiment.')
    torch.set_num_threads(1)
    data, bins = read_contexts()
    paper, camp = load_policy(PAPER), load_policy(CAMP)
    variants = {}
    for label, folder, policy, scales in [
        ('paper_cli_linear', OUT, paper, ('linear', 'linear')),
        ('historical_camp_c_linear', OUT / 'historical_camp_c', camp, ('linear', 'linear')),
        ('paper_log_centi_sensitivity', OUT / 'sensitivity_log_centi', paper, ('log', 'centi')),
    ]:
        variants[label] = replay(data, bins, label, folder, policy, scales)
    from plot_replay import make_figure
    import matplotlib
    make_figure(OUT)
    refs = ['src/rl_adapter.py', 'src/rl_agent_registry.py', 'src/utils.py',
            'scripts/camp_c_rl3shot_eval.sh', 'experiments/exp_logs/c3_rl3s_agent.log',
            'experiments/paper_dispatch/20261122-1706/runs/s05-perf/manifest.json',
            'scripts/run_rl_fluid_retrain.sh']
    files = [OUT / v['directory'] / name for v in variants.values()
             for name in ('decisions.csv.gz', 'entropy_bins.csv', 'bandwidth_summary.csv')]
    files += [OUT / name for name in ('bandwidth_replay.png', 'bandwidth_replay.pdf', 'replay.py', 'plot_replay.py')]
    manifest = dict(analysis='Offline frozen-policy replay; no training, language models or decoding.',
                    primary_variant='paper_cli_linear', device='cpu', dtype='float32',
                    forward='RecurrentQNetwork(policy_net).eval(); greedy argmax per [1, 8, 10] input',
                    software=dict(python=platform.python_version(), torch=torch.__version__,
                                  numpy=np.__version__, matplotlib=matplotlib.__version__),
                    trace=dict(path=TRACE, sha256=PINS[TRACE], source_rows=2820, filtered_rows=len(data),
                               filter=dict(agent='rl_adapter_main', task='gsm8k', training=False),
                               questions=40, observed_edge_cloud_mbps=0.5, observed_edge_end_mbps=563,
                               fixed_ntt_ms=20, history_order='trace order, startup left-zero padding only'),
                    sequence_length=T, bandwidth_mbps=BW, n_per_entropy_bin=dict(zip(BINS, EXPECTED_N)),
                    checkpoints=[paper[1], camp[1]], variants=variants,
                    source_sha256={p: sha(ROOT / p) for p in refs},
                    artifact_sha256={str(p.relative_to(OUT)): sha(p) for p in files})
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print('Verified archive baseline:', variants['historical_camp_c_linear']['exact_matches_at_archived_bandwidth'])


if __name__ == '__main__':
    main()
