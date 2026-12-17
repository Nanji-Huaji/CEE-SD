"""Synthetic shared_match ledgers; no dataset, checkpoints or GPU."""

import json
import subprocess
import sys

import pytest

from tools import check_cee_temperature as ledger

SPLITS = [(s, i, f'p{i}', 12) for i, s in enumerate(
    ['warmup'] + ['pilot']*12 + ['fit']*160 + ['valid']*40 + ['train']*400 + ['test']*24
)]
COST = json.loads(ledger.COST.read_bytes())


def row(i=213, t=0., arm='train'):
    # Two rounds: accepted Little [1,0], extensions [2,1], Target accepts
    # [4,2]. EOS clips the second round to one ID: only two extensions return.
    wan, local = (176., 192.) if t else (168., 184.)
    r = dict(split='train' if arm == 'train' else 'test', index=i, prompt_id=f'p{i}',
             prompt_len=12, verification='shared_match', temp=t, arm=arm, repeat=1,
             seed=10_000_000 + 100*i + round(10*t), generated_tokens=6, gen_ids=list(range(6)),
             little_forward_times=3, draft_forward_times=5, target_forward_times=2,
             little_generated_tokens=3, little_accepted_tokens=1, draft_generated_tokens=6,
             draft_accepted_tokens=6, edge_cloud_data_bytes=wan, edge_end_data_bytes=local,
             cloud_end_data_bytes=0, edge_end_comm_time=.001, communication_time=.11,
             queuing_time=.1, actions={})
    if arm not in ('fixed', 'calibrated'):
        ks = [1024, 2] if arm in ('v3', 'v3cal') else [1, 1]
        r['actions'] = dict(main=dict(threshold=[.35, .99], topk=ks),
                            little=dict(threshold=[.4, .9]))
    if arm == 'train':
        inner = 3*COST['little'] + 2*COST['draft_verify']
        r['credit'] = dict(main_bytes=wan + local, little_bytes=local, main_comm_s=.11,
                           little_comm_s=.001, reply_k_tx_s=0., reply_k_bytes=0,
                           committed_tokens=6, little_committed_tokens=1,
                           little_compute_s=inner,
                           main_compute_s=inner + 3*COST['draft'] + 2*COST['target'])
        r['updates'] = dict.fromkeys(('main', 'little'), max(0, i - 212 - 31))
    else:
        r['target_audit'] = dict(verified=6, score_gap=[0., .1, .2, .3, .4, .5])
    return r


def run_dir(path, rows, splits=SPLITS):
    path.mkdir(exist_ok=True)
    (path / 'splits.json').write_text(json.dumps(splits))
    (path / 'rows.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    return path


def test_complete_cli_and_each_directory_alone(tmp_path):
    # Pin the planned order independently of the checker's shuffle implementation.
    blocks = [
        0., .7, 1., .2, .5,   .2, .5, 0., .7, 1.,
        1., .5, .7, .2, 0.,   0., .7, .5, .2, 1.,
        1., .5, 0., .7, .2,   .7, .2, .5, 1., 0.,
        0., 1., .2, .7, .5,   1., .7, 0., .2, .5,
    ]
    temps = [t for t in blocks for _ in range(10)]
    train = run_dir(tmp_path / 'train', (row(i, t) for i, t in enumerate(temps, 213)))
    test = run_dir(tmp_path / 'test', (
        row(i, t, a) for i in range(613, 637) for t in (0., .2, .3, .5, .6, .7, .8, 1.)
        for a in ('new', 'v3cal', 'fixed', 'v3', 'calibrated')))
    out = tmp_path / 'ledger.json'
    subprocess.run([sys.executable, '-B', ledger.__file__, '--out', out,
                    '--test', test, '--train', train], check=True, cwd=tmp_path)
    data = json.loads(out.read_bytes())
    tr, te = data['train'], data['test']
    assert tr['rows'] == tr['questions'] == tr['transitions_per_policy'] == 400
    assert tr['updates'] == {'main': 369, 'little': 369}
    assert tr['credit']['committed_tokens'] == 2400
    assert tr['thresholds']['train']['0.7'] == {'main': {'0.35': 80}, 'little': {'0.4': 80}}
    assert te['questions'] == 24 and te['rows'] == 960 and te['target_verified_ids'] == 5760
    assert set(te['thresholds']) == {'new', 'v3', 'v3cal'}
    assert te['thresholds']['new']['0.8'] == {'main': {'0.35': 24}, 'little': {'0.4': 24}}
    for stage, path in [('train', train), ('test', test)]:
        assert ledger.check(**{stage: path})[stage]['rows'] == data[stage]['rows']
    (test / 'splits.json').write_text(json.dumps(SPLITS[::-1]))
    with pytest.raises(ValueError, match='different splits'):
        ledger.check(train, test)


@pytest.mark.parametrize('field,value,error', [
    ('seed', 42, 'seed'), ('prompt_len', 13, 'prompt'), ('verification', 'token_match', 'protocol'),
    ('edge_cloud_data_bytes', 169, 'edge_cloud'), ('edge_end_data_bytes', 176, 'edge_end'),
    ('edge_end_data_bytes', 185, 'edge_end'), ('edge_end_data_bytes', 192, 'edge_end'),
    ('draft_forward_times', 6, 'forwards'), ('updates.main', 1, 'updates'),
    ('actions.main.topk', [1, 2], 'topk'), ('actions.little.threshold', [.4], 'little'),
    ('actions.main.threshold', [.35, .7], 'main'), ('credit.little_committed_tokens', 0, 'committed'),
    ('credit.committed_tokens', 8, 'committed'), ('credit.reply_k_bytes', 1, 'bytes'),
    ('credit.little_bytes', 192, 'bytes'), ('credit.main_comm_s', .1, 'communication'),
    ('credit.little_compute_s', .04, 'compute'), ('credit.main_compute_s', .1, 'compute'),
    ('target_audit.verified', 5, 'Target'), ('target_audit.score_gap', [0.]*5, 'Target'),
    ('target_audit.score_gap', [float('nan')]*6, 'Target'),
])
def test_bad_row_fails_at_source(tmp_path, field, value, error):
    r = row(613, .8, 'new') if field.startswith('target_audit') else row()
    obj = r
    *parents, name = field.split('.')
    for key in parents:
        obj = obj[key]
    obj[name] = value
    with pytest.raises(ValueError, match=f'rows.jsonl:1: .*{error}'):
        ledger.check(**{r['split']: run_dir(tmp_path, [r])})


def test_edge_end_bounds_without_clipping():
    r = row()
    # Each of the two Target replies also fits: all three extensions return.
    r.update(gen_ids=list(range(8)), generated_tokens=8, edge_end_data_bytes=192.)
    assert ledger.check_wire(r) == (3, 2)
    # Both Target checks reject the very first ID: no extension returns.
    r.update(gen_ids=[1, 2], generated_tokens=2, draft_accepted_tokens=0,
             edge_end_data_bytes=168.)
    assert ledger.check_wire(r) == (0, 0)


def test_coverage_and_order(tmp_path):
    r = row(613, .6, 'fixed')
    with pytest.raises(ValueError, match='duplicate'):
        ledger.check(test=run_dir(tmp_path, [r, r]))
    with pytest.raises(ValueError, match='missing 959'):
        ledger.check(test=run_dir(tmp_path, [r]))
    with pytest.raises(ValueError, match='curriculum'):
        ledger.check(train=run_dir(tmp_path, [row(214)]))
    with pytest.raises(ValueError, match='overlapping'):
        ledger.check(train=run_dir(tmp_path, [row()], [SPLITS[1], *SPLITS[1:]]))
