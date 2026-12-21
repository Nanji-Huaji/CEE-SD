"""Validate first-verify pressure guards, freeze, and replay a held-out closed loop."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from simulator.engine import Config
from simulator.experiment import summarize
from simulator.send_pressure import PressureEngine, prepare
from simulator.window_rl import Policy
from simulator.windows import Rule, load_paths
from tools.send_reference import RL, read_json, sources, write_json
from tools.window_headroom import BASE, CELLS
from tools.window_sweep import (DEFAULT_LUT, NETWORKS, OVERHEAD, SLO, TEST_SEEDS, VALID_SEEDS,
                                Prices, digest, to_csv)

# fixed0 is a load-blind ablation, not eligible for the selected controller.
CANDIDATES = ('off', 'full', 'contest', 'slot')
MODES = (*CANDIDATES, 'fixed0')


def reference():
    src = sources()
    meta = dict(inputs_sha256=src['inputs_sha256'], valid_seeds=list(VALID_SEEDS),
                test_seeds=list(TEST_SEEDS), fee=OVERHEAD, networks={k:list(v) for k,v in NETWORKS.items()},
                batch=16, warmup=96, valid_requests=144, test_requests=288, cloud_kv=24576,
                selection='max mean system_tps, ties in order; except off, require changes in both validation windows',
                candidates=list(CANDIDATES), fixed_control='fixed0', control_bytes=0,
                fee_model='per edge forward batch, includes local bookkeeping (assumed)')
    settings = [dict(net=r['net'], users=r['users'], policy=r['rl_send']['policy'])
                for r in src['settings']]
    return meta, settings


def _init(split, settings, meta):
    global DATA, SETTINGS, PRICES, META
    _forks.cache_clear()
    DATA = load_paths(BASE, split)
    SETTINGS = {(s['net'], s['users']):s for s in settings}
    META = meta
    PRICES = Prices(DEFAULT_LUT)
    if len(DATA) != (24 if split == 'valid' else 96) or list(SETTINGS) != CELLS:
        raise ValueError('Incomplete trajectory set or settings')


def init_replay(folder: Path):
    """Load a frozen pressure directory, once per resampling worker."""
    frozen = read_json(folder/'frozen.json')
    meta, expected = reference()
    if frozen['meta'] != meta:
        raise ValueError('Changed pressure inputs')
    for s, old in zip(frozen['settings'], expected, strict=True):
        if (any(s[k] != v for k,v in old.items())
                or s['selected'] != choose(s['valid_tps'], s['window_changes'])):
            raise ValueError('Changed RL model or pressure selection')
    _init('test', frozen['settings'], meta)


@lru_cache(maxsize=3)
def _forks(net, u):
    policy = Policy(**SETTINGS[net,u]['policy'])
    return [prepare(p, policy) for p in DATA]


class _Wave(PressureEngine):
    def arrive(self, user):
        if self.sent < self.cfg.users:
            super().arrive(user)


def _engine(net, u, ids, seed, mode, *, valid=False, wave=False):
    bw, rtt = NETWORKS[net]
    cfg = Config(users=u, seed=seed, batch=META['batch'], cloud_kv=META['cloud_kv'],
                 wan_mbps=bw, wan_rtt=rtt, warmup=0 if wave else META['warmup'],
                 requests=u if wave else META['valid_requests' if valid else 'test_requests'])
    # Marker only: the first decision and all remaining RL decisions pay the
    # old edge fee, without adding a control RPC or changing the end price.
    PRICES.configure(Rule(SETTINGS[net,u]['policy']['little'], 9, 0., 1.), OVERHEAD)
    forks = _forks(net, u)
    chosen = [forks[i] for i in ids]
    if max(x.normal.plan.reserve for x in chosen)*u > cfg.edge_kv:
        raise ValueError('Cannot attribute admission wait solely to the cloud')
    return (_Wave if wave else PressureEngine)(chosen, cfg, PRICES, mode)


def tps(net: str, u: int, ids: list[int], seed: int) -> float:
    """Use the specified deck (including duplicate path indices) and original shuffle."""
    if not ids or any(type(i) is not int or not 0 <= i < len(DATA) for i in ids):
        raise ValueError('Expected nonempty 0-based test path indices')
    mode = SETTINGS[net,u]['selected']
    res = _engine(net, u, ids, seed, mode).run()
    return 1000*res.tokens_in_window/(res.stop-res.start)


def metrics(engine, res):
    """Same measurement window and completed-request cohort as window_sweep.measure."""
    m, _ = summarize(res, engine.cfg, SLO)
    requests = res.completed
    events = [engine.log[r.rid] for r in requests]
    cohort = [engine.replays[id(r.plan)] for r in requests]
    for req, e, r in zip(requests, events, cohort, strict=True):
        prompt = (req.plan.reserve-144)*8 + (8 if req.plan.temp else 0)
        if (not req.arrival <= e.decision_ms <= e.enqueue_ms <= e.start_ms < e.ack_ms <= req.finish
                or (e.trigger and e.decision_ms != e.enqueue_ms)
                or req.wan_bytes != prompt + r.sent*8 + 12*r.rounds
                or req.lan_bytes != prompt + r.little*8 + 4*r.rounds + 8*req.delivered):
            raise ValueError('Incorrect first-send timing or packet accounting')
    n = sum(r.rounds for r in cohort)
    per128 = 128/m['completed_tokens']
    m.update(rounds128=n*per128, wan_bytes128=sum(r.wan_bytes for r in requests)*per128,
             mean_l=sum(r.little for r in cohort)/n, mean_d=sum(r.tail for r in cohort)/n,
             mean_sent=sum(r.sent for r in cohort)/n, immediate=sum(r.immediate for r in cohort)/n,
             mean_inner=sum(r.inner for r in cohort)/n)
    # A transient intervention during warmup can change a later queue even
    # when no measured completion was itself clipped. Count both time windows.
    before = [e for e in engine.log.values() if e.decision_ms < res.start]
    during = [e for e in engine.log.values() if e.decision_ms >= res.start]
    m.update(pre_decisions=len(before), pre_triggers=sum(e.trigger for e in before),
             pre_changes=sum(e.trigger and e.original_tail > 0 for e in before),
             window_decisions=len(during), window_triggers=sum(e.trigger for e in during),
             window_changes=sum(e.trigger and e.original_tail > 0 for e in during),
             trigger_rate=fmean(e.trigger for e in events),
             changed_rate=fmean(e.trigger and e.original_tail > 0 for e in events),
             mean_first_d=fmean(e.original_tail*(not e.trigger) for e in events),
             mean_first_d_saved=fmean(e.original_tail*e.trigger for e in events),
             mean_flying_kv=fmean(e.load.flying for e in events),
             mean_queued_kv=fmean(e.load.queued for e in events),
             mean_contenders=fmean(e.load.others for e in events),
             mean_decision_to_start_ms=fmean(e.start_ms-e.decision_ms for e in events),
             mean_start_to_ack_ms=fmean(e.ack_ms-e.start_ms for e in events),
             kv_stall_rate=fmean(r.kv_wait > 0 for r in requests),
             edge_batch_fees_ms=m['edge_batches']*OVERHEAD, control_bytes=0)
    return m


def evaluate(job):
    (net, u), split = job
    valid, wave = split == 'valid', split == 'wave'
    rows, events = [], []
    for seed in VALID_SEEDS if valid else TEST_SEEDS:
        for mode in MODES:
            engine = _engine(net, u, range(len(DATA)), seed, mode, valid=valid, wave=wave)
            res = engine.run()
            key = dict(net=net, users=u, seed=seed, strategy='pressure_'+mode, fee=OVERHEAD)
            row = key | dict(control=mode) | metrics(engine, res)
            rows.append(row)
            if not valid and mode == SETTINGS[net,u]['selected']:
                rows.append(row | dict(strategy='pressure'))  # frozen alias, not a new simulation
            if wave:
                if (engine.sent != u or engine.pending or engine.queued or engine.flying
                        or any(d.used for d in res.devices.values())):
                    raise ValueError('Wave did not drain')
                for req in sorted(res.completed, key=lambda r:r.rid):
                    e = engine.log[req.rid]
                    events.append(key | dict(rid=req.rid, index=req.plan.index, temp=req.plan.temp,
                        flying=e.load.flying, queued=e.load.queued, own=e.load.own,
                        others=e.load.others, other_tokens=e.load.other_tokens,
                        trigger=int(e.trigger), original_tail=e.original_tail,
                        decision_ms=e.decision_ms, enqueue_ms=e.enqueue_ms, start_ms=e.start_ms,
                        ack_ms=e.ack_ms, kv_wait_ms=req.kv_wait, latency_ms=req.latency))
    return rows, events


def choose(scores, changes):
    for grid in (scores, changes):
        if set(grid) != set(MODES) or any(len(x) != len(VALID_SEEDS) for x in grid.values()):
            raise ValueError('Incomplete validation grid')
    eligible = [m for m in CANDIDATES if m == 'off' or min(changes[m]) > 0]
    return max(eligible, key=lambda mode:fmean(scores[mode]))


def freeze(out, jobs):
    meta, settings = reference()
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=('valid', settings, meta)) as pool:
        blocks = list(pool.map(evaluate, [(cell, 'valid') for cell in CELLS]))
    for s, (rows, _) in zip(settings, blocks, strict=True):
        grid = {(r['control'], r['seed']):r for r in rows}
        scores = {m:[grid[m,k]['system_tps'] for k in VALID_SEEDS] for m in MODES}
        changes = {m:[grid[m,k]['window_changes'] for k in VALID_SEEDS] for m in MODES}
        s.update(valid_tps=scores, window_changes=changes, selected=choose(scores, changes))
    to_csv(out/'valid.csv', [r for rows,_ in blocks for r in rows])
    write_json(out/'frozen.json', dict(meta=meta, settings=settings, valid_sha256=digest(out/'valid.csv')))


def verify(rows):
    path = RL/'rl.csv'
    if digest(path) != read_json(RL/'audit.json')['csv']:
        raise ValueError('Changed old RL results')
    key = lambda r:(r['net'],int(r['users']),int(r['seed']))
    with path.open(newline='') as f:
        expected = {key(r):r for r in csv.DictReader(f)
                    if r['strategy']=='rl_send' and float(r['fee'])==OVERHEAD}
    count = 0
    for row in rows:
        if row['strategy'] != 'pressure_off':
            continue
        old = expected.pop(key(row))
        for k,v in old.items():
            if k != 'strategy' and v != ('' if row[k] is None else str(row[k])):
                raise ValueError('Old RL measurement changed', key(row), k)
        count += 1
    if expected or count != len(CELLS)*len(TEST_SEEDS):
        raise ValueError('Missing off controls')
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    freeze(out, args.jobs)
    frozen = digest(out/'frozen.json')
    print('Frozen 16 cells on two validation seeds', flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=init_replay, initargs=(out,)) as pool:
        rows = [r for block,_ in pool.map(evaluate, [(cell,'test') for cell in CELLS]) for r in block]
        waves = list(pool.map(evaluate, [(cell,'wave') for cell in CELLS if cell[1] == 64]))
    if (digest(out/'frozen.json') != frozen or digest(out/'valid.csv') != read_json(out/'frozen.json')['valid_sha256']
            or len(rows) != len(CELLS)*len(TEST_SEEDS)*(len(MODES)+1)):
        raise ValueError('Frozen configuration changed or incomplete test grid')
    matches = verify(rows)
    to_csv(out/'test.csv', rows)
    to_csv(out/'waves.csv', [r for block,_ in waves for r in block])
    to_csv(out/'wave_events.csv', [r for _,block in waves for r in block])
    hashes = {name:digest(out/name) for name in ('frozen.json','valid.csv','test.csv','waves.csv','wave_events.csv')}
    write_json(out/'audit.json', dict(sha256=hashes, rl_send_matches=matches, rl_csv_sha256=digest(RL/'rl.csv'),
                                      pressure_alias='selected mode, same seed and run'))
    print('Test rows:', len(rows), 'original RL matches:', matches)


if __name__ == '__main__':
    main()
