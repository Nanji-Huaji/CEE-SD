"""Checks for the greedy service replay; no downloaded models or GPU required."""
from dataclasses import replace

import pytest

from simulator.drift import Shock, shocks
from simulator.protocol import Forward
from simulator.windows import Paths

# The archived experiment tree is optional in a code-only checkout.
r = pytest.importorskip('experiments.exp.peers_20261219.replay')


def toy(n=128, bad=()):
    y = tuple((3 + j) % 8 for j in range(n))
    # Only the next local ID on a true prefix is accessible in this check.
    local = tuple((((token + int(j in bad)) % 8, .9),) for j, token in enumerate(y))
    return Paths(11, 317, 0., y, local, local)


def test_clock_integrates_epochs_from_the_head_of_the_queue():
    clock = Shock('mix', ('r10', 'slow'), (1.,), (0, 0, 0, 0))
    assert r.finish_wire(clock, 790., 125000) == 1600.
    assert r.finish_wire(clock, 1600., 25000) == 1610.
    assert r.finish_wire(clock, 800., 0) == 800.
    assert r.finish_wire(clock, 0., 2 * 2100000) == 3200.


def test_only_greedy_and_true_prefix_needed():
    p = toy(bad=(6, 10))
    with pytest.raises(ValueError):
        list(r.windows(replace(p, temp=.8), 'DSSD'))
    w = list(r.windows(p, 'DSSD'))
    assert w[0].accepted == 6 and w[0].give == 7 and w[0].down == r.ROW + 12
    assert w[0].m == w[0].fresh == 8 and w[0].up == 96
    assert w[1].accepted == 3 and w[1].give == 4 and w[1].kv == 317 + 6
    assert w[-1].t + w[-1].give == 128
    assert all(t.m <= 127 - t.t for t in w)


def test_bonus_mismatch_disallows_reuse_and_changes_kv():
    aligned = list(r.windows(toy(), 'L3x3'))
    wrong = list(r.windows(toy(bad=(3,)), 'L3x3'))
    off = list(r.windows(toy(), 'L3x0'))
    assert aligned[0].proactive == wrong[0].proactive == 4
    assert aligned[1].fresh == 0 and aligned[1].kv == 317 + 6
    assert wrong[1].fresh == 3 and wrong[1].kv == 317 + 3
    assert off[1].fresh == 3 and off[1].kv == 317 + 2
    assert aligned[1].up == wrong[1].up == off[1].up == 24


def test_post_eos_bounds_do_not_change_the_output_or_forward_count():
    p = toy(6)
    a, b = [next(r.windows(p, arm)) for arm in ('DSSD', 'DSSD_plus')]
    assert a.ambiguous and b.ambiguous and a.give == b.give == 6
    assert b.down - a.down == r.ROW and b.up - a.up == p.prompt_len * 8
    assert a.fresh == b.fresh == 8
    a, b = [next(r.windows(toy(2), arm)) for arm in ('M3x3', 'M3high')]
    assert a.give == b.give == 2 and (a.down, b.down) == (24, 32)
    assert b.ambiguous and not b.rejected  # a full reply is the no-rejection endpoint


@pytest.mark.parametrize('wrong_after', [None, 2, 5])
@pytest.mark.parametrize('arm,mode,gamma', [
    ('DSD', 'dsd', 3), ('DSSD', 'dssd', 8), ('TK', 'tk_slt', 8), ('L3x3', 'specedge', 3)])
def test_repository_greedy_decoder_counts_and_wire(monkeypatch, arm, mode, gamma, wrong_after):
    """Run actual registered loops and tiny CPU transformers, including the KV caches."""
    import torch
    from test_dual_model_cpu_contracts import VOCAB, _CpuClock
    from test_specedge import chain_runtime, PREFIX

    n = 19
    monkeypatch.setattr(torch.cuda, 'Event', _CpuClock)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **kw: None)
    monkeypatch.setattr(r, 'LIMIT', n)
    monkeypatch.setattr(r, 'ROW', VOCAB * 4)  # tiny CPU cache dtype is float32
    with torch.random.fork_rng(devices=[]):
        runtime = chain_runtime(budget=n, wrong_after=wrong_after)
        runtime.args.gamma = gamma
        runtime.args.eval_mode = mode
        runtime.args.comm_round_trip_mode = 'per_round'
        runtime.args.charge_residual_payload = True
        runtime.args.protocol_deviations = ()
        ids, metrics = runtime.get_decoding_method()(PREFIX, transfer_top_k=320 if arm == 'TK' else 0)
    bad = [j for j in range(n) if (2 + j) % VOCAB == wrong_after]
    path = replace(toy(n, bad), prompt_len=2)
    turns = list(r.windows(path, arm))
    assert tuple(ids[0, 2:].tolist()) == path.target
    # TK's budget fallback records the target-only token as 1 in its generic
    # metric. It is not an accepted draft candidate in the wire audit.
    assert runtime.num_acc_tokens == [1 if arm == 'TK' and not w.m else w.accepted for w in turns]
    assert metrics['target_forward_times'] == len(turns)
    assert metrics['draft_forward_times'] == sum(w.fresh + w.proactive for w in turns)
    expected = sum(w.up + w.down for w in turns)
    if arm == 'TK':  # only 8 instead of 320 coordinates in the toy vocabulary
        expected -= sum(w.m for w in turns) * (320 - VOCAB) * 2
    if arm == 'L3x3':
        assert metrics['specedge']['reused_tokens'] == sum(w.m - w.fresh for w in turns)
    assert metrics['edge_cloud_data_bytes'] == expected


@pytest.fixture(scope='module')
def loaded():
    r.init()
    return r.PANEL


def test_greedy_panel_contracts(loaded):
    counts = {arm: r.charges(arm) for arm in ('DSD', 'DSSD', 'TK', 'L3x3', 'M3x3')}
    assert counts['DSD']['rejected'] == 1366 and counts['DSD']['zeros'] == 26
    assert counts['DSSD']['rejected'] == 1572 and counts['DSSD']['unknown'] == 1
    assert counts['TK']['up'] == 21528 * 8 + 15604 * 640 and counts['TK']['zeros'] == 16
    for name, values in [('L3x3', (2841, 8386, 10876, 3413, 15849, 304120)),
                         ('M3x3', (2742, 8100, 10498, 3647, 14951, 301848))]:
        c = counts[name]
        assert (c['rounds'], c['candidates'], c['proactive'], c['reused'], c['draft_calls'],
                c['up'] + c['down']) == values


@pytest.mark.parametrize('arm', ['DSD', 'DSSD', 'TK', 'L3x3', 'M3x3', 'L8x8', 'M4x0'])
def test_single_user_additive_or_overlap_clock(arm, loaded):
    p = loaded[0]
    prices = r.s.P
    def cost(kv, prefix, count):
        if not count:
            return 0.
        if arm[0] != 'M':
            return prices.base_end * count + (.5 * (prefix - kv - 1) if kv else 0.)
        total = 0.
        for j in range(count):
            q = prefix + j - kv
            total += prices.latency(Forward('edge', 'decode', kv, q), 1, kv, q)
            kv += q
        return total
    for rtt in (10., 150.):
        # Make either branch win; there is no load, disturbance or other user.
        clock = Shock('wan', ('r10' if rtt == 10 else 'r150',), (1.,), (0, 0, 0, 0))
        engine = r.Peer([p], clock, arm)
        row, = engine.run()
        expected = 0.
        for w in row.turns:
            base = p.prompt_len + w.t
            kv = base - 1 if w.t else 0
            q = base + w.m - kv
            cloud = prices.latency(Forward('cloud', 'verify', kv, q), 1, kv, q)
            wan = 0. if arm == 'TK' and w.m == 0 else (w.up + w.down) * .008 / 20 + rtt
            first = cost(w.kv, base + w.m - w.fresh, w.fresh)
            ahead = cost(base + w.m - 1, base + w.m, w.proactive)
            expected += first + max(ahead, cloud + wan)
            if not w.t:
                assert row.first == pytest.approx(expected, abs=1e-7)
        assert row.finish == pytest.approx(expected, abs=1e-7)


def test_cold_price_applies_once_to_each_private_chain(loaded):
    from experiments.exp.peers_20261219 import prefill as pf

    p = loaded[0]
    clock = shocks('still', 25)
    pre = pf.points()
    cold = pf.interpolate(pre, p.prompt_len)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pf, 'COLD', {p.prompt_len: cold}, raising=False)
        for arm in ('L3x3', 'TK', 'DSSD', 'DSD', 'M3x3'):
            base, = r.Peer([p], clock, arm).run()
            alt, = pf.ColdPeer([p], clock, arm).run()
            diff = 0 if arm.startswith('M') else cold - r.s.P.base_end
            assert alt.finish - base.finish == pytest.approx(diff, abs=1e-7)
            assert alt.end_ms - base.end_ms == pytest.approx(diff, abs=1e-7)
        e = pf.ColdCurrent([p], r.s.P, r.s.S, clock, r.s.ARMS['batch5'])
        row, = e.run()
        assert row.calls > 1
        assert row.end_ms == pytest.approx(cold + (row.calls - 1) * r.s.P.base_end + row.extra_kv * .5)


def test_same_timeline_as_frozen_slots_without_clock_change(loaded):
    clock = shocks('mix', 99332)
    original = r.Slots(loaded, r.s.P, r.s.S, clock, r.s.ARMS['batch5'])
    before = original.run()
    after = r.engine(loaded, clock, 'batch5', 'snapshot').run()
    assert [(x.finish, x.first, x.wan_bytes) for x in before] == [
        (x.finish, x.first, x.wan_bytes) for x in after]
