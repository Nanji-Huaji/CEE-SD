"""Deterministic protocol, device, transport and queueing checks (no GPU)."""

import json
from pathlib import Path

import pytest

from simulator.engine import Config, Engine
from simulator.experiment import baseline_check, describe_request, run_sweep, summarize
from simulator.pricing import MeasuredPrices, SinglePrices
from simulator.protocol import Forward, compile_trace

RAW = Path("experiments/exp/ce_arch_20261217/runs/trial-02/raw")


def fixture(arm="A", n=4):
    # All-accepted, then mismatch: next proposer has a two-token catch-up.
    w, steps = {
        "A": ("ar", [[0, 0, 0, 1, 0, 0]]*n),
        "C": ("2", [[0, 2, 2, 3, 0, 0], [0, 2, 0, 1, 0, 0]]),
        "F": ("2", [[0, 2, 2, 3, 0, 0], [0, 2, 0, 1, 0, 0]]),
        "E": ("1+1", [[1, 3, 3, 4, 0, 0], [0, 2, 1, 1, 0, 0]]),
    }[arm]
    return dict(arm=arm, prompt_len=320, window=w, trace=steps,
                gen_ids=[1]*sum(r[3] for r in steps), index=11, temp=.2)


def simulate(row, *, record=True, **kwargs):
    cfg = Config(**kwargs)
    return Engine([compile_trace(row)], cfg, SinglePrices(), record=record).run()


@pytest.mark.parametrize("arm", list("ACEF"))
def test_single_user_legacy_bill_and_reservations(arm):
    assert baseline_check([fixture(arm)])["max_absolute_ms"] < 1e-8
    result = simulate(fixture(arm), requests=1)
    r = result.completed[0]
    assert describe_request(r)["ttft_ms"] < r.latency
    assert not r.edge_wait and not r.cloud_wait and not r.link_wait
    assert all(not d.used and not d.queue for d in result.devices.values())
    assert bool(r.end_ms) == (arm in "CE")
    assert bool(r.edge_ms) == (arm in "EF")


def test_forward_rollback_widths():
    ops = [x for x in compile_trace(fixture("E")).steps if isinstance(x, Forward)]
    assert [(x.device, x.kv, x.q) for x in ops] == [
        ("end", 0, 320), ("edge", 0, 321), ("edge", 321, 1), ("cloud", 0, 323),
        ("end", 320, 4), ("edge", 322, 3), ("edge", 324, 1), ("cloud", 323, 3),
    ]
    ops = [x for x in compile_trace(fixture("F")).steps if isinstance(x, Forward)]
    assert ops[3].device == "edge" and ops[3].q == 2


def test_streaming_does_not_occupy_gpu_or_wait_for_downlink():
    result = simulate(fixture("A", 8), requests=1, wan_rtt=1000)
    r = result.completed[0]
    assert r.first > result.timeline[-1][1]
    assert r.finish-r.first == pytest.approx(7*r.cloud_ms/8)
    assert r.wan_bytes == r.lan_bytes == (320+1+8)*8
    assert r.latency < 1200


def test_batch_one_round_robin_and_shared_wire():
    x = simulate(fixture(), requests=3, users=3)
    # Closed-loop replacement 3 may already be running when 2's reply arrives.
    assert [ids for _, _, _, ids, _, _ in x.timeline[:12]] == [(0,), (1,), (2,)]*4
    assert all(a[1] <= b[0] for a,b in zip(x.timeline, x.timeline[1:]))
    a, b, c = x.completed
    assert 0 == a.link_wait < b.link_wait < c.link_wait
    assert min(r.cloud_wait for r in x.completed) > 0
    assert x.tokens_in_window == 12
    assert x.busy_ms["cloud"] == pytest.approx(sum(min(b,x.stop)-a for a,b,*_ in x.timeline))
    assert x.busy_ms["edge0"] == 0


def test_network_wait_releases_edge_and_multiple_edges_overlap():
    x = simulate(fixture("F"), requests=2, users=2, wan_rtt=500)
    edge = [t for t in x.timeline if t[2]=="edge0"]
    assert {t[3] for t in edge[:4]} == {(0,), (1,)}
    assert edge[3][1] < next(t[0] for t in x.timeline if t[2]=="cloud")
    y = simulate(fixture("F"), requests=2, users=2, edges=2)
    assert y.timeline[0][:2] == y.timeline[1][:2]
    assert {t[2] for t in y.timeline[:2]} == {"edge0", "edge1"}
    assert y.completed[-1].cloud_wait > 0


def test_poisson_same_input_order_and_arrivals_for_each_arm():
    def run(arm):
        rows = [dict(fixture(arm), index=i) for i in range(7)]
        cfg = Config(requests=28, rate=17.1, seed=56)
        x = Engine([compile_trace(r) for r in rows],cfg,SinglePrices()).run()
        assert x.served_before_drain + x.backlog == cfg.requests
        assert all(not d.used for d in x.devices.values())
        return sorted((r.rid, r.arrival, r.plan.index) for r in x.completed)
    a = run("A")
    assert a == run("C") == run("E") == run("F")
    assert len({t for _, t, _ in a}) == 28


def test_kv_admission_waits_while_residents_can_make_progress():
    x = simulate(fixture("E"), users=4, edge_kv=464, cloud_kv=464, requests=24)
    assert x.devices["edge0"].peak == 464
    assert max(r.kv_wait for r in x.completed) > 0
    assert all(r.kv_wait <= r.cloud_wait+r.edge_wait for r in x.completed)
    with pytest.raises(ValueError, match="KV pool"):
        simulate(fixture(), requests=1, cloud_kv=463)


@pytest.mark.parametrize("arm", ["E", "F"])
def test_edge_kv_released_only_after_final_target_confirmation(arm):
    x = simulate(fixture(arm), users=2, requests=2, edge_kv=464, wan_rtt=500)
    last_target = max(b for _, b, d, ids, *_ in x.timeline
                      if d == "cloud" and ids == (0,))
    second_edge = min(a for a, _, d, ids, *_ in x.timeline
                      if d == "edge0" and ids == (1,))
    assert second_edge == pytest.approx(last_target + 250 + 12 * .008 / 20)


def test_window_boundaries_goodput_and_no_time_loss():
    cfg = Config(users=4, requests=23, warmup=31)
    x = Engine([compile_trace(fixture("E"))],cfg,SinglePrices()).run()
    assert x.start > 0
    s, rows = summarize(x,cfg,1)
    assert len(rows) == 23 and all(x.start <= r["finish_ms"] <= x.stop for r in rows)
    assert s["goodput_rps"] == 0 and s["user_tps"] == s["system_tps"]/4
    assert 0 < s["cloud_util"] <= 1 and 0 < s["edge_util"] <= 1
    assert summarize(x, cfg, 1e6)[0]["goodput_rps"] == s["request_rps"]


@pytest.mark.parametrize("kw", [dict(rate=-1),dict(users=0),dict(rate=2,users=3),
    dict(wan_mbps=0),dict(wan_rtt=float("nan")),dict(batch_tokens=-1),dict(requests=0)])
def test_bad_configuration(kw):
    with pytest.raises(ValueError):
        Config(**kw)


def test_fixed_prices_cannot_extrapolate():
    with pytest.raises(ValueError,match="LUT"):
        simulate(fixture(),batch=2)


@pytest.mark.skipif(not RAW.is_dir(), reason="Optional real capture not installed")
def test_real_paired_rows_and_outputs(tmp_path):
    from csv import DictReader
    out = tmp_path/"experiment"
    run_sweep(RAW,out,prices=SinglePrices(),cfg=Config(requests=6),policies=["validated"],
              temps=[.8],users=[1,3],rates=[1],slo_ms=10000)
    meta = json.loads((out/"run.json").read_bytes())
    assert sum(a["checked"] for a in meta["no_contention"].values()) == 192
    with (out/"summary.csv").open() as f:
        assert len(list(DictReader(f))) == 12
    with (out/"requests.csv").open() as f:
        assert len(list(DictReader(f))) == 72


def grid(tmp_path):
    # Deliberately linear synthetic fixture for exact interpolation only.
    data = dict(metadata={}, rows=[], prefill_verify=[], holdout=[])
    for d in ("edge", "cloud"):
        def record(b,kv,q,keep,device=d):
            ms = 2 + b*2 + kv*.001 + q*.1 + (3 if device == "cloud" else 0)
            return dict(batch=b,kv=kv,q=q,device=device,ms=ms,samples_ms=[ms],logits_to_keep=keep)
        for b in (1,4):
            for kv in (128,576):
                for q in (1,16):
                    data["rows"].append(record(b,kv,q,q))
        for q in (256,448):
            data["rows"].append(record(1,0,q,1))
            data["prefill_verify"].append(record(1,0,q,16))
        data["holdout"].append(record(2,320,6,6))
    p=tmp_path/"grid.json"
    p.write_text(json.dumps(data))
    return p


def test_grid_holdout_is_not_used_and_out_of_range_raises(tmp_path):
    path=grid(tmp_path)
    lut=MeasuredPrices(path)
    assert lut.validate()["cloud"]["mape"] < 1e-12
    assert lut.lookup("edge","cached",2,320,6) == pytest.approx(6.92)
    assert lut.lookup("edge","verify",1,0,321) == pytest.approx(36.1)
    for pos in [(17,320,1),(2,577,8),(4,100,2),(1,384,17)]:
        with pytest.raises(ValueError,match="Outside"):
            lut.lookup("edge","cached",*pos)
    table=json.loads(path.read_bytes())
    table["holdout"][0].update(ms=1, samples_ms=[1])
    path.write_text(json.dumps(table))
    lut2=MeasuredPrices(path)
    assert lut2.validate()["edge"]["mape"] > 1
    assert lut2.lookup("edge","cached",2,320,6) == pytest.approx(6.92)
    table['rows'][2]['ms']=-1
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError,match="Invalid sample"):
        MeasuredPrices(path)


def test_continuous_batches_mix_roles_without_charging_per_request(tmp_path):
    prices=MeasuredPrices(grid(tmp_path))
    plans=[compile_trace(fixture(a)) for a in ("A","E","C","F")]
    c=Config(batch=4,users=12,requests=80,wan_rtt=1,edges=2)
    x=Engine(plans,c,prices,record=True).run()
    assert x.devices['cloud'].mixed > 0
    assert any(len(ids)==4 for _,_,_,ids,_,_ in x.timeline)
    for a,b,name,ids,kv,q in x.timeline:
        assert len(ids) == len(set(ids)) <= c.batch
        assert (kv or len(ids)==1) and len(ids)*q <= c.batch_tokens
        assert b-a == pytest.approx(prices.lookup('cloud' if name=='cloud' else 'edge',
              'cached' if kv else 'decode',len(ids),kv,q))
    assert sum(r.cloud_ms for r in x.completed) > x.busy_ms['cloud']
    for r in x.completed:
        describe_request(r)


def test_warmup_and_measurement_include_whole_simultaneous_batches(tmp_path):
    plans = [compile_trace(fixture("A"))]
    prices = MeasuredPrices(grid(tmp_path))
    cfg = Config(batch=2, users=2, edges=2, warmup=1, requests=1)
    x = Engine(plans, cfg, prices).run()
    stats, records = summarize(x, cfg, 10000)
    assert x.stop > x.start > 0
    assert stats["requests"] == len(records) == 2
    assert x.tokens_in_window == 8
    assert {r["finish_ms"] for r in records} == {x.stop}
    assert all(r["arrival_ms"] == x.start for r in records)


def test_kv_and_token_limits_fail_closed(tmp_path):
    plans=[compile_trace(fixture('F'))]
    prices=MeasuredPrices(grid(tmp_path))
    with pytest.raises(ValueError,match='budget'):
        Engine(plans,Config(batch=4,batch_tokens=12),prices).run()
    x=Engine(plans,Config(batch=4,users=10,requests=32,edge_kv=928),prices).run()
    assert max(x.devices['edge0'].histogram)<=2
    assert x.devices['edge0'].peak==928
