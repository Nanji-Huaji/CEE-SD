"""The frozen network sweep must change actual bills and policy inputs together."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.baselines.runtime import _configure_ntt_trace
from src.baselines.simulators import _make_comm_simulator
from src.baselines_helpers import _finalize_comm_metrics
from src.comm_accounting import CommEnv
from src.communication import configure_ntt_trace
from tools import cee_network as net


def test_grid_and_fresh_split():
    test = net.indices()
    assert len(test) == len(set(test)) == 256 and min(test) >= 400 and max(test) < 1319
    assert not set(test).intersection(net.ct.split_indices()['test'] + net.ct.old.split_indices()['test'])
    assert len(set(net.GRID)) == 16 and len(net.SCENARIOS) == 20
    jobs = list(net.plan(net.SCENARIOS.values(), net.TEMPS, 0))
    assert len(jobs) == len(set(jobs)) == 20*6*4
    assert all((arm == 'v3') == (v == 'rejection') for _, _, arm, v in jobs)
    for s, t in ((net.PANEL, [.5, .5]), (net.PANEL*2, [0.])):
        with pytest.raises(ValueError):
            list(net.plan(s,t,0))


def test_historical_default(tmp_path):
    a, _ = net.ct.configure(tmp_path, 'fixed', 'shared_match', .8)
    assert a.use_stochastic_comm and a.comm_trace_mode == 'static' and a.min_bandwidth_mbps == 2
    assert a.edge_cloud_bandwidth == 20 and a.ntt_ms_edge_cloud == 50 and a.batch_delay == .05


@pytest.mark.parametrize('network', net.SCENARIOS.values(), ids=list(net.SCENARIOS))
def test_actual_simulator_and_audit(tmp_path, network):
    args, _ = net.ct.configure(tmp_path, 'fixed', 'shared_match', .8, network=network)
    configure_ntt_trace([])
    try:
        _configure_ntt_trace(args)
        comm = _make_comm_simulator(CommEnv.from_args(args), precise=args.use_precise,
                                    use_stochastic_comm=args.use_stochastic_comm,
                                    ntt_ms_edge_cloud=args.ntt_ms_edge_cloud,
                                    ntt_ms_edge_end=args.ntt_ms_edge_end,
                                    edge_end=args.edge_end_bandwidth, cloud_end=args.cloud_end_bandwidth,
                                    mode=args.comm_trace_mode)
        comm.coalesce_rounds = True
        comm.simulate_transfer(80, 'edge_end')
        states = []
        scale = lambda x: math.log10(x+1) / math.log10(1001)
        rounds = 20
        for i in range(rounds):
            comm.set_round(i)
            states.append(np.array([scale(comm.bandwidth_edge_cloud_mbps), min(comm.ntt_edge_cloud_ms/100, 1)]))
            comm.simulate_transfer(48, 'edge_end')
            comm.simulate_transfer(200, 'edge_cloud')
            comm.simulate_transfer(160, 'edge_cloud')
        comm.flush_round()
        seconds = comm.edge_end_comm_time + comm.edge_cloud_comm_time
        queue = args.batch_delay * rounds
        m = dict(target_forward_times=rounds, connect_times=comm.connect_times,
                 edge_cloud_data_bytes=comm.edge_cloud_data, edge_end_data_bytes=comm.edge_end_data,
                 cloud_end_data_bytes=comm.cloud_end_data, edge_end_comm_time=comm.edge_end_comm_time,
                 computation_time=1., communication_time=seconds, queuing_time=queue, wall_time=seconds+queue+1.)
        _finalize_comm_metrics(m, comm, args)
        p = SimpleNamespace(frozen=True, agent=SimpleNamespace(memory=[]), bw_scaling='log',
                            latency_scaling='centi', state_history=states, _scale_bandwidth=scale)
        audit = network.audit(m, {'main': (p, None)})
        assert audit['scenario'] == network.name
        if network.mode == 'constant':
            assert comm.edge_cloud_comm_time == pytest.approx(rounds*(360*8/network.bw_mbps/1e6+network.ntt_ms/1000))
        else:
            assert len(set(audit['edge_cloud_bandwidth_history'])) > 1
        m['queuing_time'] += .05
        with pytest.raises(RuntimeError, match='queue'):
            network.audit(m, {})
        m['queuing_time'] -= .05
        p.state_history[-1][1] += .05
        with pytest.raises(RuntimeError, match='policy latency'):
            network.audit(m, {'main':(p,None)})
    finally:
        configure_ntt_trace([])
