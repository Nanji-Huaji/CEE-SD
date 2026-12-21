"""One extra Draft token vs sending now, in a single synchronized wave.

For each held-out path, sample one decision uniformly over its actual send-rule
trajectory. All users arrive at zero and the shared edge/cloud drain without
replacement. Positive gain means sending m+1 finished earlier than sending m.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from random import Random

from simulator.engine import Config, Engine
from simulator.headroom import pack
from simulator.protocol import Forward, Packet
from simulator.windows import LIMIT, Rule, decide, load_paths, replay
from tools.window_headroom import BASE, inputs
from tools.window_sweep import DEFAULT_LUT, NETWORKS, OVERHEAD, USERS, Prices, to_csv

SEED = 20261217


@dataclass(frozen=True)
class Point:
    t: int
    little: int
    i: int
    m: int
    sent: int
    cut: int  # step index immediately after producing m, before sending or extending

    @property
    def d(self):
        return self.m - self.i - 1


def candidates(path, rule, original):
    """Walk the original sends, not a grid of hypothetical target prefixes."""
    t = 0
    for j, op in enumerate(original.steps):
        if not isinstance(op, Packet):
            continue
        if op.link == 'wan_up':
            little, i, sent = decide(rule, LIMIT-t, path.little[t], path.draft[t])
            # The original policy cap can bind before the physical cap of 9.
            # Each unsent tail token is one edge decode before this WAN packet.
            for m in range(i+1, min(sent+1, i+10, LIMIT-t-1)):
                yield Point(t, little, i, m, sent, j-(sent-m))
        t += op.deliver


def branch(path, rule, point, plus):
    """Force one send width. Recompute all later decisions at reached prefixes."""
    actions, commits, output = [], [], []
    forced_k = None
    while len(output) < len(path.target):
        t = len(output)
        draft = path.draft[t]
        # Fixed tail only at the intervention: never inspect confidence beyond
        # the selected send, even if the original rule would have gone farther.
        active = Rule(rule.little, point.d+plus) if t == point.t else rule
        little, i, m = decide(active, LIMIT-t, path.little[t], draft)
        actions.append((little, i, m))
        a = 0
        while a < m and t+a < len(path.target) and draft[a][0] == path.target[t+a]:
            a += 1
        output.extend(token for token, _ in draft[:a])
        output.extend(path.target[t+a:t+a+1])  # correction/bonus unless EOS or exhausted
        commits.append(len(output)-t)
        if t == point.t:
            if (little, i, m) != (point.little, point.i, point.m+plus):
                raise ValueError('Intervention changed the initial verification or hit a cap')
            forced_k = commits[-1]
    plan = pack(path, actions, str(rule)).plan
    deliveries = [op.deliver for op in plan.steps if isinstance(op, Packet) and op.deliver]
    if forced_k is None or tuple(output) != path.target or deliveries != commits:
        raise ValueError('Missed intervention or inconsistent target output')
    return plan, forced_k


class Wave(Engine):
    """Run exactly the given rid-ordered programs, with no closed-loop refill."""
    def __init__(self, plans, cfg, prices, rid, cut):
        super().__init__(plans, cfg, prices, record=True)
        self.deck = list(reversed(plans))  # Engine.arrive pops from the end
        self.at = rid, cut
        self.history = []
        self.prefix = None

    def arrive(self, user):
        if self.sent < self.cfg.users:
            super().arrive(user)

    def advance(self, req):
        if self.prefix is None:
            self.history.append((self.now, req.rid, req.pos, req.delivered))
            if (req.rid, req.pos) == self.at:
                # Compare all users' step starts, GPU dispatches and completions
                # up to (but not including) the first different instruction.
                self.prefix = self.history, self.timeline, [(r.rid, r.finish) for r in self.finished]
                self.timeline = None
        super().advance(req)


def run_wave(plans, cfg, prices, rid, cut):
    sim = Wave(plans, cfg, prices, rid, cut)
    result = sim.run()
    requests = sorted(result.completed, key=lambda r: r.rid)
    if (sim.prefix is None or sim.sent != len(plans) or len(requests) != cfg.users
            or any(dev.used for dev in result.devices.values())):
        raise ValueError('Wave missed the intervention or did not drain')
    for j, (req, plan) in enumerate(zip(requests, plans, strict=True)):
        if (req.rid != j or req.user != j or req.plan is not plan or req.arrival != 0
                or req.delivered != plan.tokens):
            raise ValueError('Changed arrival order, request identity or output length')
    return requests[rid].latency, result.stop, sim.prefix


def pair(net, cfg, prices, rule, path, plans, pos):
    original = plans[pos]
    key = f'{SEED}:{path.index}:{path.temp}'
    points = list(candidates(path, rule, original))
    draw = Random('point:'+key).randrange(len(points))
    point = points[draw]
    rng = Random('wave:'+key)
    peers = rng.sample([p for j, p in enumerate(plans) if j != pos], cfg.users-1)
    rid = rng.randrange(cfg.users)

    stop, k0 = branch(path, rule, point, 0)
    plus, k1 = branch(path, rule, point, 1)
    cut = point.cut
    send, decode, later = stop.steps[cut], plus.steps[cut], plus.steps[cut+1]
    if not (original.steps[:cut] == stop.steps[:cut] == plus.steps[:cut]
            and isinstance(send, Packet) and send.link == 'wan_up'
            and isinstance(decode, Forward) and (decode.device, decode.kind) == ('edge', 'decode')
            and later == Packet('wan_up', send.size+8) and k1-k0 in (0, 1)):
        raise ValueError('Not a single extra Draft token from the same state')
    if point.sent in (point.m, point.m+1) and original != (stop if point.sent == point.m else plus):
        raise ValueError('Original send action did not reproduce the original program')

    def evaluate(target):
        wave = peers[:rid] + [target] + peers[rid:]
        return run_wave(wave, cfg, prices, rid, cut)

    stop_ms, batch_stop_ms, stop_prefix = evaluate(stop)
    plus_ms, batch_plus_ms, plus_prefix = evaluate(plus)
    if stop_prefix != plus_prefix:
        raise ValueError('Branch histories differ before the intervention')
    steps, _, _ = stop_prefix
    action_ms, _, _, prefix_tokens = steps[-1]
    if prefix_tokens != point.t:
        raise ValueError('Intervention at the wrong target prefix')
    return dict(net=net, users=cfg.users, index=path.index, temp=path.temp, t=point.t,
                m=point.m, i=point.i, d=point.d,
                decision='continue' if point.m < point.sent else 'stop', extra=k1-k0,
                stop_ms=stop_ms, plus_ms=plus_ms, gain_ms=stop_ms-plus_ms,
                batch_gain_ms=batch_stop_ms-batch_plus_ms,
                batch_stop_ms=batch_stop_ms, batch_plus_ms=batch_plus_ms,
                stop_k=k0, plus_k=k1, original_m=point.sent, little=point.little,
                candidates=len(points), draw=draw, rid=rid, action_ms=action_ms)


def cell(job):
    net, users, rule = job
    bw, rtt = NETWORKS[net]
    cfg = Config(rate=0, users=users, requests=users, batch=16, cloud_kv=24576,
                 wan_mbps=bw, wan_rtt=rtt)
    prices = Prices(DEFAULT_LUT)
    prices.configure(rule, OVERHEAD)
    paths = load_paths(BASE, 'test')
    if len(paths) != 96 or prices.edge_extra != .05 or prices.end_ms != prices.base_end:
        raise ValueError('Unexpected test set or send decision fees')
    plans = [replay(path, rule).plan for path in paths]
    return [pair(net, cfg, prices, rule, path, plans, j) for j, path in enumerate(paths)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=12)
    args = parser.parse_args()
    frozen = inputs(BASE)
    jobs = []
    for net in NETWORKS:
        for users in USERS:
            rule, = (Rule(**r['rule']) for r in frozen if r['policy'] == 'send'
                     and (r['net'], r['users']) == (net, users))
            if rule.policy != 'send':
                raise ValueError('Expected the frozen send-only rule')
            jobs.append((net, users, rule))
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for block in pool.map(cell, jobs) for row in block]
    to_csv(args.out/'pairs.csv', rows)
    print(f'{len(rows)} paired requests; synchronized single waves, no refill')


if __name__ == '__main__':
    main()
