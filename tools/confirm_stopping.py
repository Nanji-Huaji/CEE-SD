"""Single-user F: frozen risk rule, causal one-step ridge, clairvoyant DP.

python -B -S -m tools.confirm_stopping fit NEW_FOLDER
python -B -S -m tools.confirm_stopping test NEW_FOLDER DATA_ROOT

All three send one candidate on the first round. The oracle knows future
verification outcomes but may send only prefixes of the current local branch.
It is a bound under these prices and this action set, not a usable controller.
"""
import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from simulator.engine import Config, Engine
from simulator.protocol import Forward, Packet, Program
from simulator.send_shortcut import single, width
from simulator.send_value import committed, dot, ridge
from simulator.windows import EOS, LIMIT, Rule, load_paths
from tools.ce_arch_cost import COST
from tools.window_headroom import BASE
from tools.window_sweep import DEFAULT_LUT, NETWORKS, OVERHEAD, Prices, digest, manifest, to_csv

SHORTCUT = Path('experiments/exp/marginal_routes_20261218/shortcut/frozen.json')
CAP = 10
PENALTY = .001
ARMS = ('risk', 'ridge', 'oracle')
FEATURES = ('bias', 'm/10', 'last', 'minimum', 'risk', 'product', 'product_squared',
            'product_last', 'product_width', 'near', 'product_near', 'local_eos',
            'sampled', 'sampled_product', 'digit', 'space')


def config(net):
    bw, rtt = NETWORKS[net]
    return Config(requests=1, wan_mbps=bw, wan_rtt=rtt, cloud_kv=24576)


def prices():
    p = Prices(DEFAULT_LUT)
    p.configure(Rule(1, 9, draft_threshold=1.), OVERHEAD)
    return p


def bound(t):
    # Remaining generation BUDGET, never distance to a future target EOS.
    return 1 if not t else min(CAP, max(1, LIMIT-t-1))


def features(local, m, t, temp):
    # Only the m paid-for draws are visible. No target or next sampled ID.
    risk, product, minimum, eos = 0., 1., 1., False
    for j in range(m):
        token, q = local[j]
        risk += 1-q
        product *= q
        minimum = min(minimum, q)
        eos |= token == EOS
    near = min(1., (LIMIT-t-m-1)/CAP)
    sampled = float(bool(temp))
    return (1., m/CAP, q, minimum, risk, product, product**2, product*q,
            product*m/CAP, near, product*near, float(eos), sampled, sampled*product,
            float(15 <= token <= 24), float(token == 220))


def predict(local, t, temp, coef):
    m = 1
    while m < bound(t) and dot(coef, features(local, m, t, temp)) > 0:
        m += 1
    return m


@dataclass(frozen=True)
class Node:
    opening: tuple  # indexed by missing edge KV tokens; [0] used only for prefill
    moves: list     # (rest of round in ms, next committed position, next KV gap)
    risk: int
    oracle: int
    gains: tuple    # stop at m minus stop at m+1, then risk continuation for BOTH


def solve(path, cfg, p, threshold):
    """Backward induction. The first edge call is sunk for every send length.

    After round t the cloud is always one token short. The edge is two short
    if all proposals plus a bonus committed, one short on correction. Thus the
    incoming gap changes the opening cost, not the ordering of send lengths.
    """
    n = len(path.target)
    nodes = [None]*n
    risk = [None]*n + [(0.,)*3]
    best = [None]*n + [(0.,)*3]
    lan, wan = .008/cfg.lan_mbps, .008/cfg.wan_mbps
    prompt = path.prompt_len*8 + (8 if path.temp else 0)
    for t in reversed(range(n)):
        prefix = path.prompt_len+t
        if t:
            opening = (None,) + tuple(p.lookup('edge', 'cached', 1, prefix-g, g)+p.edge_extra
                                      for g in (1, 2))
        else:
            opening = (p.lookup('edge', 'decode', 1, 0, prefix)+p.edge_extra
                       + cfg.lan_rtt+prompt*(lan+wan),)
        moves, ref_q, opt_q = [], [], []
        tail = 0.
        for m in range(1, bound(t)+1):
            if m > 1:
                tail += p.lookup('edge', 'cached', 1, prefix+m-2, 1)+p.edge_extra
            cloud_kv = prefix-1 if t else 0
            cloud = p.lookup('cloud', 'cached' if t else 'verify', 1,
                             cloud_kv, prefix+m-cloud_kv)
            k = committed(path, t, m)  # compares path.draft[t][:m], stops at first mismatch
            u, gap = t+k, 2 if k == m+1 else 1
            now = tail+cloud+cfg.wan_rtt+(8*m+12)*wan+cfg.lan_rtt+(4+8*k)*lan
            moves.append((now, u, gap))
            ref_q.append(now+risk[u][gap])
            opt_q.append(now+best[u][gap])
        base = width(path.draft[t], LIMIT-t, CAP, threshold) if t else 1
        optimum = min(opt_q)
        risk[t] = tuple(v+ref_q[base-1] if v is not None else None for v in opening)
        best[t] = tuple(v+optimum if v is not None else None for v in opening)
        nodes[t] = Node(opening, moves, base, 1+opt_q.index(optimum),
                        tuple(a-b for a, b in zip(ref_q, ref_q[1:])))
    return nodes, risk[0][0], best[0][0]


def samples(paths, cfg, p, threshold):
    for path in paths:
        nodes, _, _ = solve(path, cfg, p, threshold)
        for t, node in enumerate(nodes):
            for m, gain in enumerate(node.gains, 1):
                yield features(path.draft[t], m, t, path.temp), gain


def actions(path, nodes, arm, coef):
    if arm not in ARMS:
        raise ValueError(arm)
    t = gap = 0
    cost = 0.
    widths = []
    while t < len(nodes):
        node = nodes[t]
        m = (predict(path.draft[t], t, path.temp, coef) if arm == 'ridge'
             else getattr(node, arm))
        widths.append(m)
        cost += node.opening[gap]
        now, t, gap = node.moves[m-1]
        cost += now
    return widths, cost


def program(path, widths):
    """Independent DES program: explicitly roll back physical caches after each reply."""
    prompt = 8*path.prompt_len + (8 if path.temp else 0)
    steps = [Packet('lan_up', prompt, 1)]
    t = edge = cloud = 0
    for m in widths:
        if t >= len(path.target) or not 1 <= m <= bound(t):
            raise ValueError('Invalid send schedule')
        prefix = path.prompt_len+t
        for j in range(m):
            steps.append(Forward('edge', 'decode', edge, prefix+j-edge))
            edge = prefix+j
        k = committed(path, t, m)
        steps.extend((Packet('wan_up', 8*m+(0 if t else prompt)),
                      Forward('cloud', 'verify', cloud, prefix+m-cloud, t+k == len(path.target)),
                      Packet('wan_down', 12), Packet('lan_down', 4+8*k, 1, k)))
        t += k
        cloud = prefix+k-1
        edge = min(edge, cloud)
    if t != len(path.target):
        raise ValueError('Incomplete send schedule')
    return Program('F', path.index, path.temp, 'probe', t, path.prompt_len+144, tuple(steps), False)


def replay(path, cfg, p, threshold, coef):
    nodes, baseline, minimum = solve(path, cfg, p, threshold)
    control = single(path, 'F', CAP, threshold, send_first=True).plan
    rows = []
    for arm in ARMS:
        widths, estimate = actions(path, nodes, arm, coef)
        plan = program(path, widths)
        if arm == 'risk' and plan.steps != control.steps:
            raise ValueError('Frozen F risk control changed')
        request, = Engine([plan], cfg, p).run().completed
        expected = {'risk': baseline, 'oracle': minimum, 'ridge': estimate}[arm]
        error = max(abs(expected-request.latency), abs(estimate-request.latency))
        if (error > 1e-8 or request.latency < minimum-1e-8 or request.delivered != len(path.target)
                or (rows and rows[0]['ttft_ms'] != request.first)):
            raise ValueError('Incorrect DP, first send or engine replay')
        rows.append(dict(strategy=arm, tokens=request.delivered, ms=request.latency,
                         ttft_ms=request.first, rounds=len(widths), sent=sum(widths),
                         edge_ms=request.edge_ms, cloud_ms=request.cloud_ms, wire_ms=request.wire_ms,
                         lan_bytes=request.lan_bytes, wan_bytes=request.wan_bytes,
                         check_error_ms=error, widths=':'.join(map(str, widths)),
                         commits=':'.join(str(s.deliver) for s in plan.steps
                                          if isinstance(s, Packet) and s.deliver)))
    return rows


def inputs():
    original = json.loads(SHORTCUT.read_bytes())
    choices = {r['net']: r['picks']['F_risk'] for r in original['policies'] if r['users'] == 1}
    if set(choices) != set(NETWORKS) or any(r['arm'] != 'F' or r['cap'] != CAP
                                            or not r['threshold'] > 0 for r in choices.values()):
        raise ValueError('Unexpected archived policy')
    return dict(thresholds={k: v['threshold'] for k, v in choices.items()},
                networks={k: list(v) for k, v in NETWORKS.items()}, cap=CAP, first=1,
                overhead_ms=OVERHEAD, features=list(FEATURES), penalty=PENALTY,
                shortcut_sha256=digest(SHORTCUT), lut_sha256=digest(DEFAULT_LUT),
                cost_sha256=digest(COST), script_sha256=digest(Path(__file__)))


def prompt_ids(root, split):
    return {x['index']: x['prompt_id'] for x in json.loads((root/'inputs.json').read_bytes())
            if x['split'] == split}


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def fit(folder):
    folder.mkdir(parents=True, exist_ok=False)
    spec, p = inputs(), prices()
    data = load_paths(BASE, 'valid')
    ids = prompt_ids(BASE, 'valid')
    if len(ids) != 12 or len(data) != 24:
        raise ValueError('Expected 12 historical validation prompts at both temperatures')
    models = {}
    for net, threshold in spec['thresholds'].items():
        coef, count = ridge(samples(data, config(net), p, threshold), penalty=PENALTY)
        models[net] = dict(coef=coef, count=count)
    file = folder/'frozen.json'
    write(file, dict(spec=spec, models=models, fit_split='valid', prompt_ids=ids,
                     fit_sha256=manifest(BASE)))
    write(folder/'lock.json', dict(frozen_sha256=digest(file)))
    print('Locked', digest(file), {net: r['count'] for net, r in models.items()})


def aggregate(rows):
    """Pool tokens and time before dividing; pair temperatures within a prompt."""
    total = {k: sum(r[k] for r in rows) for k in ('tokens', 'ms', 'rounds', 'sent')}
    return dict(**total, tps=1000*total['tokens']/total['ms'],
                gain_pct=100*(sum(r['base_ms'] for r in rows)/total['ms']-1))


def evaluate(folder, root):
    file = folder/'frozen.json'
    sha = digest(file)
    frozen = json.loads(file.read_bytes())
    if (json.loads((folder/'lock.json').read_bytes())['frozen_sha256'] != sha
            or inputs() != frozen['spec']):
        raise ValueError('Modified model or pricing inputs')
    data = load_paths(root, 'test')
    ids = prompt_ids(root, 'test')
    historical = root.resolve() == BASE.resolve()
    if (len(ids) != (48 if historical else 64) or len(data) != 2*len(ids)
            or set(ids.values()).intersection(frozen['prompt_ids'].values())):
        raise ValueError('Wrong test size or overlapping fit/test prompts')
    p = prices()
    rows, prompts, summary = [], [], []
    for net, threshold in frozen['spec']['thresholds'].items():
        coef = frozen['models'][net]['coef']
        cfg = config(net)
        block = []
        for path in data:
            group = replay(path, cfg, p, threshold, coef)
            for r in group:
                base = group[0]['ms']
                block.append(dict(net=net, index=path.index, prompt_id=ids[path.index],
                                  temp=path.temp, threshold=threshold, **r, base_ms=base,
                                  tps=1000*r['tokens']/r['ms'], gain_pct=100*(base/r['ms']-1)))
        rows.extend(block)
        for arm in ARMS:
            subset = [r for r in block if r['strategy'] == arm]
            paired = []
            for index in sorted(ids):
                pair = [r for r in subset if r['index'] == index]
                paired.append(dict(net=net, index=index, prompt_id=ids[index], strategy=arm,
                                   **aggregate(pair)))
            prompts.extend(paired)
            for temp in ('all', 0., .8):
                group = [r for r in subset if temp == 'all' or r['temp'] == temp]
                by_id = paired if temp == 'all' else group
                rec = dict(net=net, temp=temp, strategy=arm, **aggregate(group),
                           prompts=len(by_id), mean_prompt_gain_pct=fmean(r['gain_pct'] for r in by_id),
                           wins=sum(r['gain_pct'] > 1e-9 for r in by_id),
                           ties=sum(abs(r['gain_pct']) <= 1e-9 for r in by_id))
                summary.append(rec)
                if temp == 'all':
                    print(net, arm, *(round(rec[k], 4) for k in ('tps', 'gain_pct', 'mean_prompt_gain_pct')))
    if digest(file) != sha:
        raise ValueError('Frozen model changed during evaluation')
    outputs = {'test.csv': rows, 'prompts.csv': prompts, 'summary.csv': summary}
    for name, values in outputs.items():
        to_csv(folder/name, values)
    audit = dict(frozen_sha256=sha, test_sha256=manifest(root), historical=historical,
                 paths=len(data), engine_replays=len(rows),
                 max_error_ms=max(r['check_error_ms'] for r in rows),
                 sha256={name: digest(folder/name) for name in outputs})
    write(folder/'audit.json', audit)
    print('DES checks', len(rows), 'max error (ms)', audit['max_error_ms'])


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    commands = arg.add_subparsers(dest='command', required=True)
    commands.add_parser('fit').add_argument('folder', type=Path)
    test = commands.add_parser('test')
    test.add_argument('folder', type=Path)
    test.add_argument('data_root', type=Path)
    opt = arg.parse_args()
    if opt.command == 'fit':
        fit(opt.folder)
    else:
        evaluate(opt.folder, opt.data_root)


if __name__ == '__main__':
    main()
