"""Fixed-window CE/CEE: counters, protocol pricing and validation-only selection."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

COST = Path('configs/compute_cost_model_qwen15_orin4090.json')
# Same collection and row filter as COST['target'], except q=1, not q=3..12.
AR_S = 0.013422913857142857
TEMPS = (0.2, 0.8, 0.0)
N_VALID, N_TEST = 12, 48
SINGLE = ('1', '2', '3', '4', '5', '7', '10', '13')
DOUBLE = ('1+1', '1+2', '1+4', '1+6', '1+9', '2+3', '2+5', '3+3', '3+6', '5+5', '5+7')
GRID = dict(A=('ar',), B=SINGLE, C=SINGLE, D=DOUBLE, E=DOUBLE, F=SINGLE)
# Companion fixed policies for interpreting the break-even point, never used to select.
ANCHOR = {'C': '10', 'E': '5+5', 'F': '10'}
SCENARIOS = {f'b{b}-n{n}-q{q}': (b, n, q)
             for b, n, q in [(b, n, 50) for b in (1, 5, 20, 100) for n in (10, 50, 100, 150)]
             + [(20, 0, 0), (20, 10, 0), (20, 50, 0), (20, 50, 100), (20, 150, 150)]}


def widths(arm, window):
    if window not in GRID[arm]:
        raise ValueError(f'Invalid plan: {arm} {window}')
    if arm == 'A':
        return 0, 0
    if arm in 'DE':
        return tuple(map(int, window.split('+')))
    return (0, int(window)) if arm == 'F' else (int(window), 0)


def counters(row, cost):
    """Round format: inner accepted, outer candidates, outer accepted, committed, nnz LAN/WAN."""
    arm, w = row['arm'], row['window']
    l, d = widths(arm, w)
    n, length = len(row['trace']), len(row['gen_ids'])
    if not 0 < length <= 128 or not 0 < n <= length:
        raise ValueError('Invalid length')
    prompt = row['prompt_len'] * 8
    seed = 8 if row['temp'] and arm in 'ACEF' else 0
    lan = wan = prompt + seed
    if arm == 'A':
        if n != length or row['trace'] != [[0, 0, 0, 1, 0, 0]] * length:
            raise ValueError('Invalid autoregressive run')
        # One streamed request with a single admission; not one RPC per token.
        return dict(compute_s=n * AR_S, lan_bytes=lan + length*8,
                    wan_bytes=wan + length*8, rounds=n, exchanges=1, lan_exchanges=1)
    committed = 0
    for j, r in enumerate(row['trace']):
        i, m, a, k, il, ow = r
        if (any(type(x) is not int or x < 0 for x in r) or i > l or a > m
                or not 1 <= k <= a+1 or (j < n-1 and k != a+1)
                or (arm in 'DE' and m != i+1+d)
                or (arm not in 'DE' and (i or m != l+d))):
            raise ValueError('Invalid acceptance or clipping')
        committed += k
        if arm in 'BD' and row['temp']:
            if ow < m or (arm == 'D' and il < l) or (arm == 'B' and il):
                raise ValueError('Missing sparse rows')
            # Full supports in one exchange. Count ties at the filtering boundary.
            wan += 4*m + 8*ow
            lan += (4*l + 8*il) if arm == 'D' else (4*m + 8*ow)
        elif il or ow:
            raise ValueError('Unexpected support payload')
        wan += 8*m + 12
        # B/C relay both frames. D/E forward the whole committed increment since
        # Little cannot reconstruct Draft's correction/extension. F has no Little.
        lan += 8*l + (12 if arm in 'BC' else 4 + 8*k)
    if committed != length:
        raise ValueError('Invalid trace total')
    unit = l*cost['little'] + d*cost['draft'] + cost['target']
    if arm in 'DE':
        unit += cost['draft_verify']
    return dict(compute_s=unit*n, lan_bytes=lan, wan_bytes=wan, rounds=n,
                exchanges=n, lan_exchanges=n+1)


def price(counts, scenario):
    bw, ntt, queue = SCENARIOS[scenario]
    lan = counts['lan_bytes'] * 8e-6/563 + counts['lan_exchanges'] * .000317
    serial = counts['wan_bytes'] * 8e-6/bw
    wait = counts['exchanges'] * (ntt + queue)/1000
    network = lan + serial + wait
    return dict(counts, lan_s=lan, serial_s=serial, wait_s=wait, network_s=network,
                estimate_s=counts['compute_s'] + network)


def select(valid, arms, cost):
    """Fit one fixed window per (temperature, network, arm). Break ties in grid order."""
    curves = defaultdict(list)
    reference = None
    groups = defaultdict(dict)
    for row in valid:
        if row['split'] != 'valid':
            raise ValueError('Selection cannot see test data')
        g = groups[row['arm'], row['window']]
        if row['prompt_id'] in g:
            raise ValueError('Duplicate validation item')
        g[row['prompt_id']] = row
    for arm in arms:
        for w in GRID[arm]:
            g = groups[arm, w]
            keys = {(p, r['index'], r['seed'], r['temp']) for p, r in g.items()}
            if not keys or (reference is not None and keys != reference):
                raise ValueError('Unpaired validation arms')
            reference = keys
            tokens = sum(len(r['gen_ids']) for r in g.values())
            counts = [counters(r, cost) for r in g.values()]
            for s in SCENARIOS:
                seconds = sum(price(c, s)['estimate_s'] for c in counts)
                curves[s, arm].append((seconds/tokens, w))
    return {s: {a: min(curves[s, a], key=lambda pair: pair[0])[1] for a in arms}
            for s in SCENARIOS}


def selected_jobs(choices):
    jobs = {(a, w) for cell in choices.values() for a, w in cell.items()}
    jobs.update((a, w) for a, w in ANCHOR.items() if a in next(iter(choices.values())))
    return sorted(jobs)


def expand(raw, out):
    cost = json.loads(COST.read_bytes())
    info = json.loads((raw/'inputs.json').read_bytes())
    manifest = {(s, i): (p, length) for s, i, p, length in info['manifest']}
    if len(set(p for p, _ in manifest.values())) != N_TEST+N_VALID+1:
        raise ValueError('Invalid manifest')
    data = defaultdict(dict)
    for line in (raw/'rows.jsonl').read_text().splitlines():
        r = json.loads(line)
        t, arm, w, i = (r[k] for k in ('temp', 'arm', 'window', 'index'))
        p, length = manifest[r['split'], i]
        if (r['prompt_id'] != p or r['prompt_len'] != length or t not in TEMPS or
                r['seed'] != 10_000_000 + i*100 + round(10*t) or
                not 0 < r['time'] < math.inf or not isinstance(r['correct'], bool)):
            raise ValueError('Request metadata mismatch')
        ids = r['gen_ids']
        eos = info['eos']
        if not ids or eos in ids[:-1] or (len(ids) < 128 and ids[-1] != eos):
            raise ValueError('Unexpected stopping condition')
        if r['verified'] != (len(ids) if arm in 'ACEF' or not t else 0):
            raise ValueError('Missing Target audit')
        if (arm, w, i) in data[t, r['split']]:
            raise ValueError('Duplicate raw request')
        data[t, r['split']][arm, w, i] = r
    if set(data) != {(t, s) for t in TEMPS for s in ('valid', 'test')}:
        raise ValueError('Missing block')
    selections = {}
    out.mkdir(parents=True, exist_ok=False)
    with (out/'priced.jsonl').open('x') as f:
        for t in TEMPS:
            valid = data[t, 'valid']
            choices = select(valid.values(), 'ABCDEF', cost)
            selections[str(t)] = choices
            full = [(a, w) for a in GRID for w in GRID[a]]
            for split, jobs in [('valid', full), ('test', selected_jobs(choices))]:
                questions = [i for s, i in manifest if s == split]
                if len(questions) != (N_TEST if split == 'test' else N_VALID) or set(data[t, split]) != {
                    (a, w, i) for a, w in jobs for i in questions
                }:
                    raise ValueError(f'Unexpected {split} design')
            test = data[t, 'test']
            stats = {key: counters(r, cost) for key, r in test.items()}
            for s, cell in choices.items():
                for a, w in cell.items():
                    for i in questions:
                        key = (a, w, i)
                        line = {k: v for k, v in test[key].items() if k != 'trace'}
                        line.update(scenario=s, **price(stats[key], s))
                        f.write(json.dumps(line, allow_nan=False)+'\n')
    if selections != json.loads((raw/'choices.json').read_bytes()):
        raise ValueError('Selection failed to reproduce')
    (out/'choices.json').write_text(json.dumps(selections, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    expand(options.raw, options.out)
