"""Secondary paired check: constrain send-only to the tuned baseline's Little cap."""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from simulator.windows import Rule
from tools.window_sweep import (DEFAULT_LUT, OVERHEAD, TEST_SEEDS, VALID_SEEDS,
                                digest, init, manifest, to_csv, worker)


def select(root):
    frozen = root/'validation/frozen.json'
    valid = root/'validation/valid.csv'
    config = json.loads(frozen.read_bytes())
    if config['valid_sha256'] != digest(valid) or config['lut_sha256'] != digest(DEFAULT_LUT):
        raise ValueError('Changed inputs')
    fixed = {(r['net'],r['users']):Rule(**r['rule']) for r in config['throughput']
             if r['policy']=='fixed'}
    groups = defaultdict(lambda:defaultdict(list))
    with valid.open() as f:
        for row in csv.DictReader(f):
            cell = row['net'], int(row['users'])
            if row['policy']=='send' and int(row['little'])==fixed[cell].little:
                rule = Rule(int(row['little']),int(row['tail']),0.,float(row['draft_threshold']))
                groups[cell][rule].append((int(row['seed']),float(row['system_tps'])))
    selected = []
    for cell, baseline in fixed.items():
        options = groups[cell]
        assert len(options)==10 and all(sorted(s for s,_ in g)==list(VALID_SEEDS) for g in options.values())
        dynamic = max(options,key=lambda r:fmean(x for _,x in options[r]))
        assert dynamic.little==baseline.little
        selected.append(dict(net=cell[0],users=cell[1],little=baseline.little,
                             fixed_tail=baseline.tail,send_cap=dynamic.tail,
                             threshold=dynamic.draft_threshold))
    return dict(rules=selected,sha256=digest(frozen))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    opt = p.parse_args()
    root = opt.root
    out = root/'locked'
    out.mkdir(exist_ok=False)
    cfg = select(root)
    (out/'frozen.json').write_text(json.dumps(cfg,indent=2))
    if manifest(root)!=json.loads((root/'validation/frozen.json').read_bytes())['path_sha256']:
        raise ValueError('Changed proposal paths')
    jobs = [(Rule(r['little'],r['send_cap'],0.,r['threshold']), [(r['net'],r['users'])],
             TEST_SEEDS, OVERHEAD, False) for r in cfg['rules']]
    with ProcessPoolExecutor(max_workers=opt.jobs,initializer=init,
                             initargs=(root,'test',DEFAULT_LUT)) as pool:
        results = [r for job in pool.map(worker,jobs) for r in job]
    to_csv(out/'test.csv',results)
    with (root/'test/throughput.csv').open() as f:
        baseline = [r for r in csv.DictReader(f) if r['policy']=='fixed']
    rows = []
    for x in cfg['rules']:
        def group(rs):
            matches = [r for r in rs if x['net']==r['net'] and x['users']==int(r['users'])]
            assert sorted(int(r['seed']) for r in matches)==list(TEST_SEEDS)
            assert all(int(r['little'])==x['little'] for r in matches)
            return {k:fmean(float(r[k]) for r in matches) for k in ('system_tps','p95_latency_ms')}
        s,b = group(results),group(baseline)
        rows.append(dict(**x,gain_pct=100*(s['system_tps']/b['system_tps']-1),
                         p95_change_pct=100*(s['p95_latency_ms']/b['p95_latency_ms']-1)))
    to_csv(out/'comparisons.csv',rows)
    print('matched',len(rows),'mean gain',fmean(r['gain_pct'] for r in rows),
          'wins',sum(r['gain_pct']>0 for r in rows))


if __name__=='__main__':
    main()
