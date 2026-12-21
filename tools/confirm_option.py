"""Auxiliary lookahead diagnostic. Refit needs sklearn; frozen evaluation is stdlib."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from simulator.engine import Engine
from simulator.windows import load_paths
from tools import confirm_stopping as cs
from tools.confirm_analysis import aggregate, change, summary
from tools.confirm_routes import BASE, ROOT, DRAWS, METRICS, sample, get
from tools.window_rl import write
from tools.window_sweep import to_csv, digest, manifest

KINDS = ('step','option')
SETTINGS = dict(loss='squared_error',max_iter=48,learning_rate=.08,max_leaf_nodes=8,
                min_samples_leaf=120,l2_regularization=1.,early_stopping=False,random_state=141)


def labels(node,m):
    # Telescoping: every move value uses the same risk continuation NEXT round.
    # If original stopping occurred by m, forcing m+1 is followed by immediate send.
    return node.gains[m-1],sum(node.gains[m-1:max(m+1,node.risk)-1])


def features(local,m,t,temp):
    # The last two paid-for draws, normalized position and local confidence dynamics.
    q0 = local[0][1]
    qprev = local[max(0,m-2)][1]
    q = local[m-1][1]
    return cs.features(local,m,t,temp)+(q0,qprev,q-qprev,t/128.,m/10.-t/128.)


def score(model,x):
    value = model['bias']
    for tree in model['trees']:
        i = 0
        while len(tree[i])!=1:
            k,threshold,left,right = tree[i]
            i = left if x[k]<=threshold else right
        value += tree[i][0]
    return value


def export(model):
    trees = []
    for tree, in model._predictors:
        nodes = []
        for node in tree.nodes:
            if node['is_leaf']:
                nodes.append([float(node['value'])])
            else:
                if node['is_categorical']:
                    raise ValueError('Numeric features only')
                nodes.append([int(node['feature_idx']),float(node['num_threshold']),
                              int(node['left']),int(node['right'])])
        trees.append(nodes)
    return dict(bias=float(model._baseline_prediction[0,0]),trees=trees)


def fit(root):
    import numpy as np
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor
    root.mkdir(exist_ok=False,parents=True)
    data = load_paths(BASE,'valid')+load_paths(BASE,'test')
    if len(data)!=120 or len({p.index for p in data})!=60:
        raise ValueError('Expected 60 historical questions')
    spec = cs.inputs()
    prices = cs.prices()
    models = {}
    for net,threshold in spec['thresholds'].items():
        cfg = cs.config(net)
        x,y = [],[]
        for path in data:
            nodes,_,_ = cs.solve(path,cfg,prices,threshold)
            for t,node in enumerate(nodes):
                for m in range(1,len(node.gains)+1):
                    x.append(features(path.draft[t],m,t,path.temp))
                    y.append(labels(node,m))
        a,b = np.asarray(x),np.asarray(y)
        stats = dict(n=len(x),different=int(np.sum(b[:,0]!=b[:,1])))
        for j,kind in enumerate(KINDS):
            est = HistGradientBoostingRegressor(**SETTINGS).fit(a,b[:,j])
            model = export(est)
            diff = max(abs(p-score(model,row)) for p,row in zip(est.predict(a[::37]),x[::37],strict=True))
            if diff>1e-8:
                raise ValueError('Export error')
            stats[kind] = model
        models[net] = stats
        print('Fit',net,len(x),'different labels',stats['different'])
    write(root/'trees.json',dict(spec=spec,base=manifest(BASE),settings=SETTINGS,models=models,
                                 sklearn=sklearn.__version__,numpy=np.__version__,protocol=digest(ROOT/'ops/extension.md')))
    print('Locked trees',digest(root/'trees.json'))


def choose(local,t,temp,model):
    m = 1
    while m<cs.bound(t) and score(model,features(local,m,t,temp))>0:
        m += 1
    return m


def evaluate(frozen,data_root,out):
    fit_data = get(frozen)
    if (fit_data['spec']!=cs.inputs() or fit_data['base']!=manifest(BASE)
            or fit_data['protocol']!=digest(ROOT/'ops/extension.md') or fit_data['settings']!=SETTINGS):
        raise ValueError('Altered lookahead probe')
    data = load_paths(data_root,'test')
    if len(data)!=128 or {r['prompt_id'] for r in get(BASE/'inputs.json')} & {r['prompt_id'] for r in get(data_root/'inputs.json')}:
        raise ValueError('No overlap with the 60 old questions allowed')
    out.mkdir(exist_ok=False,parents=True)
    prices = cs.prices()
    raw,results = [],[]
    grouped = defaultdict(list)
    for net,model in fit_data['models'].items():
        cfg = cs.config(net)
        for path in data:
            threshold = fit_data['spec']['thresholds'][net]
            plan = cs.single(path,'F',cs.CAP,threshold,send_first=True).plan
            base, = Engine([plan],cfg,prices).run().completed
            r = dict(net=net,index=path.index,temp=path.temp,tokens=len(path.target),risk=base.latency,risk_ttft=base.first)
            for kind in KINDS:
                t = 0
                widths = []
                while t<len(path.target):
                    m = choose(path.draft[t],t,path.temp,model[kind])
                    widths.append(m)
                    t += cs.committed(path,t,m)
                req, = Engine([cs.program(path,widths)],cfg,prices).run().completed
                if req.first!=base.first or req.delivered!=base.delivered:
                    raise ValueError('Changed first packet or target')
                r[kind],r[kind+'_ttft'] = req.latency,req.first
                r[kind+'_rounds'],r[kind+'_sent'] = len(widths),sum(widths)
            raw.append(r)
            grouped[net].append(r)
    for a,b in [('step','risk'),('option','risk'),('option','step')]:
        for scope in [*grouped,'all']:
            def avg(j):
                ids = sample(j) if j>=0 else range(128)
                gains = []
                for net in grouped if scope=='all' else [scope]:
                    rows = [grouped[net][i] for i in ids]
                    x,y = (aggregate(rows,[arm]*len(rows)) for arm in [a,b])
                    gains.append({k:change(x[k],y[k]) for k in METRICS})
                return {k:fmean(r[k] for r in gains) for k in METRICS}
            results.append(summary(a+' vs '+b,avg(-1),[avg(j) for j in range(DRAWS)],scope=scope))
        print(results[-1])
    # Extra per-forward charges above the common 0.05 ms, single user only.
    charges = []
    for a in KINDS:
        for delta in (0.,.02,.05,.1,.2):
            point = {}
            for net,group in grouped.items():
                base = sum(r['risk'] for r in group)
                bill = sum(r[a]+delta*r[a+'_sent'] for r in group)
                point[net] = change(base,bill)
            charges.append(dict(policy=a,extra_ms=delta,mean=fmean(point.values()),**point))
    to_csv(out/'overhead.csv',charges)
    to_csv(out/'costs.csv',raw)
    to_csv(out/'comparison.csv',results)
    write(out/'audit.json',dict(trees=digest(frozen),paths=manifest(data_root),replays=len(raw)*3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='cmd',required=True)
    commands.add_parser('fit').add_argument('root',type=Path)
    sub = commands.add_parser('test')
    for name in ('frozen','data','out'):
        sub.add_argument(name,type=Path)
    opt = p.parse_args()
    if opt.cmd=='fit':
        fit(opt.root)
    else:
        evaluate(opt.frozen,opt.data,opt.out)


if __name__=='__main__':
    main()
