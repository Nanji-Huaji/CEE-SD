import random
from dataclasses import replace

import pytest

from simulator.arp_windows import Combined,merge
from simulator.window_rl import Policy,pgpe
from simulator.windows import Rule,Paths
from tools.arp_study import auc,labels,metrics


def test_preserve_draws_and_reject_shifted_scores():
    assert merge([(12,.95)],[(12,.8)])==((12,.95,.8),)
    with pytest.raises(ValueError):
        merge([(12,.95)],[(13,.8)])
    with pytest.raises(ValueError):
        merge([(12,.95)],[])


@pytest.mark.parametrize('joint',[False,True])
def test_fusion_contains_original_and_arp_models(joint):
    rng=random.Random(4321)
    for _ in range(300):
        weights=tuple(rng.uniform(-.6,1.5) for _ in range(9))
        cap,rem,feedback=rng.randint(1,5),rng.randint(1,128),rng.random()
        def local(n):
            return tuple((rng.randrange(2),rng.random(),rng.random()) for _ in range(n))
        little,draft=local(5),local(15)
        raw=lambda row:tuple((i,q) for i,p,q in row)
        outcome=Policy(cap,weights,joint).act(rem,raw(little),raw(draft),feedback)
        dual=Combined(cap,weights+(0.,0.,0.),joint)
        assert dual.act(rem,little,draft,feedback)==outcome
        assert replace(dual,weights=dual.weights+(0.,0.)).act(rem,little,draft,feedback,20.,170.)==outcome
        # Identical probabilities -> every correction term disappears.
        same=lambda row:tuple((i,p,p) for i,p,q in row)
        assert replace(dual,weights=weights+(.4,.3,1.)).act(rem,same(little),same(draft),feedback)==(
            Policy(cap,weights,joint).act(rem,little,draft,feedback))


class LocalOnly:
    def __init__(self,row):
        self.row=row
        self.seen=0

    def __getitem__(self,i):
        self.seen=max(self.seen,i+1)
        return self.row[i]


def test_end_private_and_no_lookahead():
    policy=Combined(3,(.7,0.,0.,0.,0.,.4,0.,0.,0.,.5,0.,.5,-1.,1.),True)
    little=LocalOnly([(9,.92,.8)]*5)
    draft=LocalOnly([(9,.89,.79)]*15)
    def run(ew,cw):
        little.seen=draft.seen=0
        l,i,m=policy.act(128,little,draft,.6,ew,cw)
        assert little.seen<=l and draft.seen<=m
        assert i==l
        return l,m
    l,m=run(200,0)
    l2,m2=run(0,200)
    assert l==l2 and m<m2


def test_labels_stop_at_rejection_not_at_false_negative_suffix():
    row=lambda *ids:tuple((i,.7,.6) for i in ids)
    p=Paths(0,3,0.,(1,2), (row(1,9,3),row(9,8,7)), (row(1,8,7,6),row(8,7,6,5)))
    events=list(labels(p,Rule(3,5,0.,0.)))
    for view in ('prefix','reached'):
        for role in ('little','draft'):
            assert [y for v,r,_,y in events if (v,r)==(view,role)]==[1,0]


def test_binary_metrics_handle_ties_and_extreme_probs():
    assert auc([(.6,0),(.6,1)])==.5
    assert auc([(.9,0),(.6,1)])==0
    good=metrics([(1.,1),(0.,0)])
    assert good['brier']==good['ece']==good['nll']==0
    assert good['auc']==1


def test_extended_pgpe_keeps_paired_noise_mask_and_order():
    def run(n):
        probes=[]
        def reward(w,seed):
            probes.append((w,seed))
            return w[1]
        pgpe((0.,)*n,False,reward,141,steps=1,extra_end=(11,) if n>9 else ())
        return probes
    for (w,s),(extended,s2) in zip(run(9),run(14),strict=True):
        assert w==extended[:9] and s==s2
        assert extended[11]==0 and extended[12]!=0
