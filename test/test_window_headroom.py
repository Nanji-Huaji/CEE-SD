import itertools
import math
from dataclasses import replace
from pathlib import Path

import pytest

from simulator.engine import Config, Engine
from simulator.headroom import Probe,causal,check_isolated,local,oracle,pack
from simulator.window_rl import Policy,pgpe,rollout
from simulator.windows import EOS,Paths,Rule,decide,replay
from tools.window_sweep import DEFAULT_LUT,Prices


def toy():
    # At the first position Little disagrees at one, Draft at zero.
    little = (((9,.65),(8,.82),(6,.99),(6,.98),(5,.8)),)*2
    draft = tuple(((i,.95),(7,.90))+((6,.5),)*13 for i in (9,EOS))
    return Paths(1,320,0.,(7,EOS),little,draft)


def options(path,t,anchor,mode):
    for l in ([anchor.little] if mode=='edge' else range(1,6)):
        draft = path.draft[t]
        _,i,m0 = decide(Rule(l,anchor.tail,0,anchor.draft_threshold),128-t,path.little[t],draft)
        for m in ([m0] if mode=='end' else range(i+1,i+11)):
            yield l,i,m


@pytest.mark.skipif(not Path(DEFAULT_LUT).is_file(),reason='Requires measured GPU LUT')
@pytest.mark.parametrize('mode',['edge','end','both'])
def test_shortest_path_against_exhaustive_des(mode):
    path,anchor = toy(),Rule(2,7,0.,.6)
    prices = Prices(DEFAULT_LUT)
    prices.configure(Rule(5,9,float(mode!='edge'),1.),.05)
    cfg = Config(users=1,requests=1,wan_mbps=20,wan_rtt=50)
    answer,price = oracle(path,mode,anchor,prices,20,50)
    check_isolated([answer],[price],prices,20,50)
    def latency(actions):
        return Engine([pack(path,actions,'brute').plan],cfg,prices).run().completed[0].latency
    possibilities = itertools.product(*(options(path,t,anchor,mode) for t in (0,1)))
    assert price == pytest.approx(min(map(latency,possibilities)))


def test_empty_risk_rule_is_original_anchor():
    path = toy()
    for l in range(1,6):
        rule = Rule(l,7,0,.8)
        assert causal(path,rule,Probe()).plan.steps==replay(path,rule).plan.steps


class Observed:
    def __init__(self,values):
        self.values = values
        self.end = 0

    def __getitem__(self,i):
        self.end = max(self.end,i+1)
        return self.values[i]


@pytest.mark.parametrize('remain',[1,2,3,8,127])
@pytest.mark.parametrize('test_policy',[False,True])
def test_only_visible_tokens_consumed(remain,test_policy):
    p = toy()
    for budget in (0.,.01,.7,2.):
        for conf in (.2,.8,1.):
            little = Observed(tuple((9,conf) for _ in p.little[0]))
            draft = Observed(p.draft[0])
            if test_policy:
                policy = Policy(3,(budget,0.,0.,0.,0.,budget,0.,0.,0.),True)
                l,i,m = policy.act(remain,little,draft,.6)
            else:
                l,i,m = local(Rule(3,7,0,.6),Probe(budget,budget),remain,little,draft)
            assert 1<=l<=min(5,max(1,remain-2))
            assert 0<=m-i-1<=9 and m<=max(i+1,remain-1)
            assert little.end<=l and draft.end<=m


def test_end_ablation_changes_only_little_actions():
    path = toy()
    policy = Policy(2,(.8,.1,0.,0.,.1,0.,0.,0.,0.),True)
    fixed = replace(policy,dynamic_end=False)
    assert rollout(path,policy).little==2
    assert rollout(path,fixed).little==4
    assert fixed.weights==policy.weights


def test_pgpe_crn_reproducible_positive_update_and_frozen_tail():
    def train(joint):
        calls = []
        def reward(params,order):
            calls.append((params,order))
            return params[0]+params[5]
        checkpoints,history = pgpe((0.,)*9,joint,reward,123,pairs=10)
        assert len(history)==80
        assert all(a[1]==b[1] for a,b in zip(calls[::2],calls[1::2]))
        return checkpoints[-1]
    edge = train(False)
    assert edge[0]>0 and edge[5:]==(0.,)*4
    joint = train(True)
    assert joint[5]>0 and joint==train(True)
    assert pgpe((0.,)*9,True,lambda *_:0.,1)[0][-1]==(0.,)*9
    with pytest.raises(ValueError):
        pgpe((0.,)*9,True,lambda *_:math.nan,1)
