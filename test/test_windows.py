import hashlib
import json
import struct
from collections import Counter

import pytest

from simulator.engine import Config, Engine
from simulator.pricing import SinglePrices
from simulator.protocol import Forward, compile_trace
from simulator.windows import EOS, Paths, Rule, _expand, decide, load_paths, replay, rule_grid
from tools.window_sweep import freeze


def test_equal_budget_and_valid_only_selection():
    rules = rule_grid()
    assert len(set(rules)) == 200
    assert set(Counter(r.policy for r in rules).values()) == {50}
    from dataclasses import asdict
    rows = [dict(net='a', users=1, seed=s, policy=r.policy, **asdict(r),
                 goodput_rps=0., system_tps=r.little+r.tail) for r in rules for s in [912,913]]
    frozen = freeze(rows, 'goodput_rps', [('a', 1)])
    assert len(frozen)==4
    assert all(x['rule']['little']==5 and x['rule']['tail']==9 for x in frozen)
    rows[0]['seed'] = 1234
    with pytest.raises(ValueError):
        freeze(rows, 'system_tps', [('a', 1)])


def test_no_read_after_first_low_confidence_or_mismatch():
    # The vectors deliberately contain no future draws; peeking would fail.
    assert decide(Rule(5,9,.5,.5),128,[(1,.25)],[(2,.3)]) == (1,0,1)
    assert decide(Rule(5,9,.5,.5),128,[(1,.2)],[(1,.6),(3,.8),(4,.25)]) == (1,1,3)
    assert decide(Rule(5,9,.5,.5),1,[(1,.7)],[(2,.7)]) == (1,0,1)
    # All i+1 verifier draws are known before deciding whether to extend.
    assert decide(Rule(2,9,0,.5),128,[(1,.6),(2,.6)],[(1,.2),(2,.9),(3,.9)]) == (2,2,3)


def test_private_branch_cannot_be_replaced_by_future_target_prefix():
    r = dict(width=3, target=[1,2,3], trunk=[[1,.5],[9,.5],[3,.6]],
             forks={'1':[[22,.8],[23,.4]], '2':[[24,.3],[25,.4]]})
    paths = _expand(r, 3)
    assert [[i for i,_ in p] for p in paths] == [[1,9,22],[9,22,23],[3,24,25]]
    del r['forks']['1']
    with pytest.raises(ValueError):
        _expand(r,3)


def test_zero_tail_full_acceptance_then_rollback_and_accounting():
    ids = tuple(range(8))
    p = tuple(tuple((j,1.) for j in range(i,i+15)) for i in ids)
    paths = Paths(7,321,.8,ids,p,p)
    run = replay(paths, Rule(2,0))
    assert (run.rounds, run.tail, run.immediate, run.sent)==(2,0,2,6)
    forwards = [x for x in run.plan.steps if isinstance(x,Forward) and x.device=='edge']
    assert [(f.kv, f.q) for f in forwards] == [(0,323),(323,4)]
    r = Engine([run.plan],Config(requests=1), SinglePrices()).run().completed[0]
    assert r.wan_bytes == 321*8+8+2*(3*8+12)
    assert r.delivered == 8


def test_same_steps_as_original_static_compiler():
    row = dict(arm='E',window='2+3',trace=[[0,4,0,1,0,0],[2,6,6,7,0,0]],
               index=3,temp=.8,prompt_len=327,gen_ids=list(range(8)))
    assert compile_trace(row)==compile_trace(row,round_windows=[(2,3),(2,3)])
    with pytest.raises(ValueError):
        compile_trace(row,round_windows=[(2,3),(2,0)])


def test_mismatched_or_missing_paired_rows(tmp_path):
    pid = hashlib.sha256(struct.pack('<q',123)).hexdigest()
    x = dict(index=2,prompt=[123],prompt_id=pid,greedy=[EOS],split='valid')
    y = dict(prompt_id=pid,temp=.8,target=[EOS])
    (tmp_path/'inputs.json').write_text(json.dumps([x]))
    (tmp_path/'target.jsonl').write_text(json.dumps(y)+'\n')
    for name,t in [('sampled',.8),('greedy',0.)]:
        root = tmp_path/name
        root.mkdir()
        for role, width in [('little',5),('draft',15)]:
            row = dict(index=2,split='valid',prompt_id=pid,prompt_len=1,width=width,
                       temp=t,target=[EOS],trunk=[[EOS,1]],forks={0:[[2,1]]*(width-1)})
            (root/f'{role}.jsonl').write_text(json.dumps(row)+'\n')
    assert len(load_paths(tmp_path,'valid'))==2
    for role in ('little','draft'):
        path=tmp_path/'greedy'/f'{role}.jsonl'
        r=json.loads(path.read_bytes())
        r['prompt_id']='wrong'
        path.write_text(json.dumps(r)+'\n')
    with pytest.raises(ValueError):
        load_paths(tmp_path,'valid')


def test_new_target_binds_stream_to_prompt_and_index(tmp_path):
    pytest.importorskip('torch')
    from tools.window_paths import sampled_ids
    from tools.window_target import race
    pid = hashlib.sha256(struct.pack('<q',123)).hexdigest()
    inputs = tmp_path/'inputs.json'
    inputs.write_text(json.dumps([dict(index=2, prompt=[123], prompt_id=pid, split='valid')]))
    target = tmp_path/'sampled.jsonl'
    record = dict(index=2, prompt_id=pid, temp=.8, target=[EOS], race_seed=race(2,.8).seed)
    target.write_text(json.dumps(record))
    assert sampled_ids(inputs, target)[pid] == [EOS]
    record['race_seed'] += 1
    target.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='seed mismatch'):
        sampled_ids(inputs, target)


def test_resample_keeps_temperatures_paired():
    from tools.window_resample import cluster_indices
    draws = cluster_indices(0)
    assert len(draws) == 96
    assert len(set(draws[:48])) < 48
    assert draws[48:] == [x+48 for x in draws[:48]]
    assert draws != cluster_indices(1)


def test_packed_paths_against_ordinary_forward():
    torch = pytest.importorskip('torch')
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from tools.window_paths import packed, Draws, continuation
    from tools.window_target import decode
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(341)
        config = Qwen2Config(vocab_size=31,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
                            num_key_value_heads=4,intermediate_size=128,attn_implementation='sdpa')
        model = Qwen2ForCausalLM(config).eval()
        rows = [dict(index=i,prompt_id=str(i),split='test',prompt=[1,3,4]+list(range(2+i)),temp=.8)
                for i in range(3)]
        paths = decode(model,rows,.8,9)
        for i,r in enumerate(rows):
            assert decode(model,[r],.8,9)[0]==paths[i]
            r['target']=paths[i][:8-i]
            r['target'][2]=(r['target'][2]+1)%31
        outputs = packed(model,rows,6,audit=True)
        for r,s in zip(rows,outputs,strict=True):
            for t in range(len(r['target'])):
                path = continuation(s['trunk'],s['forks'],t,6)
                x = torch.tensor([r['prompt']+r['target'][:t]+[k for k,_ in path[:-1]]])
                logits = model(x,use_cache=False,logits_to_keep=6).logits[0]
                draw = Draws(r['index'],.8,31,15).draw(logits,torch.arange(t,t+6))
                assert [k for k,_ in path]==[k for k,_ in draw]
                assert [p for _,p in path]==pytest.approx([p for _,p in draw],abs=1e-5)
