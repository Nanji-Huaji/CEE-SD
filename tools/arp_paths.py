"""Recompute local Qwen logits, replacing the confidence field by frozen ARP.

The saved path must have the same tokens on every branch as the reference;
replaying compares ARP and raw confidence on the very same offline environment.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from src.sampling_arp import SamplingPredictor
from tools.window_paths import packed
from tools.window_target import load_model,read_inputs
from tools.window_headroom import BASE
from tools.window_sweep import digest

TRAIN = Path('experiments/exp/rl_headroom_20261217/train')
HEAD = Path('configs/arp/qwen15-shared-v1.json')
CALIB = Path('experiments/exp/cee_temp_20261215/calibrate')


def predictor(role):
    args = SimpleNamespace(little_model='models/Qwen/Qwen1.5-0.5B-Chat',
                           draft_model='models/Qwen/Qwen1.5-1.8B-Chat',
                           target_model='models/Qwen/Qwen1.5-7B-Chat',
                           cee_verification='shared_match',top_k=0,top_p=0.)
    return SamplingPredictor.for_stage(json.loads(HEAD.read_bytes()),args,role)


def entropy(logp):
    return (-(logp.exp()*logp).sum(-1)).clamp_min_(0.)


def scorer(model):
    def score(logits,ids,temp):
        top = logits.topk(2,dim=-1).values
        margin = top[:,0]-top[:,1]
        raw = entropy(logits.log_softmax(-1))
        if temp:
            logq = (logits/temp).log_softmax(-1)
            ent = entropy(logq)
            selected = logq.gather(-1,ids[:,None])[:,0].exp()
        else:
            ent,selected = torch.zeros_like(raw),torch.ones_like(raw)
        return [(t,round(model.probability(m,h,e,p,temp),8))
                for t,m,h,e,p in zip(ids.tolist(),margin.tolist(),raw.tolist(),ent.tolist(),
                                     selected.tolist(),strict=True)]
    return score


def check_split():
    fit = {r['prompt_id'] for r in map(json.loads,(CALIB/'rows.jsonl').read_text().splitlines())
           if r['split']=='fit'}
    if (len(fit)!=160 or json.loads((CALIB/'predictor.json').read_bytes())!=json.loads(HEAD.read_bytes())):
        raise ValueError('Unexpected shared head')
    prompts = [r['prompt_id'] for root in (TRAIN,BASE) for r in read_inputs(root/'inputs.json')]
    if len(set(prompts))!=84 or fit.intersection(prompts):
        raise ValueError('Overlapping ARP and policy prompts')
    return sorted(fit)


def verify(old,new):
    if any(old[key]!=new[key] for key in ('prompt_id','index','split','prompt_len','temp','target','width')):
        raise ValueError('Path metadata changed')
    forks = {str(k):v for k,v in new['forks'].items()}
    if forks.keys()!=old['forks'].keys():
        raise ValueError(f"Non-identical branch roots at {old['index']}")
    total = 0
    for k in ['trunk',*forks]:
        a = old['trunk'] if k=='trunk' else old['forks'][k]
        b = new['trunk'] if k=='trunk' else forks[k]
        for j,((i,_),(t,q)) in enumerate(zip(a,b,strict=True)):
            if i!=t or not 0<=q<=1:
                raise ValueError(f"Non-identical proposal at {old['index']}, {k}, {j}: {i} != {t}")
            total+=1
    return total


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('part',choices=['train','greedy','sampled'])
    p.add_argument('--models',type=Path,default=Path('models/Qwen'))
    opt=p.parse_args()
    part=opt.part
    source=TRAIN if part=='train' else BASE
    samples=read_inputs(source/'inputs.json')
    prompts={r['prompt_id']:r['prompt'] for r in samples}
    dest=opt.out/part
    meta=dict(sha256_head=digest(HEAD),fit_prompt_ids=check_split(),part=part,shards={})
    dest.mkdir(parents=True,exist_ok=False)
    for role,size,width in [('little','0.5',5),('draft','1.8',15)]:
        src=source/('sampled' if part=='sampled' else 'greedy')/f'{role}.jsonl'
        reference=list(map(json.loads,src.read_text().splitlines()))
        score=scorer(predictor(role))
        model=load_model(opt.models,size)
        total=0
        out=dest/f'{role}.jsonl'
        with out.open('x') as f:
            for i in range(0,len(reference),12):
                rows=reference[i:i+12]
                batch=[dict(r,prompt=prompts[r['prompt_id']]) for r in rows]
                new=packed(model,batch,width,audit=True,score=score)
                for old,cur in zip(rows,new,strict=True):
                    total+=verify(old,cur)
                    f.write(json.dumps(cur,separators=(',',':'))+'\n')
                f.flush()
                print(part,role,i+len(batch),'verified',total,flush=True)
        meta['shards'][role]=dict(original=digest(src),arp=digest(out),positions=total)
        del model
    (dest/'receipt.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
