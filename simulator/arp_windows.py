"""Shared-sampling acceptance heads as causal features for two-stage stopping."""
import json
import math
from dataclasses import dataclass,replace
from pathlib import Path

from .window_rl import Policy
from .windows import _expand,load_paths
from tools.window_headroom import BASE
from tools.window_rl import load_train
from tools.window_sweep import digest

OLD = Path('experiments/exp/rl_headroom_20261217')
HEAD = Path('configs/arp/qwen15-shared-v1.json')


def paths(root,split):
    """Only the current local draw's id, ARP and raw confidence enter policy state."""
    data = load_train(OLD/'train',BASE) if split=='train' else load_paths(BASE,split)
    parts = ('train',) if split=='train' else ('greedy','sampled')
    out = []
    for part in parts:
        folder = root/'paths'/part
        info = json.loads((folder/'receipt.json').read_bytes())
        if info['sha256_head']!=digest(HEAD) or info['part']!=part:
            raise ValueError('Changed head or shard')
        fit = set(info['fit_prompt_ids'])
        if len(fit)!=160:
            raise ValueError('Invalid ARP fit manifest')
        raw = OLD/'train/greedy' if part=='train' else BASE/part
        temp = .8 if part=='sampled' else 0.
        by_role = {}
        for role in ('little','draft'):
            file = folder/f'{role}.jsonl'
            spec = info['shards'][role]
            if digest(file)!=spec['arp'] or digest(raw/file.name)!=spec['original']:
                raise ValueError('Changed path inputs')
            records = [r for r in map(json.loads,file.read_text().splitlines()) if r['split']==split]
            by_role[role] = {r['index']:r for r in records}
            if len(by_role[role])!=len(records):
                raise ValueError('Duplicate ARP path')
        for p in data:
            if p.temp!=temp:
                continue
            roles = {}
            for role,width in [('little',5),('draft',15)]:
                r = by_role[role].pop(p.index)
                if (r['temp']!=temp or r['prompt_id'] in fit or r['prompt_len']!=p.prompt_len
                        or tuple(r['target'])!=p.target):
                    raise ValueError('ARP metadata mismatch')
                arp = _expand(r,width)
                roles[role] = tuple(merge(a,b) for a,b in zip(arp,getattr(p,role),strict=True))
            out.append(replace(p,**roles))
        if any(by_role.values()):
            raise ValueError('Unpaired ARP trajectory')
    if [(p.index,p.temp) for p in out]!=[(p.index,p.temp) for p in data]:
        raise ValueError('ARP changed input deck order')
    return out


def merge(arp,original):
    result=[]
    for (i,p),(t,q) in zip(arp,original,strict=True):
        if i!=t:
            raise ValueError('ARP and raw trajectories differ')
        result.append((i,p,q))
    return tuple(result)


@dataclass(frozen=True,slots=True)
class Combined:
    little: int
    weights: tuple
    dynamic_end: bool

    def __post_init__(self):
        if (not 1<=self.little<=5 or len(self.weights) not in (12,14)
                or not all(math.isfinite(x) for x in self.weights)):
            raise ValueError('Invalid ARP policy')

    def act(self,remaining,little,draft,feedback,edge_wait_ms=0.,cloud_wait_ms=0.):
        # No queue state, other model features or acceptance EMA at the end.
        w = self.weights
        cap = min(5 if self.dynamic_end else self.little,max(1,remaining-2))
        l = cap
        if self.dynamic_end:
            risk = correction = 0.
            for l in range(1,cap+1):
                _,p,q = little[l-1]
                risk += 1-q
                correction += p-q
                if w[5]-risk+w[6]*(1-q)+w[7]*(l-1)/3+w[8]*(1-q<.02)+w[11]*correction<=0:
                    break
        i = 0
        while i<l and little[i][0]==draft[i][0]:
            i+=1
        m = i+1
        bound = min(m+9,remaining-1)
        risk = correction = 0.
        for j in range(m):
            _,p,q = draft[j]
            risk += 1-q
            correction += p-q
        delay = 0.
        if len(w)==14:
            # Last round's two completed waits, not a peek at the cloud queue.
            delay = w[12]*edge_wait_ms/(20+edge_wait_ms)+w[13]*cloud_wait_ms/(20+cloud_wait_ms)
        while m<bound:
            score = (w[0]-risk+w[1]*(1-q)+w[2]*(i<l)+w[3]*(m-2)/6+w[4]*(feedback-.6)
                     +w[9]*correction+w[10]*(p-q)+delay)
            if score<=0:
                break
            _,p,q = draft[m]
            risk += 1-q
            correction += p-q
            m+=1
        return l,i,m


def controller(cap,coeff,joint):
    return (Policy if len(coeff)==9 else Combined)(cap,tuple(coeff),joint)
