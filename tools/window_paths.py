"""Materialize same-prefix proposal paths without using a fixed-window trace.

For each target position run the causal proposer on the target prefix. Its
continuation follows the trunk until the first differing ID. From there an
independent masked branch is necessary, even after an eventual rejection:
the proposer cannot see the future verifier. The packed mask simulates an
ordinary causal forward separately for every such continuation.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from tools.window_target import EOS, LIMIT, additive, load_model, race, read_inputs


class Draws:
    def __init__(self, index, temp, vocab, max_pos, score=None):
        self.temp = temp
        self.score = score
        self.noise = None
        if temp:
            r = race(index, temp)
            stub = torch.empty((1, vocab))
            self.noise = torch.cat([r._page(stub, i) for i in range((max_pos+31)//32)])

    def draw(self, logits, positions):
        if self.temp:
            prob = (logits / self.temp).softmax(-1)
            ids = (prob / self.noise[positions]).argmax(-1)
        else:
            ids = logits.argmax(-1)
        # A local scorer receives only the proposer's logits and own draws.
        if self.score is not None:
            return self.score(logits, ids, self.temp)
        conf = logits.softmax(-1).gather(-1, ids[:, None])[:, 0]
        if not torch.isfinite(conf).all():
            raise ValueError('Invalid confidence')
        return [(i, round(c, 7)) for i, c in zip(ids.tolist(), conf.tolist(), strict=True)]


def continuation(trunk, forks, start, width):
    path = []
    for j in range(start, start+width):
        path.append(trunk[j])
        if j in forks:
            path.extend(forks[j][:width-len(path)])
            break
    if len(path) != width:
        raise ValueError('Incomplete proposal branch')
    return path


@torch.inference_mode()
def packed(model, rows, width, audit=False, *, score=None):
    """Each row supplies prompt, target, index, temp. No EOS-based early signal."""
    prompts = [r['prompt'] for r in rows]
    ys = [r['target'] for r in rows]
    b = len(rows)
    rngs = [Draws(r['index'], r['temp'], model.config.vocab_size, len(y)+width, score)
            for r, y in zip(rows, ys, strict=True)]
    c = min(len(os.path.commonprefix(prompts)), min(map(len, prompts))-1)
    data = [x + y[:-1] for x, y in zip(prompts, ys, strict=True)]
    cap = max(map(len, data))
    cache = DynamicCache(config=model.config)
    if c:
        model.model(torch.tensor([prompts[0][:c]]), past_key_values=cache, use_cache=True)
        cache.batch_repeat_interleave(b)
    ix = torch.arange(c, cap)
    x = torch.tensor([z[c:] + [0]*(cap-len(z)) for z in data])
    visible = torch.arange(cap) <= ix[:,None]
    h = model.model(x, past_key_values=cache, use_cache=True, cache_position=ix,
                    attention_mask=additive(visible[None,None])).last_hidden_state
    trunks, forks = [], []
    for j, (prompt, target) in enumerate(zip(prompts, ys, strict=True)):
        first = len(prompt)-1-c
        logits = model.lm_head(h[j,first:first+len(target)])
        trunk = rngs[j].draw(logits, torch.arange(len(target)))
        trunks.append(trunk)
        # Include the terminal position even if it matches. A local proposer
        # must not know that Target stops on this token.
        forks.append({t: [] for t, (i, _) in enumerate(trunk)
                      if i != target[t] or t+1 == len(target)})
    roots = [list(d) for d in forks]
    stride = max(map(len, roots))
    root = torch.tensor([z + [0]*(stride-len(z)) for z in roots])
    prefix = torch.tensor(list(map(len, prompts)))[:,None] + root
    base = torch.arange(cap) < prefix[:,:,None]
    branch = torch.eye(stride, dtype=torch.bool)[None].expand(b,-1,-1)
    last = torch.tensor([[trunks[j][t][0] for t in ts] for j,ts in enumerate(root.tolist())])
    for step in range(1, width):
        ix = torch.arange(stride) + cap + (step-1)*stride
        visible = torch.cat([base] + [branch]*step, dim=2)
        h = model.model(last, position_ids=prefix+step-1, past_key_values=cache,
                        use_cache=True, cache_position=ix,
                        attention_mask=additive(visible[:,None])).last_hidden_state
        for j, ts in enumerate(roots):
            logits = model.lm_head(h[j,:len(ts)])
            picks = rngs[j].draw(logits, root[j,:len(ts)]+step)
            for t, pick in zip(ts, picks, strict=True):
                forks[j][t].append(pick)
            last[j,:len(ts)] = torch.tensor([i for i,_ in picks])
    if audit:
        # Check the packed conditional against an ordinary, unpadded causal
        # forward for one complete branch (including off-trunk positions).
        j = 0
        start = roots[j][0]
        path = continuation(trunks[j], forks[j], start, width)
        seq = prompts[j] + ys[j][:start] + [v[0] for v in path[:-1]]
        direct = model(torch.tensor([seq]), use_cache=False, logits_to_keep=width).logits[0]
        expected = rngs[j].draw(direct, torch.arange(start, start+width))
        if any(a!=b or abs(p-q)>1e-3 for (a,p),(b,q) in zip(path, expected, strict=True)):
            raise ValueError(f'Packed path failed unpadded audit: {path}, {expected}')
    return [dict(prompt_id=r['prompt_id'], index=r['index'], split=r['split'],
                 prompt_len=len(r['prompt']), temp=r['temp'], target=r['target'],
                 width=width, trunk=t, forks=f)
            for r,t,f in zip(rows,trunks,forks,strict=True)]


def sampled_ids(inputs, sampled):
    """Reject recycled stochastic paths from different request numbering."""
    entries = [json.loads(x) for x in sampled.read_text().splitlines()]
    metadata = entries
    if any('race_seed' not in r for r in entries):
        # First collection used a separate unpadded audit receipt.
        audit = json.loads((sampled.parent/'streams.json').read_bytes())
        if (audit['inputs_sha256'] != hashlib.sha256(inputs.read_bytes()).hexdigest()
                or audit['target_sha256'] != hashlib.sha256(sampled.read_bytes()).hexdigest()):
            raise ValueError('Audit belongs to different input or target data')
        metadata = audit['rows']
    result = {}
    for x, y, z in zip(read_inputs(inputs), entries, metadata, strict=True):
        if (y['temp'] != .8 or x['index'] != z['index'] or x['prompt_id'] != y['prompt_id']
                or z['prompt_id'] != x['prompt_id'] or race(x['index'], .8).seed != z['race_seed']):
            raise ValueError('Request seed mismatch')
        result[x['prompt_id']] = y['target']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--sampled', type=Path, help='T=.8 AR paths; otherwise use T=0')
    p.add_argument('--models', type=Path, default=Path('models/Qwen'))
    p.add_argument('--batch', type=int, default=12)
    args = p.parse_args()
    rows = sorted(read_inputs(args.inputs), key=lambda r:len(r['prompt']))
    temp = 0.8 if args.sampled else 0.0
    if args.sampled:
        sampled = sampled_ids(args.inputs, args.sampled)
    for r in rows:
        y = sampled[r['prompt_id']] if temp else r['greedy']
        assert 0<len(y)<=LIMIT and EOS not in y[:-1] and (len(y)==LIMIT or y[-1]==EOS)
        r.update(temp=temp, target=y)
    args.out.mkdir(exist_ok=False)
    for role, name, width in [('little','0.5',5), ('draft','1.8',15)]:
        t0 = time.perf_counter()
        model = load_model(args.models, name)
        with (args.out/f'{role}.jsonl').open('x') as f:
            for i in range(0,len(rows),args.batch):
                batch = rows[i:i+args.batch]
                produced = packed(model, batch, width, audit=True)
                for r in produced:
                    f.write(json.dumps(r, separators=(',',':'))+'\n')
                f.flush()
                print(role, i+len(batch), 'audited; forks', sum(len(r['forks']) for r in produced),
                      'elapsed', round(time.perf_counter()-t0,1), flush=True)
        del model


if __name__ == '__main__':
    main()
