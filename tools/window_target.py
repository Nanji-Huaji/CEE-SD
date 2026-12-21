"""Build canonical AR paths for each request, independent of window choices."""
import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path

import torch
import transformers
from transformers import Qwen2ForCausalLM, StaticCache

from src.shared_match import SharedRace

EOS = 151645
LIMIT = 128


def read_inputs(path):
    rows = json.loads(path.read_bytes())
    for r in rows:
        ids = r['prompt']
        digest = hashlib.sha256(struct.pack(f'<{len(ids)}q', *ids)).hexdigest()
        if digest != r['prompt_id'] or r['split'] not in ('train', 'valid', 'test'):
            raise ValueError('Invalid input')
    if len({r['prompt_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate request')
    return rows


def load_model(root, size):
    return Qwen2ForCausalLM.from_pretrained(
        root / f'Qwen1.5-{size}B-Chat', local_files_only=True,
        dtype=torch.float32, attn_implementation='sdpa',
    ).eval()


def race(index, temp):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10000000 + 100*index + round(10*temp))
        return SharedRace(0)


def sample(logits, temp, races, step):
    if not temp:
        return logits.argmax(-1)
    # Match SharedRace at the absolute generated position. Batched equivalent
    # of argmax(softmax(logits / T) / noise); page shape is role-independent.
    page, j = divmod(step, SharedRace.PAGE)
    noise = torch.stack([r._page(logits, page)[j] for r in races])
    return ((logits / temp).softmax(-1) / noise).argmax(-1)


def additive(visible):
    return torch.zeros_like(visible, dtype=torch.float32).masked_fill_(~visible, -torch.inf)


@torch.inference_mode()
def decode(model, rows, temp, limit=LIMIT):
    """One AR decode batch. Share only identical prompt KV, mask internal padding."""
    prompts = [r['prompt'] for r in rows]
    b = len(rows)
    n = max(map(len, prompts))
    c = min(len(os.path.commonprefix(prompts)), min(map(len, prompts))-1)
    cache = StaticCache(config=model.config, max_cache_len=n+limit)
    if c:
        seed = model.model(torch.tensor([prompts[0][:c]]), use_cache=True).past_key_values
        for a, s in zip(cache.layers, seed.layers, strict=True):
            a.update(s.keys.expand(b,-1,-1,-1), s.values.expand(b,-1,-1,-1),
                     {'cache_position': torch.arange(c)})
        del seed
    lens = torch.tensor(list(map(len, prompts)))
    x = torch.tensor([[0]*(n-len(p))+p[c:] for p in prompts])
    axis = torch.arange(n+limit)
    valid = (axis < c) | (axis >= (n+c-lens[:, None]))
    positions = (valid.long().cumsum(-1)-1).clamp_min(0)
    assert torch.equal(positions[:,n-1]+1,lens)
    races = [race(r['index'], temp) for r in rows]
    output = []
    start = time.perf_counter()
    for step in range(limit):
        ix = torch.arange(c if not step else n+step-1, n+step)
        mask = (axis <= ix[:,None]) & valid[:,None,None,:]
        out = model(x, position_ids=positions[:,ix], cache_position=ix,
                    attention_mask=additive(mask), past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        logits = out.logits[:,0]
        if not torch.isfinite(logits).all():
            raise ArithmeticError('Invalid logits')
        x = sample(logits, temp, races, step)[:,None]
        output.append(x)
        if step == 0 or (step+1)%16 == 0:
            print(f'AR {step+1}/{limit}, {time.perf_counter()-start:.1f}s', flush=True)
    return torch.cat(output, 1).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--models', type=Path, default=Path('models/Qwen'))
    args = p.parse_args()
    rows = read_inputs(args.inputs)
    print('Loading 7B', torch.__version__, transformers.__version__, torch.get_num_threads(), flush=True)
    model = load_model(args.models, '7')
    paths = decode(model, rows, 0.8)
    with args.out.open('x') as f:
        for row, ids in zip(rows, paths, strict=True):
            if EOS in ids:
                ids = ids[:ids.index(EOS)+1]
            f.write(json.dumps(dict(prompt_id=row['prompt_id'], temp=0.8, target=ids,
                                    index=row['index'], race_seed=race(row['index'], .8).seed))+'\n')


if __name__ == '__main__':
    main()
