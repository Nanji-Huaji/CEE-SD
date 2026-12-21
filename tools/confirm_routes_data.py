"""Collect a new, disjoint, two-temperature confirmation panel on local CPU."""
import argparse
import json
from pathlib import Path
import random

from tools.window_headroom import BASE
from tools.window_sweep import digest

SEED = 20261218
COUNT = 64
OLD = Path('experiments/exp/rl_headroom_20261217/train/inputs.json')


def save(file, value):
    with file.open('x') as f:
        json.dump(value,f,indent=2)


def select(root):
    from datasets import Dataset
    from transformers import AutoTokenizer
    from tools.ce_arch import DATA, Gsm8kTask, arguments, encode
    from tools import cee_network as net
    task = Gsm8kTask(arguments(root)[0],AutoTokenizer.from_pretrained('models/Qwen/Qwen1.5-7B-Chat',local_files_only=True))
    source = DATA/'gsm8k-test.arrow'
    ds = Dataset.from_file(str(source))
    if len(ds)!=1319:
        raise ValueError('Unexpected GSM8K version')
    previous = json.loads((BASE/'inputs.json').read_bytes())+json.loads(OLD.read_bytes())
    exclude = set(range(400)) | set(net.indices()) | set(net.ct.old.split_indices()['test']) | set(net.ct.split_indices()['test'])
    for seed,k in [(1234,80),(1241,32)]:
        exclude.update(random.Random(seed).sample(range(len(ds)),k))
    exclude.update(r['index'] for r in previous)
    pool = sorted(set(range(len(ds)))-exclude)
    random.Random(SEED).shuffle(pool)
    seen = {r['prompt_id'] for r in previous}
    selected,skipped = [],[]
    for i in pool:
        (_,idx,pid,prompt,_), = encode(task,{'test':[(i,ds[i])]})
        if not 256<=prompt.size(1)<=432 or pid in seen:
            skipped.append(i)
            continue
        seen.add(pid)
        selected.append(dict(split='test',index=idx,prompt_id=pid,prompt=prompt[0].tolist()))
        if len(selected)==COUNT:
            break
    if len(selected)!=COUNT or len(seen)!=len(previous)+COUNT:
        raise ValueError('Invalid fresh panel')
    # Ensure the tokenization and 3-shot prompt still match the old benchmark.
    check = [r for r in previous if r['split']=='test']
    old = encode(task,{'test':[(r['index'],ds[r['index']]) for r in check]})
    if [x[2] for x in old]!=[r['prompt_id'] for r in check]:
        raise ValueError('Prompt template drift')
    root.mkdir(parents=True,exist_ok=False)
    save(root/'requests.json',selected)
    info = dict(seed=SEED,requests=digest(root/'requests.json'),dataset=digest(source),excluded=sorted(exclude),
                skipped=skipped,previous=[r['prompt_id'] for r in previous],training_check=digest(OLD),
                previous_check=digest(BASE/'inputs.json'),panel=[r['index'] for r in selected])
    save(root/'panel.json',info)
    print('Fresh panel:',len(selected),len(pool),'eligible before length filter;',len(skipped),'skipped;',info['requests'])


def collect(root,models):
    import torch
    import transformers
    from tools.window_target import read_inputs, decode, load_model, race, EOS
    rows = read_inputs(root/'requests.json')
    if digest(root/'requests.json')!=json.loads((root/'panel.json').read_bytes())['requests']:
        raise ValueError('Changed prompt panel')
    print('Local CPU',torch.__version__,transformers.__version__,torch.get_num_threads(),'threads')
    model = load_model(models,'7')
    def trim(x):
        return x[:x.index(EOS)+1] if EOS in x else x
    greedy = decode(model,rows,0.)
    save(root/'inputs.json',[dict(r,greedy=trim(y)) for r,y in zip(rows,greedy,strict=True)])
    sampled = decode(model,rows,.8)
    with (root/'target.jsonl').open('x') as f:
        for r,y in zip(rows,sampled,strict=True):
            f.write(json.dumps(dict(prompt_id=r['prompt_id'],temp=.8,target=trim(y),index=r['index'],
                                    race_seed=race(r['index'],.8).seed))+'\n')
    # A full, unpadded causal forward for prespecified prompts, both temperatures.
    audit = []
    with torch.inference_mode():
        for j in range(0,len(rows),8):
            for temp,paths in [(0.,greedy),(.8,sampled)]:
                y = trim(paths[j])
                x = torch.tensor([rows[j]['prompt']+y[:-1]])
                logits = model(x,use_cache=False,logits_to_keep=len(y)).logits[0]
                r = race(rows[j]['index'],temp)
                pred = r.sample((logits/temp).softmax(-1),0).flatten() if temp else logits.argmax(-1)
                mismatches = [k for k,(a,b) in enumerate(zip(pred.tolist(),y,strict=True)) if a!=b]
                audit.append(dict(index=rows[j]['index'],temp=temp,n=len(y),mismatches=mismatches))
    save(root/'audit.json',dict(inputs=digest(root/'inputs.json'),sampled=digest(root/'target.jsonl'),
                               torch=torch.__version__,transformers=transformers.__version__,checks=audit))
    print('Unpadded Target checks',sum(r['n'] for r in audit),'differences',sum(len(r['mismatches']) for r in audit))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=['select','collect'])
    parser.add_argument('--models',type=Path,default=Path('models/Qwen'))
    args = parser.parse_args()
    if args.stage=='select':
        select(args.root)
    else:
        collect(args.root,args.models)
