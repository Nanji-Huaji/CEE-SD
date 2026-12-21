"""Build a small new RL shard, disjoint from both existing evaluation splits."""
import argparse
import hashlib
import json
from pathlib import Path

from tools.window_headroom import BASE

SOURCE = Path('experiments/exp/cee_temp_20261215/train/rows.jsonl')


def main():
    from datasets import Dataset
    from transformers import AutoTokenizer
    from tools.ce_arch import DATA, arguments, encode, Gsm8kTask
    from tools.cee_temperature import split_indices
    from tools.window_target import LIMIT, EOS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    rows = [r for r in map(json.loads,SOURCE.read_text().splitlines()) if r['temp']==0.]
    seen = {r['prompt_id'] for r in json.loads((BASE/'inputs.json').read_bytes())}
    ids = set(split_indices()['train'])
    rows = rows[:24]
    assert len(rows)==24 and len(set(r['index'] for r in rows))==24
    cfg = arguments(args.out)[0]
    task = Gsm8kTask(cfg, AutoTokenizer.from_pretrained(cfg.target_model,local_files_only=True))
    dataset = Dataset.from_file(str(DATA/'gsm8k-train.arrow'))
    samples = [(r['index'],dataset[r['index']]) for r in rows]
    examples = []
    for orig,(_,index,pid,x,_) in zip(rows,encode(task,{'train':samples}),strict=True):
        assert orig['split']=='train' and orig['verification']=='shared_match'
        assert index in ids and pid==orig['prompt_id'] and pid not in seen
        target = orig['gen_ids']
        assert EOS not in target[:-1] and 0<len(target)<=LIMIT and (len(target)==LIMIT or target[-1]==EOS)
        examples.append(dict(index=index,split='train',prompt_id=pid,prompt=x[0].tolist(),greedy=target))
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'inputs.json').write_text(json.dumps(examples))
    (args.out/'source.json').write_text(json.dumps(dict(path=str(SOURCE),
            sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),selection='first 24 T=0'),indent=2))
    print('Verified',len(rows),'disjoint prompts and',sum(len(x['greedy']) for x in examples),'positions')


if __name__=='__main__':
    main()
