"""One GPU, static windows and real model calls. No network features, policy or training."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from time import perf_counter

import torch
import transformers
from datasets import Dataset
from transformers import AutoTokenizer

from eval.decoder import ModelStore
from eval.eval_gsm8k import Gsm8kTask
from src.baselines.cee import _TokenMatch
from src.graph_decode import graph_mode_cache_kwargs
from src.utils import seed_everything
from tools.arp_gpu_experiment import encode, gpu_stats
from tools.ce_arch_cost import (COST, GRID, N_TEST, N_VALID, TEMPS, counters, select,
                                selected_jobs, widths)
from tools.cee_network import indices
from tools.cee_route_experiment import arguments
from tools.cee_temperature import CAPACITY, audit_target, seed_for, split_indices

DATA = Path('experiments/exp/arp_seeta_logcenti_20261213/cache/datasets/gsm8k/main/0.0.0/'
            'cc7b047b6e5bb11b4f1af84efc572db110a51b3c')


def prepare(args):
    task = Gsm8kTask(args, AutoTokenizer.from_pretrained(args.target_model, local_files_only=True))
    train, test = (Dataset.from_file(str(DATA/f'gsm8k-{s}.arrow')) for s in ('train', 'test'))
    if (len(train), len(test)) != (7473, 1319):
        raise ValueError('Unexpected dataset')
    # Reserve earlier network pilot and expansion. Tune only on GSM8K train.
    parts = split_indices()
    ids = indices()[32:32+N_TEST]
    rows = encode(task, dict(warmup=[(i, train[i]) for i in parts['warmup']],
                             valid=[(i, train[i]) for i in parts['valid'][:N_VALID]],
                             test=[(i, test[i]) for i in ids]))
    manifest = [(s, i, pid, x.size(1)) for s, i, pid, x, _ in rows]
    n = max(m[-1] for m in manifest)
    if len(manifest) != N_VALID+N_TEST+1 or n+args.max_tokens+16 > CAPACITY:
        raise ValueError(f'Invalid sample set or maximum prompt length {n}')
    digest = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    print(f'{len(rows)} prompts, longest {n}, SHA256 {digest}', flush=True)
    return task, rows, manifest, digest


def verify(decoder, proposal, source, dest, match):
    dest.forward_context(proposal.tokens)
    decision = decoder._cee_verify_proposal(
        proposal, source, dest, wire_probabilities=proposal.probabilities,
        output_device=proposal.tokens.device, matcher=match)
    kept = proposal.tokens[:, :decision.accepted_end+1]
    return decision, torch.cat((kept, decision.token), dim=1)


@torch.no_grad()
def decode(decoder, x, caches, arm, window):
    """Use exactly the active roles, including when the limit truncates a bonus."""
    l, d = widths(arm, window)
    little, draft, target = (caches[k] for k in ('little', 'draft', 'target'))
    prefix = x.to(target.device)
    limit = x.size(1) + decoder.args.max_tokens
    temp = decoder.args.temp
    match = _TokenMatch(temp, shared=True, prompt_length=x.size(1)) if arm in 'ACEF' else None
    trace = []
    while prefix.size(1) < limit:
        start = prefix.size(1)
        i = m = a = il = ow = 0
        if arm == 'A':
            row = target.forward_context(prefix)
            output = torch.cat((prefix, match.draw(row, start)), dim=1)
        else:
            proposer = draft if d else little
            if l and d:
                inner = decoder._cee_propose(little, prefix, l, None, matcher=match)
                first, carried = verify(decoder, inner, little, draft, match)
                i = first.accepted_count
                if temp and not match:
                    il = torch.count_nonzero(inner.probabilities)
                tail = decoder._cee_propose(draft, carried, d, None, matcher=match)
                outer = decoder._cee_target_proposal(first, tail, start)
            else:
                outer = decoder._cee_propose(proposer, prefix, l+d, None, matcher=match)
            final, output = verify(decoder, outer, proposer, target, match)
            m, a = outer.count, final.accepted_count
            if temp and not match:
                ow = torch.count_nonzero(outer.probabilities)
        prefix, stop = decoder._stop_at_eos(output[:, :limit], start)
        end = prefix.size(1)-1
        for c in caches.values():
            if c.current_length > end:
                c.rollback(end)
        trace.append([i, m, a, end+1-start, il, ow])
        if stop:
            break
    return prefix, trace


@torch.no_grad()
def run_one(decoder, task, item, arm, w):
    split, index, pid, x, gold = item
    temp = decoder.args.temp
    k = 32 if arm in 'BD' and temp else 0
    caches = decoder._acquire_three_layer_caches(
        '_adaptive_tridecoding_caches', graph_mode_cache_kwargs(decoder.args, cap=16), k,
        cache_kwargs={'max_length': CAPACITY})
    if any(c.current_length or c._temperature != temp or c._top_p or
           c._top_k != (0 if r == 'target' else k) for r, c in caches.items()):
        raise RuntimeError('Unexpected cache parameters')
    seed = seed_for(index, temp)
    seed_everything(seed)
    torch.cuda.synchronize()
    start = perf_counter()
    seq, trace = decode(decoder, x, caches, arm, w)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    target = caches['target']
    if target.current_length != seq.size(1)-1:
        raise RuntimeError('Wrong Target endpoint')
    l, d = widths(arm, w)
    for role, active in [('little', l), ('draft', d), ('target', 1)]:
        c = caches[role]
        if bool(c.current_length) != bool(active) or c.current_length > target.current_length:
            raise RuntimeError('Inactive role was used or cache inconsistent')
        if active:
            g = c._graph_runner
            if (g.graph is None or g.capture_count != 4 or set(g.verify_graphs) != {4, 8, 16}
                    or g.nnz != c.current_length or g.max_len != CAPACITY):
                raise RuntimeError('Invalid graph state')
    ids = seq[0, x.size(1):].tolist()
    verified = 0
    if not temp or arm in 'ACEF':
        verified = audit_target(target, x.size(1), ids, seed, temp)['verified']
    text = task.tokenizer.decode(ids, skip_special_tokens=True).strip()
    return dict(split=split, index=index, prompt_id=pid, prompt_len=x.size(1), seed=seed,
                arm=arm, window=w, temp=temp, time=elapsed, gen_ids=ids,
                trace=[list(map(int, r)) for r in trace], verified=verified,
                correct=bool(task.is_correct(text, gold)))


def run(decoder, task, rows, out):
    cost = json.loads(COST.read_bytes())
    choices = {str(t): {} for t in TEMPS}
    total = 0
    with (out/'rows.jsonl').open('x') as f:
        # Keep cache identity constant within each block. Include A in the ID-only block.
        for t in TEMPS:
            decoder.args.temp = t
            for arms in ('ACEF', 'BD'):
                warm = run_one(decoder, task, rows[0], arms[-2] if arms == 'ACEF' else 'D', '5+5')
                counters(warm, cost)
                print(f'Warmed T={t} {arms} {gpu_stats()}', flush=True)
                jobs = [(a, w) for a in arms for w in GRID[a]]
                valid = []
                for split in ('valid', 'test'):
                    for j, item in enumerate(r for r in rows if r[0] == split):
                        order = jobs.copy()
                        random.Random(seed_for(item[1], t)+17).shuffle(order)
                        for arm, w in order:
                            row = run_one(decoder, task, item, arm, w)
                            counters(row, cost)
                            f.write(json.dumps(row, allow_nan=False)+'\n')
                            total += 1
                            if split == 'valid':
                                valid.append(row)
                        f.flush()
                        if j % 4 == 0 or j+1 in (N_VALID, N_TEST):
                            print(f'{t=} {arms} {split} {j+1}: {total} runs saved', flush=True)
                    if split == 'valid':
                        picked = select(valid, arms, cost)
                        for s, cell in picked.items():
                            choices[str(t)].setdefault(s, {}).update(cell)
                        jobs = selected_jobs(picked)
                        print('Frozen windows:', jobs, flush=True)
    (out/'choices.json').write_text(json.dumps(choices, indent=2))
    stats = dict(gpu_stats(), runs=total)
    (out/'done.json').write_text(json.dumps(stats, indent=2))
    print('Finished', stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--execute', help='CPU-preflight prompt SHA256, required for GPU')
    opt = parser.parse_args()
    out = opt.out
    out.mkdir(parents=True, exist_ok=False)
    args, argv = arguments(out)
    args.probe_cache_max_length = CAPACITY
    # The old greedy route runner inherits top_p=.95, inactive at T=0.
    args.top_p = 0.0
    argv.extend(['--top_p', '0'])
    if args.top_k or args.use_rl_adapter or args.max_tokens != 128:
        raise ValueError('Unexpected decoder defaults')
    task, rows, manifest, digest = prepare(args)
    meta = dict(manifest=manifest, digest=digest, argv=argv, capacity=CAPACITY,
                eos=task.tokenizer.eos_token_id, temps=TEMPS, grid=GRID)
    if not opt.execute:
        (out/'plan.json').write_text(json.dumps(meta, indent=2))
        return
    if (opt.execute != digest or torch.cuda.device_count() != 1
            or any(v and (k.endswith('_TRACE') or k == 'ARP_CALIB_MAP') for k, v in os.environ.items())):
        raise RuntimeError('Check single GPU, prompt hash and tracing flags')
    seed_everything(args.seed)
    decoder = ModelStore().new_decoder(args, 'gsm8k')
    if decoder._eos_token_id() != meta['eos'] or meta['eos'] is None:
        raise RuntimeError('Inconsistent EOS')
    meta.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                transformers=transformers.__version__, cuda=torch.version.cuda)
    (out/'inputs.json').write_text(json.dumps(meta, indent=2))
    run(decoder, task, rows, out)


if __name__ == '__main__':
    main()
