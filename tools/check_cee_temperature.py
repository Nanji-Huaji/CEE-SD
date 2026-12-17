"""Audit complete shared_match temperature runs offline, without loading models."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

COST = Path(__file__).resolve().parents[1] / 'configs/compute_cost_model_qwen15_orin4090.json'
SIZES = dict(warmup=1, pilot=12, fit=160, valid=40, train=400, test=24)
TRAIN = (0., .2, .5, .7, 1.)
TEST = TRAIN + (.3, .6, .8)
ARMS = ('fixed', 'v3', 'calibrated', 'v3cal', 'new')
THRESHOLDS = {'main': (.1, .2, .35, .5, .65, .8, .9, .99),
              'little': (.4, .5, .6, .7, .8, .9)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and 0 <= x < math.inf


def check_actions(r, hist):
    actions, n = r['actions'], r['target_forward_times']
    if r['arm'] in ('fixed', 'calibrated'):
        require(actions == {}, 'unexpected actions')
        return
    require(actions.keys() == THRESHOLDS.keys(), 'expected both policies')
    for role, grid in THRESHOLDS.items():
        fields = {'threshold', 'topk'} if role == 'main' else {'threshold'}
        require(actions[role].keys() == fields, f'{role} action schema')
        values = actions[role]['threshold']
        require(isinstance(values, list) and len(values) == n and all(v in grid for v in values),
                f'{role} threshold history')
        # Decisions apply only to the following round of the same request.
        hist[r['arm']][str(float(r['temp']))][role].update(map(str, values[:-1]))
    ks = actions['main']['topk']
    grid = {2**i for i in range(11)} if r['arm'] in ('v3', 'v3cal') else {1}
    require(isinstance(ks, list) and len(ks) == n and all(type(k) is int and k in grid for k in ks),
            'main topk history')  # Logged, never priced in shared_match.


def check_wire(r):
    n, tokens = r['target_forward_times'], r['generated_tokens']
    little, draft = r['little_generated_tokens'], r['draft_generated_tokens']
    a, b = r['little_accepted_tokens'], r['draft_accepted_tokens']
    lf, df = r['little_forward_times'], r['draft_forward_times']
    require(all(type(x) is int and x >= 0 for x in (n, tokens, little, draft, a, b, lf, df)),
            'invalid token or forward count')
    require(isinstance(r['gen_ids'], list) and 0 < n <= tokens == len(r['gen_ids']) <= 128
            and all(type(x) is int and x >= 0 for x in r['gen_ids']), 'invalid gen_ids')
    extensions = df - n  # One Draft verification per Target round.
    require(n <= lf == little <= 5*n and n <= extensions <= 5*n and draft == a + df
            and a <= little and b <= draft and 0 <= b + n - tokens <= 11,
            'inconsistent proposals, forwards or commits')

    # Both links carry the prompt and (only at T>0) one int64 nonce. Each
    # reply is a 4-byte count and one int64 token. No probability payloads.
    initial = 8 * (r['prompt_len'] + int(r['temp'] > 0))
    require(r['edge_cloud_data_bytes'] == initial + 8*draft + 12*n
            and r['cloud_end_data_bytes'] == 0, 'edge_cloud_data_bytes or cloud_end_data_bytes')
    extra, remainder = divmod(r['edge_end_data_bytes'] - initial - 8*little - 24*n, 8)
    # All but possibly the final Target reply survive EOS/length clipping.
    # Kept candidates = Little prefix + Draft correction + new extension IDs.
    kept = min(b, tokens - n + 1)
    require(remainder == 0 and max(0, kept - a - n) <= extra <= min(extensions, kept),
            'edge_end_data_bytes outside extension bounds')
    # Each round returning extensions must first retain the Draft correction.
    # It has <=5 extensions, and every other round generated at least one.
    extra = int(extra)
    carried = kept - extra
    min_replies = max(math.ceil(extra / 5), n - (extensions - extra))
    require(carried >= min_replies + max(0, a - 5*(n - min_replies)),
            'edge_end_data_bytes missing carried prefix')
    return carried, min_replies


def check_credit(r, costs, transitions, carried, min_replies):
    c, n = r['credit'], r['target_forward_times']
    require(all(number(v) for v in c.values()), 'invalid credit')
    little = c['little_committed_tokens']
    replies = carried - little
    require(type(c['committed_tokens']) is int and c['committed_tokens'] == r['generated_tokens']
            and type(little) is int and min_replies <= replies <= n
            and 0 <= r['little_accepted_tokens'] - little <= 5*(n - replies), 'committed tokens')
    local = r['edge_end_data_bytes']
    require(c['little_bytes'] == local and c['main_bytes'] == local + r['edge_cloud_data_bytes']
            and c['reply_k_bytes'] == c['reply_k_tx_s'] == 0, 'credit bytes')
    require(math.isclose(c['little_comm_s'], r['edge_end_comm_time'])
            and math.isclose(c['main_comm_s'], r['communication_time'])
            and c['main_comm_s'] >= c['little_comm_s'] + .05*n
            and math.isclose(r['queuing_time'], .05*n), 'credit communication or queue')
    inner = r['little_forward_times'] * costs['little'] + n * costs['draft_verify']
    outer = inner + (r['draft_forward_times'] - n) * costs['draft'] + n * costs['target']
    require(math.isclose(c['little_compute_s'], inner) and math.isclose(c['main_compute_s'], outer),
            'credit compute cost')
    updates = r['updates']
    require(updates.keys() == THRESHOLDS.keys() and all(
        type(u) is int and u == max(0, transitions - 32 + 1) for u in updates.values()), 'updates')


def check_run(directory, stage, manifest):
    prompts = {i: (pid, length) for s, i, pid, length in manifest if s == stage}
    train = stage == 'train'
    if train:
        costs = json.loads(COST.read_bytes())
        for role in ('little', 'draft_verify', 'draft', 'target'):
            require(number(costs[role]) and costs[role] > 0, f'invalid {role} cost')
        rng = random.Random(20261216)
        schedule = [t for _ in range(8) for t in rng.sample(TRAIN, 5) for _ in range(10)]
        plan = [(i, t, 'train') for i, t in zip(prompts, schedule, strict=True)]
        pending = set(plan)
    else:
        pending = {(i, t, arm) for i in prompts for t in TEST for arm in ARMS}
    hist = defaultdict(lambda: defaultdict(lambda: {role: Counter() for role in THRESHOLDS}))
    totals, rows = Counter(), Counter()
    transitions = verified = 0
    path = directory / 'rows.jsonl'
    with path.open() as stream:
        for line, raw in enumerate(stream, 1):
            try:
                r = json.loads(raw)
                i, t, arm = key = r['index'], r['temp'], r['arm']
                require(type(i) is int and number(t) and key in pending, f'unexpected/duplicate {key}')
                pending.remove(key)
                require(r['split'] == stage and r['verification'] == 'shared_match'
                        and type(r['repeat']) is int and r['repeat'] == 1
                        and (r['prompt_id'], r['prompt_len']) == prompts[i], 'prompt or protocol')
                require(type(r['seed']) is int and r['seed'] == 10_000_000 + 100*i + round(10*t), 'seed')
                wire = check_wire(r)
                check_actions(r, hist)
                rows[str(float(t))] += 1
                if train:
                    require(key == plan[line - 1], 'training order or temperature curriculum')
                    transitions += r['target_forward_times'] - 1
                    check_credit(r, costs, transitions, *wire)
                    totals.update(r['credit'])
                else:
                    require('credit' not in r and 'updates' not in r, 'training data in frozen test')
                    audit = r['target_audit']
                    gaps = audit['score_gap']
                    require(type(audit['verified']) is int and isinstance(gaps, list)
                            and audit['verified'] == len(gaps) == len(r['gen_ids'])
                            and all(map(number, gaps)), 'incomplete Target audit')
                    verified += audit['verified']
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f'{path}:{line}: {exc}') from exc
    require(not pending, f'{path}: missing {len(pending)} rows, e.g. {min(pending, default=None)}')
    result = dict(questions=len(prompts), rows=sum(rows.values()), rows_by_temp=rows, thresholds=hist)
    if train:
        result.update(credit=totals, transitions_per_policy=transitions, updates=r['updates'])
    else:
        result.update(target_verified_ids=verified)
    return result


def check(train=None, test=None):
    require(train or test, 'supply --train and/or --test')
    result = {'verification': 'shared_match'}
    for stage, directory in [('train', train), ('test', test)]:
        if directory is None:
            continue
        data = (directory / 'splits.json').read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        require(result.setdefault('splits_sha256', digest) == digest, 'different splits.json')
        manifest = json.loads(data)
        require(Counter(s for s, *_ in manifest) == SIZES
                and len({(s == 'test', i) for s, i, _, _ in manifest}) == len(manifest)
                and len({p for _, _, p, _ in manifest}) == len(manifest)
                and all(type(i) is int and i >= 0 and isinstance(p, str) and p
                        and type(n) is int and 0 < n <= 560 for _, i, p, n in manifest),
                'invalid or overlapping splits.json')
        result[stage] = check_run(directory, stage, manifest)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='new JSON file')
    args = parser.parse_args()
    if not (args.train or args.test):
        parser.error('supply --train and/or --test')
    result = check(args.train, args.test)
    with args.out.open('x') as out:
        out.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
