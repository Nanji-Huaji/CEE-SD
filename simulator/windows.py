"""Causal two-stage confidence stopping on same-prefix Qwen proposals."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

from .protocol import Program, compile_trace

LIMIT = 128
EOS = 151645


@dataclass(frozen=True, slots=True)
class Rule:
    little: int
    tail: int
    little_threshold: float = 0.0
    draft_threshold: float = 0.0

    def __post_init__(self):
        if not (1 <= self.little <= 5 and 0 <= self.tail <= 9
                and 0 <= self.little_threshold <= 1 and 0 <= self.draft_threshold <= 1):
            raise ValueError('Invalid caps or confidence thresholds')

    @property
    def policy(self):
        return (('fixed', 'send'), ('length', 'joint'))[bool(self.little_threshold)][
            bool(self.draft_threshold)]


def rule_grid():
    # Equal validation budgets: 5 little profiles x 10 tail profiles per family.
    lengths = [(i, 0.) for i in range(1, 6)] + [
        (2, .5), (3, .75), (5, .5), (5, .85), (5, .97)]
    tails = [(i, 0.) for i in range(10)] + [
        (i, .6) for i in (2, 3, 4, 5, 7, 9)] + [(9, p) for p in (.25, .8, .9, .97)]
    return [Rule(l, d, pl, pd) for l, pl in lengths for d, pd in tails]


@dataclass(frozen=True, slots=True)
class Paths:
    index: int
    prompt_len: int
    temp: float
    target: tuple[int, ...]
    little: tuple
    draft: tuple


@dataclass(frozen=True, slots=True)
class Replay:
    plan: Program
    rounds: int
    little: int
    tail: int
    immediate: int
    sent: int
    inner: int


def _expand(row, width):
    trunk = row['trunk']
    forks = {int(k): v for k, v in row['forks'].items()}
    y = row['target']
    if (row['width'] != width or len(y) != len(trunk)
            or set(forks) != {j for j, (a, _) in enumerate(trunk) if a != y[j] or j+1==len(y)}
            or any(len(t) != width-1 for t in forks.values())):
        raise ValueError('Missing or incorrectly rooted off-prefix branch')
    for path in [trunk, *forks.values()]:
        for token, prob in path:
            if type(token) is not int or not 0 <= token < 151936 or not 0 <= prob <= 1:
                raise ValueError('Invalid proposal token or confidence')
    result = []
    for j in range(len(y)-1, -1, -1):
        # A matching ID leaves the next prefix identical. Otherwise follow the
        # independent full local continuation, not future target-prefix draws.
        suffix = forks[j] if j in forks else result[-1][:width-1]
        result.append((trunk[j], *suffix))
    return tuple(reversed(result))


def load_paths(root: Path, split: str):
    if split not in ('valid', 'test'):
        raise ValueError(split)
    inputs = json.loads((root/'inputs.json').read_bytes())
    expected = {}
    seen = set()
    with (root/'target.jsonl').open() as f:
        for x, y in zip(inputs, map(json.loads, f), strict=True):
            n = len(x['prompt'])
            pid = hashlib.sha256(struct.pack(f'<{n}q', *x['prompt'])).hexdigest()
            if (pid in seen or pid != x['prompt_id'] or pid != y['prompt_id']
                    or y['temp'] != .8 or x['split'] not in ('valid','test')):
                raise ValueError('Missing or mismatched canonical request')
            seen.add(pid)
            if x['split'] == split:
                for temp, target in [(0., x['greedy']), (.8, y['target'])]:
                    key = (temp, x['index'])
                    if key in expected:
                        raise ValueError('Duplicate index within split')
                    expected[key] = (pid, n, target)
    items = []
    for folder, temp in [('greedy', 0.), ('sampled', .8)]:
        def records(model):
            with (root/folder/f'{model}.jsonl').open() as f:
                for line in f:
                    r = json.loads(line)
                    if r['split'] == split:
                        yield r
        for l, d in zip(records('little'), records('draft'), strict=True):
            y = l['target']
            if (l['temp'] != temp or not 0 < len(y) <= LIMIT or EOS in y[:-1]
                    or expected.get((temp,l['index'])) != (l['prompt_id'],l['prompt_len'],y)
                    or any(type(v) is not int or not 0 <= v < 151936 for v in y)
                    or (len(y)<LIMIT and y[-1]!=EOS)
                    or any(l[k]!=d[k] for k in ('index','prompt_id','prompt_len','temp','target'))):
                raise ValueError('Inconsistent target path')
            items.append(Paths(l['index'], l['prompt_len'], temp, tuple(y),
                               _expand(l, 5), _expand(d, 15)))
    keys = {(r.temp, r.index) for r in items}
    indices = {i for _, i in keys}
    if keys != expected.keys() or len(items) != len(keys) or len(items) != 2*len(indices) or not items:
        raise ValueError('Incomplete request pairing')
    return sorted(items, key=lambda r:(r.temp, r.index))


def decide(rule, remaining, little, draft):
    """No Target path, future length, rejection labels or future queue states.

    Consume one Little output at a time. Edge sees all verified Draft rows up
    to the correction in a single forward, then consumes one locally decoded
    token per step. Including a low-confidence ID costs a forward even when it
    immediately triggers a send.
    """
    lmax = min(rule.little, max(1, remaining-2))
    l = 0
    while l < lmax:
        l += 1
        if little[l-1][1] < rule.little_threshold:
            break
    i = 0
    while i < l and little[i][0] == draft[i][0]:
        i += 1
    # i accepted IDs plus one Draft correction/bonus already available.
    m = i+1
    bound = min(m+rule.tail, remaining-1)
    if rule.draft_threshold:
        if any(draft[j][1] < rule.draft_threshold for j in range(m)):
            return l, i, m
        while m < bound:
            m += 1
            if draft[m-1][1] < rule.draft_threshold:
                break
    else:
        m = max(m, bound)
    return l, i, m


def replay(path, rule):
    target = path.target
    trace, windows = [], []
    t = 0
    while t < len(target):
        proposal = path.draft[t]
        l, i, m = decide(rule, LIMIT-t, path.little[t], proposal)
        # Only now reveal Target. All matched IDs and the correction/bonus
        # condition on the actual accepted prefix. No post-EOS positions needed.
        a = 0
        while a < m and t+a < len(target) and proposal[a][0] == target[t+a]:
            a += 1
        # On an exact terminal match the unused bonus is clipped.
        k = min(a+1, len(target)-t)
        trace.append((i, m, a, k, 0, 0))
        windows.append((l, m-i-1))
        t += k
    row = dict(arm='E', window=str(rule), gen_ids=target, trace=trace,
               index=path.index, prompt_len=path.prompt_len, temp=path.temp)
    program = compile_trace(row, round_windows=windows)
    return Replay(program, len(trace), sum(l for l,_ in windows), sum(d for _,d in windows),
                  sum(d==0 for _,d in windows), sum(r[1] for r in trace), sum(r[0] for r in trace))
