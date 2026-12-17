"""CPU-only lookup for steady, batch-one BF16 KVCacheModel forward calls.

Anchors(D) reads local raw measurements under experiments/edge_device_model.
`cells` contains arithmetic means in synchronized wall ms, not CUDA event times.
In a prefill cell `context` denotes prompt length (KV before is zero); otherwise
it denotes KV before the call. `n` counts complete trials, or matched pairs for
the explicitly labeled gamma-one difference. No held-out/composite trials.
"""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


# Identify models by the config in the run, not by a folder nickname alone.
_CONFIG = {
    'llama-68m': 'f8bd20739c51d3c398d5143a3267cc76a283f73037f62ecc6af589bae265ab95',
    'tiny-1.1b': '486bedda3a6988332e60d9638a09ca4b260d34ebcf1b19e22cf3b140b63d8fe9',
    'qwen3-0.6b': '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd',
    'qwen3-1.7b': '1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197',
    'qwen15-0.5b': 'adac3bb8bf1b15c74312a2835e3796f6b352d817ff726960e1d5c2cd171da951',
    'qwen15-1.8b': '94945a8fd612236cdcb752ccf024ee12c2486a50f4395e702075eb2d95086e9f',
}
_DEVICE = {'4090': 'NVIDIA GeForce RTX 4090', '4060': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'orin': 'Orin'}
_CLOCK = 'sync_wall_ms'
_DIFF = 'same_sampler_gamma1_difference_K1_proxy'


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _time(x):
    _require(type(x) in (int, float) and math.isfinite(x) and x > 0, f'invalid raw ms: {x!r}')
    return x


def _one(rows, kind):
    hits = [r for r in rows if r['record_type'] == kind]
    _require(len(hits) == 1, f'expected one {kind} record, got {len(hits)}')
    return hits[0]


def _forward(dispatch, cache, *, draws=0):
    """Read actual q, K and dispatch mode from the untimed path check."""
    _require(dispatch['sample_calls'] == draws and len(dispatch['forwards']) == 1,
             'expected one forward with the specified number of draws')
    f, = dispatch['forwards']
    q, kv, buckets = f['input_tokens'], f['kv_before'], f['replay_buckets']
    _require(f['kv_after'] == kv + q and dispatch['kv_before'] == kv and q > 0,
             'inconsistent dispatch width or KV')
    if f['method'] == '_prefill':
        _require(not buckets and kv == 0, 'unexpected prefill replay or cached prefix')
        return 'eager_static_prefill', q, q
    _require(f['method'] == '_decode_step' and kv > 0, 'unexpected cached dispatch')
    if not buckets:
        return 'eager_fallback', q, q
    k, = buckets
    _require(k >= q and k in cache['captured_sizes'], 'unwitnessed replay bucket')
    return ('graph_step' if k == 1 else 'graph_verify'), q, k


class Anchors:
    """Main20 requires the new Qwen3 panels. main20=False is for the old archive."""

    def __init__(self, D, *, main20=True):
        self.D = Path(D).resolve()
        self.root = self.D.parents[1]
        self.sources = {}
        self._raw = defaultdict(list)
        self._origins = defaultdict(set)
        receipts = {}
        manifest = self.D / 'latency_atlas/historical/receipts.json'
        if not main20 and manifest.is_file():
            receipts = json.loads(self._bytes(manifest))
        for stem, model in [('llama', 'tiny-1.1b'), ('qwen3', 'qwen3-1.7b'), ('qwen15', 'qwen15-1.8b')]:
            for tag in ('main-r1', 'boundary-r3'):
                self._load(self.D / 'autodl/results' / f'{stem}-{tag}.jsonl', '4090', model, self._grid)
        for name, model in [('grid_tiny', 'tiny-1.1b'), ('grid_base', 'qwen3-1.7b'),
                            ('grid_q15', 'qwen15-1.8b'), ('grid_bracket', 'qwen15-1.8b'), ('edge68', 'llama-68m')]:
            if name in receipts:
                ref = receipts[name]
                self._load(self.root / ref['path'], '4060', model, self._grid, ref['sha256'])
        for tag in ('all-grid', 'all-repeat'):
            self._load(self.D / 'latency_atlas/raw' / tag / 'result.jsonl', 'orin', 'llama-68m', self._orin)
        if main20:
            from qwen3_boards import add_calibration
            add_calibration(self)
        else:
            for name, model in [('qwen06', 'qwen3-0.6b'), ('qwen05', 'qwen15-0.5b')]:
                path = self.D / 'end_little_4060/hardware/raw' / name / f'{name}.jsonl'
                self._load(path, '4060', model, self._little, receipts.get(name, {}).get('sha256'))

        self.cells = []
        self._index = defaultdict(list)
        for key, raw in sorted(self._raw.items()):
            board, model, mode, context, q, k, cap, evidence = key
            prefill = mode == 'eager_static_prefill'
            cell = dict(board=board, model=model, op='prefill' if prefill else ('decode' if q == 1 else 'verify'),
                        mode=mode, context=context, kv_before=0 if prefill else context,
                        input_width=q, physical_width=k, cache_capacity=cap,
                        n=len(raw), n_raw=len(raw) * (2 if evidence == _DIFF else 1), ms=fmean(raw),
                        evidence=evidence, clock=_CLOCK, statistic='arithmetic_mean',
                        device=_DEVICE[board], dtype='bfloat16', batch_size=1, attention='sdpa',
                        config_sha256=_CONFIG[model], sources=';'.join(sorted(self._origins[key])))
            self.cells.append(cell)
            self._index[board, model, prefill].append(cell)
        del self._raw, self._origins
        self._curve = lru_cache(maxsize=4096)(self._select)

    def _bytes(self, path, expected=None):
        rel = path.resolve().relative_to(self.root).as_posix()
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        _require(expected is None or expected == digest, f'SHA256 mismatch: {rel}')
        self.sources[rel] = digest
        return data

    def _load(self, path, board, model, ingest, expected=None):
        if not path.is_file():
            return
        path = path.resolve()
        path.relative_to(self.D)  # receipts may only reference this data tree
        rows = [json.loads(line) for line in self._bytes(path, expected).splitlines() if line.strip()]
        dev, m, start = (_one(rows, kind) for kind in ('device', 'model', 'run_start'))
        hidden = m.get('hidden_states', m.get('output_hidden_states', m.get('load_kwargs', {}).get('output_hidden_states')))
        _require(dev['device'] == _DEVICE[board] and m['config_sha256'] == _CONFIG[model]
                 and m['dtype'] == 'torch.bfloat16' and m.get('param_dtypes', [m['dtype']]) == ['torch.bfloat16']
                 and m['batch_size'] == 1 and hidden is True and m['temperature'] == 0
                 and m.get('attention', m.get('load_kwargs', {}).get('attn_implementation')) == 'sdpa'
                 and all(r['run_id'] == start['run_id'] for r in rows), f'device/model/run mismatch in {path}')
        ingest(rows, board, model, path.relative_to(self.root).as_posix())

    def _add(self, board, model, path, mode, context, q, k, cap, evidence, raw):
        _require(0 < q <= k and cap >= (q if mode == 'eager_static_prefill' else context + q)
                 and raw, f'invalid calibration shape or missing timings in {path}')
        key = board, model, mode, context, q, k, cap, evidence
        self._raw[key].extend(raw)
        self._origins[key].add(path)

    def _grid(self, rows, board, model, path):
        start = _one(rows, 'run_start')
        _require('prefill excludes cold history allocation/graph capture' in start['calibration_scope']
                 and start['args']['warmup'] > 0, f'not steady calibration: {path}')
        for r in rows:
            if r['record_type'] != 'calibration' or r['status'] != 'ok':
                continue  # includes partial q15 grid: only its successful cells are admissible
            q, ctx, cap = r['input_tokens'], r['context_tokens'], r['capacity_tokens']
            k, mode = r['graph_bucket_k'], r['effective_mode']
            _require(r['cache_class'] == 'StaticCache' and r['requested_mode'] == 'graph', path)
            if r['operation'] == 'prefill':
                _require(q == ctx and r['cached_tokens_before'] == 0 and k is None
                         and mode == 'eager_static_prefill', path)
                k = q
            else:
                _require(r['operation'] in ('decode', 'verify') and r['cached_tokens_before'] == ctx, path)
                if mode == 'graph_replay':
                    _require(k in r['captured_sizes'], path)
                    mode = 'graph_step' if k == 1 else 'graph_verify'
                else:
                    _require(mode == 'eager_fallback' and k is None, path)
                    k = q
            timings = r['timings'][_CLOCK]
            raw = [_time(x) for x in timings['raw']]
            _require(len(raw) == start['args']['reps'] and math.isclose(fmean(raw), timings['mean']), path)
            self._add(board, model, path, mode, ctx, q, k, cap, 'pure_forward', raw)

    def _orin(self, rows, board, model, path):
        start, cache = _one(rows, 'run_start'), _one(rows, 'cache')
        _require(cache['cache_class'] == 'StaticCache' and start['warm_reps'] > 0, path)
        keys = ('prompt_id', 'context_tokens', 'kind', 'width')
        pure = {'prefill', 'decode_forward', 'verify_forward', 'cached_verify', 'verify', 'verify_q1'}
        dispatch, trials = {}, defaultdict(dict)
        for r in rows:
            if r.get('split') != 'calibration' or r.get('kind') not in pure:
                continue
            key = tuple(r[k] for k in keys)
            if r['record_type'] == 'dispatch':
                dispatch[key] = _forward(r, cache)  # zero draws, including pure K1 decode_forward
            elif r['record_type'] == 'trial':
                _require(not r['generated_ids'] and r['rep'] not in trials[key], path)
                trials[key][r['rep']] = _time(r[_CLOCK])
        for key, group in trials.items():
            _, ctx, kind, width = key
            mode, q, k = dispatch[key]
            _require(len(group) == start['reps'] and (q == ctx if kind == 'prefill' else q == width), path)
            self._add(board, model, path, mode, ctx, q, k, cache['capacity_tokens'],
                      'pure_forward', list(group.values()))

    def _little(self, rows, board, model, path):
        start, cache = _one(rows, 'run_start'), _one(rows, 'cache')
        _require(cache['cache_class'] == 'StaticCache' and start['warm_reps'] > 0, path)
        kinds = {'prefill': 0, 'cached_pending': 1, 'postprefill': 1}
        traces, samples = {}, defaultdict(dict)
        for r in rows:
            kind = r.get('kind')
            if kind not in kinds or r.get('gamma') != kinds[kind]:
                continue
            if r['record_type'] == 'dispatch':
                traces[kind] = r
            elif r['record_type'] == 'trial':
                _require(r['rep'] not in samples[kind] and len(r['generated_ids']) == kinds[kind], path)
                samples[kind][r['rep']] = _time(r[_CLOCK])
        for kind in kinds:
            _require(set(samples[kind]) == set(range(start['args']['reps'])), path)
        mode, q, k = _forward(traces['prefill'], cache)
        cap = cache['capacity_tokens']
        self._add(board, model, path, mode, q, q, k, cap, 'pure_forward', list(samples['prefill'].values()))
        # Same one-draw sampler in both arms, not a direct timer around a forward.
        p, b = traces['cached_pending'], traces['postprefill']
        mode, q, k = _forward(p, cache, draws=1)
        _require(b['sample_calls'] == 1 and not b['forwards'] and p['kv_before'] == b['kv_before']
                 and mode == 'graph_step' and q == k == 1, path)
        diff = [y - samples['postprefill'][rep] for rep, y in samples['cached_pending'].items()]
        if fmean(diff) > 0:
            self._add(board, model, path, mode, p['kv_before'], q, k, cap, _DIFF, diff)

    def _select(self, board, model, prefill, mode, q, k, cap):
        """One empirical point per context, never combining incompatible shapes in a cell."""
        rows = self._index.get((board, model, prefill), ())
        if not rows:
            return (), ()
        if not prefill:
            # A multi-token request uses a measured block if any exist, not
            # the single-token decode path just because K=1 is numerically near.
            block = [r for r in rows if (r['input_width'] > 1) == (q > 1)]
            rows = block or rows
        same_mode = [r for r in rows if r['mode'] == mode]
        rows = same_mode or rows
        if not prefill:
            best_k = min((abs(r['physical_width'] - k), r['physical_width']) for r in rows)[1]
            rows = [r for r in rows if r['physical_width'] == best_k]
        if cap is not None:
            best_cap = min((abs(r['cache_capacity'] - cap), r['cache_capacity']) for r in rows)[1]
            rows = [r for r in rows if r['cache_capacity'] == best_cap]
        by_context = defaultdict(list)
        for r in rows:
            by_context[r['context']].append(r)
        xs = tuple(sorted(by_context))
        # Prefer exact logical width among equal physical buckets at each L.
        ys = tuple(min(by_context[x], key=lambda r: (0 if prefill else abs(r['input_width'] - q),
                                                      r['input_width'], r['cache_capacity'], r['mode'])) for x in xs)
        return xs, ys

    @staticmethod
    def _lookup(curve, x):
        xs, ys = curve
        i = bisect_left(xs, x)
        if i == len(xs) or xs[i] == x or i == 0:
            j = min(i, len(xs) - 1)
            return ys[j]['ms'], (ys[j],), ('context_exact' if xs[j] == x else 'context_clipped')
        t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
        return ((1 - t) * ys[i - 1]['ms'] + t * ys[i]['ms'], (ys[i - 1], ys[i]), 'context_interpolated')

    def estimate(self, board, model, f):
        """Price one steady forward; the serial-q alternative is a scenario, NOT a bound."""
        prefill = f['op'] == 'prefill'
        if f['op'] not in ('prefill', 'decode', 'verify') or (prefill and f.get('graph_captures')):
            return None
        q, k, cap = f['input_width'], f['physical_width'], f['cache_capacity']
        mode = f['mode']
        if mode in ('graph', 'graph_replay') and not prefill:
            mode = 'graph_step' if k == 1 else 'graph_verify'
        context = q if prefill else f['kv_before']
        curve = self._curve(board, model, prefill, mode, 0 if prefill else q, 0 if prefill else k, cap)
        if not curve[0]:
            return None
        ms, used, where = self._lookup(curve, context)
        grade = sorted({r['evidence'] for r in used}) + [where]
        stress = ms
        capacity = any(r['cache_capacity'] != cap for r in used)
        physical = not prefill and any(r['physical_width'] != k for r in used)
        logical = not prefill and any(r['input_width'] != q for r in used)
        if physical:
            grade.append('physical_bucket_proxy')
        if logical:
            grade.append('logical_width_proxy')
        if any(r['mode'] != mode for r in used):
            grade.append('mode_proxy_' + '_'.join(sorted({r['mode'] for r in used})))
        if capacity:
            grade.append('capacity_proxy')
        if (physical or logical) and q > 1:
            base = self._curve(board, model, False, 'graph_step', 1, 1, cap)
            if base[0]:
                one, anchors, _ = self._lookup(base, context)
                if all(r['input_width'] == r['physical_width'] == 1 for r in anchors):
                    stress = max(ms, q * one)
                    grade.append('serial_q_stress')
        return dict(ms=ms, stress_ms=stress, grade='+'.join(grade), proxy_width=physical or logical,
                    kv_extrapolated=(where == 'context_clipped'), capacity_proxy=capacity, clock=_CLOCK)
