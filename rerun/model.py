"""Inference for core.Node. Importing this module does not require torch."""
import hashlib
import json
import math
import os
import subprocess
import time
from itertools import accumulate
from pathlib import Path

from config import eos_ids


def place_layers(sizes, free, split=None):
    """Return cumulative layer ends. Optional split gives interior cuts, e.g. [12, 27]."""
    n, m = len(sizes), len(free)
    if not 1 <= m <= n or min(sizes) <= 0 or min(free) < 0:
        raise ValueError("Need positive layer sizes and one or more layers per GPU")
    totals = list(accumulate(sizes, initial=0))
    if isinstance(split, int):
        split = [split]
    if split is not None:
        cuts = [0, *split, n]
        if len(cuts) != m + 1 or not all(type(i) is int for i in cuts) or cuts != sorted(set(cuts)):
            raise ValueError("Specify one increasing interior layer cut per device boundary")
    # For each reachable prefix, minimize peak fraction of free memory used.
    best = {0: (0, [])}
    for i, capacity in enumerate(free):
        nxt = {}
        for start, (peak, ends) in best.items():
            choices = [cuts[i + 1]] if split is not None else range(start + 1, n - (m - i - 1) + 1)
            for end in choices:
                used = totals[end] - totals[start]
                if used > capacity:
                    break
                cost = max(peak, used / capacity)
                if end not in nxt or cost < nxt[end][0]:
                    nxt[end] = cost, ends + [end]
        best = nxt
    if n not in best:
        raise MemoryError(f"Cannot place {sum(sizes)} bytes on free bytes {free} with split={split}")
    return best[n][1]


def _smi(query):
    result = subprocess.check_output(["nvidia-smi", "--query-" + query, "--format=csv,noheader"],
                                     text=True, stderr=subprocess.STDOUT, timeout=15)
    return [line.split(", ") for line in result.strip().splitlines()]


def _ours(pid):
    try:
        return os.getpgid(pid) == os.getpgid(0)
    except ProcessLookupError:                                                 # ended since the query
        return True


class GPUCheck:
    """Check visible CUDA ordinals, matching nvidia-smi by UUID even after renumbering."""
    def __init__(self, devices):
        import torch
        if not devices or len(set(devices)) != len(devices) or any(
            type(i) is not int or not 0 <= i < torch.cuda.device_count() for i in devices
        ):
            raise ValueError(f"Invalid CUDA devices {devices}, visible count {torch.cuda.device_count()}")
        try:
            drivers = dict(_smi("gpu=uuid,driver_version"))
        except (OSError, subprocess.SubprocessError, ValueError):
            drivers = {}
        self.cards = []
        for i in devices:
            props = torch.cuda.get_device_properties(i)
            uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
            free, total = torch.cuda.mem_get_info(i)
            self.cards.append(dict(device=i, name=props.name, uuid=uuid, driver=drivers.get(uuid),
                                   free_bytes=free, total_bytes=total))
        self.check()

    def check(self):
        try:
            jobs = [(u, int(pid)) for u, pid in _smi("compute-apps=gpu_uuid,pid")]
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            for card in self.cards:
                card["process_query"] = f"unavailable: {exc}"
            return self.cards
        for card in self.cards:
            pids = {pid for u, pid in jobs if u == card["uuid"]}
            # The cloud model runs in a child process, possibly on the same card. In a container
            # nvidia-smi may print host PIDs, which cannot be attributed to anyone: record those.
            hidden = {pid for pid in pids if not os.path.exists(f"/proc/{pid}")}
            others = {pid for pid in pids - hidden if not _ours(pid)}
            if others:
                raise RuntimeError(f"Other compute PIDs on CUDA {card['device']}: {sorted(others)}")
            card["process_query"] = (f"unattributable PIDs {sorted(hidden)}" if hidden else
                                     "ok" if pids else "no processes reported (own context invisible)")
        return self.cards


def _validate(ids, keep):
    if not 1 <= keep <= len(ids):
        raise ValueError(f"keep={keep} must be between 1 and the input length ({len(ids)})")


class _Lease:
    """What a step on the fixed cache of a runner hands out: a length. It ends when the runner starts another sequence."""
    def __init__(self, key, n=0):
        self.key, self.n = key, n

    def get_seq_length(self):
        return self.n

    def crop(self, n):
        self.n = min(self.n, n)

    def prefix(self, n):
        """A second view. Both stay valid only while they are extended with the tokens of one common text."""
        return _Lease(self.key, min(self.n, n))


class _FakeCache(list):
    def crop(self, n):
        del self[n:]

    def get_seq_length(self):
        return len(self)


class FakeRunner:
    """All seeds share the target. The seed controls agreement and alternative tokens."""
    def __init__(self, vocab, seed, agree):
        if vocab < 2 or not 0 <= agree <= 1:
            raise ValueError("Need vocab >= 2 and 0 <= agree <= 1")
        self.vocab, self.seed, self.agree = vocab, seed, agree

    def _predict(self, prefix):
        context = hashlib.blake2b(json.dumps(prefix).encode(), digest_size=16).digest()
        token = int.from_bytes(context, "little") % self.vocab
        draw = hashlib.blake2b(context + str(self.seed).encode(), digest_size=16).digest()
        if int.from_bytes(draw[:8], "little") >= self.agree * 2**64:
            token = (token + 1 + int.from_bytes(draw[8:], "little") % (self.vocab - 1)) % self.vocab
        # One winning logit, all other logits zero.
        margin = 1 + draw[-1] / 64
        z = math.exp(margin) + self.vocab - 1
        return [token, margin, math.log(z) - margin * math.exp(margin) / z]

    def step(self, ids, cache=None, keep=1, feats=False):
        _validate(ids, keep)
        if cache is None:
            cache = _FakeCache()
        cache.extend(ids)
        if feats:
            return self._predict(cache), cache
        return [self._predict(cache[:i])[0] for i in range(len(cache) - keep + 1, len(cache) + 1)], cache

    def scan(self, ids, keep):
        return [self._predict(ids[:i]) for i in range(len(ids) - keep + 1, len(ids) + 1)], _FakeCache(ids)

    def check(self, ids, out):
        bad = []
        for i, emitted in enumerate(out):
            token, gap, _ = self._predict(ids + out[:i])
            if emitted != token:
                bad.append((i, gap))
        return bad

    def warm(self, draft=True, check=True):
        pass

    def info(self):
        return dict(model="fake", vocab=self.vocab, seed=self.seed, agree=self.agree)


class Runner:
    """devices is a CUDA ordinal or ordered list. split gives interior layer cuts.

    Set core.EOS = cloud.eos in the decoding process. Call runner.guard.check()
    between questions. Admission covers resident weights, not a future KV cache.

    On one card, step() works on one fixed cache, so a runner follows one sequence at a
    time. Passes of up to WIDTH tokens are recorded as CUDA graphs and replayed. Launching
    the kernels one by one takes longer than computing them for a small model or on a slow
    CPU, and would be timed as if it were the speed of the device. SD_GRAPH=0 turns
    this off, for comparison. Over several cards, passes are launched one by one.
    """
    CACHE = int(os.getenv("SD_CACHE", 640))                                    # tokens of prompt, output and drafts; every pass reads all of it
    WIDTH = 24

    def __init__(self, spec, devices=None, *, split=None):
        import torch
        import transformers
        import _weights as weights

        start = time.perf_counter()
        folder = Path(spec["folder"]).expanduser()
        self.eos = eos_ids(folder)
        devices = spec["devices"] if devices is None else devices
        devices = [devices] if isinstance(devices, int) else list(devices)
        net = weights.skeleton(folder, spec["kind"])
        mapping = weights.checkpoint(folder, net)
        awq = spec["kind"] == "awq"
        lib = weights.load_ops() if awq else None
        sizes = weights.layer_bytes(net, mapping, len(devices) > 1)
        self.guard = GPUCheck(devices)
        self.devices = [torch.device("cuda", i) for i in devices]
        self.ends = place_layers(sizes, [c["free_bytes"] for c in self.guard.cards], split)
        placement = []
        for card, device, end in zip(self.guard.cards, self.devices, self.ends):
            card["weight_bytes"] = sum(sizes[len(placement):end])
            placement.extend([device] * (end - len(placement)))
        self.net = weights.materialize(net, folder, mapping, placement)
        self.audit = weights.audit(net) if awq else {}
        for card, device in zip(self.guard.cards, self.devices):
            torch.cuda.synchronize(device)
            card["allocated_bytes"] = torch.cuda.memory_allocated(device)
        self.facts = dict(id=spec["id"], folder=str(folder), kind=spec["kind"],
                          model_class=type(net).__name__, layers=len(sizes), eos=self.eos,
                          dtype=str(net.dtype), devices=devices, layer_ends=self.ends,
                          cards=self.guard.cards, audit=self.audit, tensors=len(mapping),
                          projections=sum(k.endswith(".qweight") for k in mapping),
                          torch=torch.__version__, transformers=transformers.__version__,
                          cuda=torch.version.cuda, awq_library=lib,
                          dequantize_at=weights.DEQUANTIZE_AT if awq else None,
                          load_s=time.perf_counter() - start)
        self.fixed = self.lease = None
        self.graphs = {}
        self.facts.update(graph_width=self.WIDTH if self.graphed else 0, cache=self.CACHE if self.graphed else None)

    @property
    def graphed(self):
        return len(self.devices) == 1 and os.getenv("SD_GRAPH", "1") != "0"

    def info(self):
        return self.facts

    def _forward(self, ids, cache, keep):
        import torch
        from transformers import DynamicCache

        _validate(ids, keep)
        if cache is None:
            cache = DynamicCache()
        x = torch.tensor([ids], device=self.devices[0])
        if len(self.devices) == 1:
            with torch.cuda.device(x.device):
                out = self.net(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=keep)
            return out.logits[0], out.past_key_values

        body = self.net.model
        past = cache.get_seq_length()
        cols = torch.arange(past, past + len(ids), device=x.device)
        h = body.embed_tokens(x)
        rope = body.rotary_emb(h, cols[None])
        # SDPA's implicit triangle is top-left aligned. With a prefix the
        # query rows instead correspond to the final positions in the KV cache.
        mask = None
        if past and len(ids) > 1:
            keys = torch.arange(past + len(ids), device=x.device)
            mask = keys[None, None, None, :] <= cols[None, None, :, None]
        start = 0
        for device, end in zip(self.devices, self.ends):
            with torch.cuda.device(device):
                if start:
                    h = h.to(device, non_blocking=True)
                    cols = cols.to(device, non_blocking=True)
                    rope = tuple(t.to(device, non_blocking=True) for t in rope)
                    if mask is not None:
                        mask = mask.to(device, non_blocking=True)
                pos = cols[None]
                for i in range(start, end):
                    h = body.layers[i](h, attention_mask=mask, position_ids=pos,
                                       past_key_value=cache, use_cache=True, cache_position=cols,
                                       position_embeddings=rope)[0]
            start = end
        return self.net.lm_head(body.norm(h[:, -keep:]))[0], cache

    def _pass(self, x, keep, feats):
        """x: token IDs and their positions. All work stays on the GPU, so that it can be recorded."""
        import torch
        ids, cols = x[:1], x[1]
        mask = (self.keys <= cols[:, None])[None, None]
        z = self.net(input_ids=ids, past_key_values=self.fixed, use_cache=True, cache_position=cols,
                     position_ids=cols[None], attention_mask=mask, logits_to_keep=keep).logits[0]
        if not feats:
            return z.argmax(-1)
        f = z[-1].float()
        top = f.topk(2).values
        lp = f.log_softmax(-1)
        return torch.stack((f.argmax().double(), (top[0] - top[1]).double(), -(lp.exp() * lp).sum().double()))

    def _fixed_step(self, ids, cache, keep, feats):
        import torch
        _validate(ids, keep)
        if cache is None:
            self.lease = object()
            cache = _Lease(self.lease)
        elif cache.key is not self.lease:
            raise RuntimeError("This cache ended when the runner started another sequence")
        n, past = len(ids), cache.n
        if past + n > self.CACHE:
            raise ValueError(f"{past + n} tokens do not fit the cache of {self.CACHE}; set SD_CACHE")
        device = self.devices[0]
        with torch.cuda.device(device), torch.no_grad():
            if self.fixed is None:
                from transformers import StaticCache
                self.fixed = StaticCache(config=self.net.config, max_batch_size=1, max_cache_len=self.CACHE,
                                         device=device, dtype=self.net.dtype)
                self.keys = torch.arange(self.CACHE, device=device)
                self.pool, self.stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream(device)
            x = torch.tensor([ids, range(past, past + n)])
            if (n, feats) in self.graphs:
                graph, held, out = self.graphs[n, feats]
                held.copy_(x)
                graph.replay()
                values = out.tolist()
            else:
                record = n <= self.WIDTH
                rows = 1 if feats else n if record else keep
                x = x.to(device)
                values = self._pass(x, rows, feats).tolist()
                if record:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                        out = self._pass(x, rows, feats)
                    # Graphs share memory: read out before the next replay.
                    self.graphs[n, feats] = graph, x, out
        cache.n = past + n
        if feats:
            values[0] = int(values[0])
            return values, cache
        return values[-keep:], cache

    def warm(self, draft=True, check=True):
        """Record all graphs now instead of during a timed run. Ends the current sequence."""
        if not self.graphed:
            return
        cache = self.step([0])[1]
        for n in range(1, self.WIDTH + 1):
            for feats in [True] * draft + [False] * check:
                cache.crop(1)
                self.step([0] * n, cache, 1, feats)

    def step(self, ids, cache=None, keep=1, feats=False):
        import torch
        if self.graphed:
            return self._fixed_step(ids, cache, keep, feats)
        with torch.inference_mode():
            z, cache = self._forward(ids, cache, keep)
            if not feats:
                return z.argmax(-1).tolist(), cache
            f = z[-1].float()
            top = f.topk(2).values
            lp = f.log_softmax(-1)
            values = torch.stack((f.argmax().double(), (top[0] - top[1]).double(),
                                  -(lp.exp() * lp).sum().double())).tolist()
            values[0] = int(values[0])
            return values, cache

    def scan(self, ids, keep):
        """[token, margin, entropy] after each of the last keep prefixes of ids, in one pass, and the cache."""
        import torch
        with torch.inference_mode():
            z, cache = self._forward(ids, None, keep)
            rows = []
            for f in z.split(64):
                f = f.float()
                top = f.topk(2, -1).values
                lp = f.log_softmax(-1)
                rows += torch.stack((f.argmax(-1).double(), (top[:, 0] - top[:, 1]).double(),
                                     -(lp.exp() * lp).sum(-1).double()), -1).tolist()
            return [[int(t), m, e] for t, m, e in rows], cache

    def check(self, ids, out):
        import torch
        if not out:
            return []
        with torch.inference_mode():
            z, _ = self._forward(ids + out[:-1], None, len(out))
            emitted = torch.tensor(out, device=z.device)
            top = z.argmax(-1)
            bad = (top != emitted).nonzero().flatten()
            gaps = z[bad, top[bad]] - z[bad, emitted[bad]]
            return [(i, round(g, 4)) for i, g in zip(bad.tolist(), gaps.tolist())]
