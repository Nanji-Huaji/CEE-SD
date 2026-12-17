"""Single-card, local-files-only A800 forward profiler. No default launch or downloads."""

import argparse
import csv
import datetime as dt
import fcntl
import gc
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from plan import (
    BUCKETS,
    CAPS,
    FAMILIES,
    HERE,
    LIMIT,
    REPLAYS,
    SKU,
    check_package,
    checksum,
    digest,
    encoded,
    groups,
    jobs,
    publish,
    repeats,
    require,
)
from verify import (
    identity,
    payload_id,
    records,
    save_or_match,
    smoke_shapes,
    unpack,
    validate_probe,
    validate_sample,
    verify,
)


def smi(uuid, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-" + query, "--format=csv,noheader,nounits"],
        timeout=15,
        text=True,
    ).strip()


def check_gpu(uuid, *, idle):
    require(
        re.fullmatch(r"GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", uuid),
        "specify full, verified GPU UUID",
    )
    state = smi(
        uuid,
        "gpu=uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu,driver_version",
    )
    actual, model, mem, used, util, temp, driver = next(
        csv.reader([state], skipinitialspace=True)
    )
    require(
        (actual, model) == (uuid, SKU) and int(mem) >= 80000 and 0 < int(temp) < 85,
        ("device or temperature", state),
    )
    active = {int(s) for s in smi(uuid, "compute-apps=pid").splitlines()}
    if idle:
        require(
            not active and int(used) < 1024 and int(util) < 5,
            ("not idle", state, active),
        )
    else:
        require(
            not active.difference({os.getpid()}), ("unexpected compute process", active)
        )
    return int(temp), driver


def verify_weights(model_dir, pins):
    files = pins["sha256"]
    require(
        {p.name for p in model_dir.glob("*.safetensors")}
        == {n for n in files if n.endswith(".safetensors")},
        "unexpected weights",
    )
    require(not (model_dir / "adapter_config.json").exists(), "adapter not allowed")
    for name, h in files.items():
        require(Path(name).name == name and checksum(model_dir / name) == h, name)
    shards = json.loads((model_dir / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    require(
        set(shards.values()) == {n for n in files if n.endswith(".safetensors")},
        "weight index",
    )
    return set(shards)


def load_model(family, model_dir, pins):
    import torch
    from transformers import AutoModelForCausalLM

    names = verify_weights(model_dir, pins)
    model, info = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_hidden_states=False,
        device_map={"": "cuda:0"},
        output_loading_info=True,
    )
    # Legacy Llama-2 exports include one non-persistent RoPE buffer per layer.
    # 4.57 reconstructs these buffers; no missing parameter is permitted.
    buffers = (
        {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(40)}
        if family == "llama"
        else set()
    )
    require(
        not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs"))
        and set(info.get("unexpected_keys", ())) <= buffers,
        str(info)[:512],
    )
    require(buffers <= names, "incorrect legacy RoPE layout")
    names = names - buffers
    require(
        type(model).__name__ == pins["arch"]
        and model.config._attn_implementation == "sdpa"
        and not model.config.output_hidden_states
        and model.config.max_position_embeddings >= LIMIT,
        family,
    )
    live = dict(model.named_parameters(remove_duplicate=False))
    require(
        set(live) == names
        and all(
            x.dtype == torch.bfloat16 and x.device == torch.device("cuda:0")
            for x in live.values()
        ),
        "resident parameters",
    )
    print(
        "verified",
        family,
        len(live),
        "parameters by name, dtype and device; file SHA-256 OK",
        flush=True,
    )
    return model.eval()


class Clock:
    def __init__(self, torch):
        self.torch = torch
        self.a, self.b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.a.record()
        self.b.record()
        torch.cuda.synchronize()

    def call(self, method, *args):
        self.torch.cuda.synchronize()
        start = time.perf_counter_ns()
        self.a.record()
        result = method(*args)
        self.b.record()
        self.torch.cuda.synchronize()
        return result, [time.perf_counter_ns() - start, self.a.elapsed_time(self.b)]


class GraphWitness:
    def __init__(self, graph, width, seen):
        self.graph = graph
        self.width = width
        self.seen = seen

    def replay(self):
        self.graph.replay()
        self.seen.append(self.width)


class Probe:
    """Measure production forward_context. Prefix restoration is outside this clock."""

    def __init__(self, model, cap, clock, cache_class):
        import torch

        self.clock = clock
        self.model = model
        self.cap = cap
        self.seen = []
        self.cache = cache_class(
            model,
            temperature=0,
            top_k=0,
            top_p=0,
            max_length=cap or LIMIT,
            use_cuda_graph=bool(cap),
            verify_graph_sizes=BUCKETS[1:] if cap else (),
        )
        self.device = self.cache.device
        self.seq = self.tokens(1234)
        _, first = clock.call(self.cache.forward_context, self.seq[:, :17])
        runner = self.cache._graph_runner
        if cap:
            require(
                runner.capture_post
                and runner.max_len == cap
                and set(runner.verify_graphs) == set(BUCKETS[1:]),
                "CUDA Graph setup",
            )
            for width, g in [(1, runner.graph), *runner.verify_graphs.items()]:
                require(isinstance(g, torch.cuda.CUDAGraph), "not a CUDA graph")
                wrap = GraphWitness(g, width, self.seen)
                if width == 1:
                    runner.graph = wrap
                else:
                    runner.verify_graphs[width] = wrap
        else:
            require(runner is None, "unexpected graph")
        self.proof = dict(
            cache=type(self.cache._past_key_values).__name__,
            capacity=cap,
            first=first,
            captures=runner.capture_count if runner else 0,
            graphs=[1, *sorted(runner.verify_graphs)] if runner else [],
        )
        # Hook installed *after* capture: no model hook should fire on replay.
        seen = self.seen

        def witness(module, args, out):
            seen.append(-int(out.logits.shape[1]))

        self.hook = model.register_forward_hook(witness)

    def tokens(self, seed):
        import torch

        gen = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randint(
            1,
            self.cache.embedding_vocab_size,
            (1, LIMIT),
            generator=gen,
            dtype=torch.long,
        ).to(self.device)

    def prime(self):
        seq = smoke_shapes(self.cap)
        self.proof["witness"] = [self.measure(shape)[0] for shape in seq]
        # Challenge replay buffers with a second suffix, then restore the first.
        # This catches a stale or empty graph even when replay() itself ran.
        import torch

        shape = seq[-1]
        a = self.cache.logits_history[:, -1].clone()
        original = self.seq
        self.seq = original.clone()
        self.seq[:, 21:85] = self.tokens(5678)[:, 21:85]
        self.measure(shape)
        b = self.cache.logits_history[:, -1].clone()
        self.seq = original
        self.measure(shape)
        again = self.cache.logits_history[:, -1]
        self.proof["suffix_challenge"] = not torch.equal(a, b) and torch.allclose(
            a, again, rtol=0.01, atol=0.02
        )
        validate_probe(self.cap, self.proof)
        return self.proof

    def measure(self, shape, *, trial=False):
        import torch

        cap, kv, q, k = shape
        c = self.cache
        require(cap == self.cap, "cache changed")
        if trial:
            self.clock.torch.cuda.synchronize()
        start = time.perf_counter_ns()
        if not kv:
            c.reset_for_new_sample()
        elif c.current_length < kv:
            require(not trial, "gap in validation sequence")
            c.reset_for_new_sample()
            c.forward_context(self.seq[:, :kv])
        else:
            c.rollback(kv)
        if trial:
            self.clock.torch.cuda.synchronize()
        control = time.perf_counter_ns() - start
        require(c.current_length == c._current_seq_len == kv, "prefix restoration")
        self.seen.clear()
        value, pair = self.clock.call(c.forward_context, self.seq[:, : kv + q])
        require(
            len(self.seen) == 1
            and c.current_length == c._current_seq_len
            and c.current_length == c.logits_history.shape[1],
            "dispatch or history length",
        )
        sample = [*pair, c.current_length, self.seen[0]]
        validate_sample(sample, shape)
        last = c.logits_history[:, -1, :]
        require(
            tuple(value.shape) == (1, c.vocab_size)
            and torch.isfinite(last).all().item()
            and value.argmax().item() == last.argmax().item()
            and value.sum().item() == 1
            and value.count_nonzero().item() == 1,
            "invalid greedy logits",
        )
        return sample, control

    def block(self, label, spec, tick):
        if label.startswith("grid-"):
            rows = []
            for shape in spec:
                tick()
                warm, n = repeats(shape)
                samples = [self.measure(shape)[0] for _ in range(warm + n)]
                rows.append(dict(shape=list(shape), warm=warm, samples=samples))
            return rows
        name, request, seq = spec
        seed = int(digest(encoded([name, request]))[:15], 16)
        self.seq = self.tokens(seed)
        runs = []
        for _ in range(REPLAYS):
            record = []
            for shape in seq:
                tick()
                record.append(list(self.measure(shape, trial=True)))
            runs.append(record)
        return dict(name=name, request=request, shapes=seq, runs=runs)

    def close(self):
        self.hook.remove()


def env(uuid, driver, seal):
    import safetensors
    import torch
    import transformers

    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name(0) == SKU
        and torch.cuda.is_bf16_supported(),
        "visible GPU",
    )
    meta = dict(
        version=1,
        package=seal,
        models=checksum(HERE / "models.json"),
        sku=SKU,
        uuid=uuid,
        driver=driver,
        python=platform.python_version(),
        torch=str(torch.__version__),
        accelerate=__import__("accelerate").__version__,
        cpu=platform.machine(),
        platform=platform.platform(),
        threads=torch.get_num_threads(),
        sdpa_backends=[
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(),
        ],
        cuda=torch.version.cuda,
        device_cc=list(torch.cuda.get_device_capability()),
        safetensors=safetensors.__version__,
        transformers=transformers.__version__,
        precision="bf16",
        batch=1,
        attention="sdpa",
        temperature=0,
        hidden=False,
    )
    identity(meta, seal)
    return meta


def run(args, seal):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES=args.uuid,
        TOKENIZERS_PARALLELISM="false",
    )
    require(
        not any(
            os.getenv(s)
            for s in (
                "CUDA_LAUNCH_BLOCKING",
                "DUODEC_DEBUG_NUMERICS",
                "TORCH_COMPILE_DEBUG",
            )
        ),
        "clear debug environment",
    )
    for _ in range(3):
        _, driver = check_gpu(args.uuid, idle=True)
    import torch

    from src.model_gpu import KVCacheModel

    require(
        Path(sys.modules["src.model_gpu"].__file__).resolve()
        == HERE / "src/model_gpu.py",
        "unexpected cache import",
    )
    meta = env(args.uuid, driver, seal)
    run_id = identity(meta, seal)
    root = args.output.resolve()
    require(not root.is_relative_to(HERE), "use a separate output directory")
    if args.action == "full":
        if not (root / "run.json").exists():
            require(not any(root.iterdir()), "new output must be empty")
        save_or_match(root / "run.json", encoded(meta))
    all_jobs = groups()
    pins = json.loads((HERE / "models.json").read_bytes())
    blocks = {}
    last_check = 0.0

    def tick():
        nonlocal last_check
        now = time.monotonic()
        if now >= last_check + 15:
            check_gpu(args.uuid, idle=False)
            last_check = now

    with torch.inference_mode():
        torch.manual_seed(1234)
        for family in FAMILIES:
            phase = {}
            for cap in CAPS:
                pending = []
                for label, spec in jobs(family, cap, all_jobs):
                    rel = f"{family}/{cap}/{label}.json"
                    path = root / rel
                    if path.exists() and args.action == "full":
                        unpack(path, run_id, family, cap, label, spec)
                        blocks[rel] = checksum(path)
                    else:
                        pending.append((label, spec, rel))
                if pending:
                    phase[cap] = pending
            if not phase:
                continue
            tick()
            model = load_model(family, getattr(args, family), pins[family])
            tick()
            for cap, pending in phase.items():
                if args.action == "smoke" and cap not in (0, 768, 4096):
                    continue
                torch.cuda.reset_peak_memory_stats()
                probe = Probe(model, cap, Clock(torch), KVCacheModel)
                try:
                    proof = probe.prime()
                    print("smoke", family, cap, proof, flush=True)
                    if args.action == "smoke":
                        n = cap - 1 if cap else LIMIT
                        probe.measure((cap, 0, n, n))
                        probe.measure((cap, n - 64, 64, 64))
                        continue
                    for label, spec, rel in pending:
                        start = time.monotonic()
                        data = probe.block(label, spec, tick)
                        temp, _ = check_gpu(args.uuid, idle=False)
                        body = dict(
                            id=payload_id(run_id, family, cap, label),
                            elapsed_s=time.monotonic() - start,
                            temp_C=temp,
                            utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                            peak_bytes=torch.cuda.max_memory_allocated(),
                            probe=proof,
                            data=data,
                        )
                        list(records(family, cap, label, spec, data))
                        path = root / rel
                        publish(
                            path, encoded(dict(body=body, sha256=digest(encoded(body))))
                        )
                        unpack(path, run_id, family, cap, label, spec)
                        blocks[rel] = checksum(path)
                        print(
                            "verified",
                            rel,
                            round(body["elapsed_s"], 1),
                            "s",
                            temp,
                            "C",
                            flush=True,
                        )
                finally:
                    probe.close()
                del probe
                gc.collect()
                torch.cuda.empty_cache()
            del model
            gc.collect()
            torch.cuda.empty_cache()
    if args.action == "full":
        save_or_match(root / "COMPLETE.json", encoded(dict(run=run_id, blocks=blocks)))
        verify(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("weights", "smoke", "full"))
    for f in FAMILIES:
        parser.add_argument("--" + f, required=True, type=Path)
    parser.add_argument("--uuid")
    parser.add_argument("--minutes", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    seal = check_package()
    if args.action == "weights":
        for f, pins in json.loads((HERE / "models.json").read_bytes()).items():
            print(
                f,
                len(verify_weights(getattr(args, f), pins)),
                "verified names from index",
                flush=True,
            )
        return
    require(
        args.uuid and args.output and args.minutes and 1 <= args.minutes <= 720,
        "explicit --uuid --minutes --output required",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    lock = os.open(args.output, os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(args.minutes * 60)
        run(args, seal)
    finally:
        signal.alarm(0)
        os.close(lock)


if __name__ == "__main__":
    main()
