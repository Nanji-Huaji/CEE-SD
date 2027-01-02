"""Measure core.Node step latency in ms on the first visible CUDA device.

On DGX Spark or Jetson Orin use Python 3.10+, CUDA torch for the board
(JetPack torch on Orin), transformers 4.53.2 and safetensors. Use local
weights and tokenizer. BF16 needs no extension. For AWQ on aarch64 set
SD_AWQ_LIB to a native build with the vLLM awq_gemm and awq_dequantize ops.

python steptime.py --folder /path/to/model --kind bf16 --what draft \
    --device-name Spark --out spark.json

On Orin use --device-name Orin and --out orin.json. Keep the power mode
fixed and record the active profile/power limit (Orin nvpmodel mode and
whether jetson_clocks is enabled, Spark power profile) with each run.
If unavailable to the probes, include these details in --device-name.
"""
import argparse
from bisect import bisect_left
import json
from pathlib import Path
import random
from statistics import linear_regression, median, quantiles
import subprocess
from time import perf_counter

CONTEXTS = (150, 300, 450)
TEXT = ("The first train leaves the station at sunrise. It follows the river "
        "through a narrow valley before turning east towards the coast. "
        "How far can it travel in two hours at a speed of sixty miles per hour? ")


def load(path):
    """Return ms at a given width. Extend the last point using the last five points' trend."""
    rows = json.loads(Path(path).read_text())["rows"]
    x = sorted(map(int, rows))
    y = [rows[str(w)]["median"] for w in x]
    if x[0] != 1:
        raise ValueError("Missing width 1")
    slope = linear_regression(x[-5:], y[-5:]).slope if len(x) > 1 else 0

    def f(width):
        i = bisect_left(x, width)
        if i == 0:
            return y[0]
        if i == len(x):
            return max(y[0], y[-1] + slope * (width - x[-1]))
        fraction = (width - x[i - 1]) / (x[i] - x[i - 1])
        return max(y[0], y[i - 1] + fraction * (y[i] - y[i - 1]))

    f.max_width = x[-1]
    return f


def tokens(folder):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    return tokenizer.encode(TEXT * 20, add_special_tokens=False)


def measure(runner, ids, what, repeats=None):
    """Shuffle complete passes so each half has identical width/context counts."""
    draft = what == "draft"
    widths = range(1, 19 if draft else 25)
    if len(ids) < max(CONTEXTS) + max(widths):
        raise ValueError("Too few tokens for the longest context and step")
    if getattr(runner, "graphed", False):                                      # one fixed cache; the contexts are prefixes of one text
        whole = runner.step(ids[:max(CONTEXTS)])[1]
        caches = {c: whole.prefix(c) for c in CONTEXTS}
    else:
        caches = {c: runner.step(ids[:c])[1] for c in CONTEXTS}
    pairs = [(w, c) for w in widths for c in CONTEXTS]
    samples = {key: [] for key in pairs}
    rng = random.Random(42)

    def sweep(record):
        rng.shuffle(pairs)
        for w, c in pairs:
            cache = caches[c]
            cache.crop(c)
            chunk = ids[c:c + w]
            keep = 1 if draft else w
            start = perf_counter()
            _, cache = runner.step(chunk, cache, keep, draft)
            ms = (perf_counter() - start) * 1000
            caches[c] = cache
            if record:
                samples[w, c].append(ms)

    sweep(False)                                                               # also records the graphs
    start = perf_counter()
    sweep(False)
    if repeats is None:
        # Aim for 48 s of samples, with at least 30 calls per width on slow boards.
        repeats = max(10, 2 * round(24 / (perf_counter() - start)))
    for _ in range(repeats):
        sweep(True)

    rows = {}
    first, second = [], []
    for w in widths:
        by_context = {str(c): median(samples[w, c]) for c in CONTEXTS}
        values = [v for c in CONTEXTS for v in samples[w, c]]
        deciles = quantiles(values, n=10, method="inclusive")
        rows[str(w)] = dict(median=median(values), p10=deciles[0], p90=deciles[-1],
                            n=len(values), by_context=by_context)
        for c in CONTEXTS:
            first.extend(samples[w, c][:repeats // 2])
            second.extend(samples[w, c][repeats // 2:])
    a, b = median(first), median(second)
    return rows, dict(first_ms=a, second_ms=b, pct=100 * (b / a - 1))


def hardware():
    facts = {}
    try:
        facts["nv_tegra_release"] = Path("/etc/nv_tegra_release").read_text().strip()
    except OSError:
        pass
    for key, cmd in (
        ("nvpmodel", ["nvpmodel", "-q"]),
        ("clocks", ["nvidia-smi", "--query-gpu=uuid,clocks.sm,clocks.mem,power.limit",
                    "--format=csv"]),
    ):
        try:
            facts[key] = subprocess.check_output(cmd, text=True, errors="replace",
                                                 stderr=subprocess.DEVNULL, timeout=4).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return facts


def main():
    from model import Runner
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--kind", choices=("awq", "bf16"), required=True)
    parser.add_argument("--what", choices=("draft", "check", "verify"), required=True)
    parser.add_argument("--device-name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folder = args.folder.expanduser().resolve()
    ids = tokens(folder)
    runner = Runner(dict(id=folder.name, folder=folder, kind=args.kind, devices=[0]))
    rows, drift = measure(runner, ids, args.what)
    runner.guard.check()
    info = dict(runner.info(), **hardware())
    result = dict(device=args.device_name, model=folder.name, what=args.what,
                  info=info, rows=rows, drift=drift)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Median {drift['first_ms']:.3f} -> {drift['second_ms']:.3f} ms "
          f"({drift['pct']:+.2f}% drift)")


if __name__ == "__main__":
    main()
