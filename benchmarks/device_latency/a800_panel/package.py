"""Build a reproducible, offline runtime from the pinned workload/source version."""

import argparse
import io
import json
import zipfile
from pathlib import Path

from plan import FAMILIES, HERE, describe, digest, encoded, publish, require

ROOT = HERE.parents[2]
SOURCE = ROOT / "experiments/edge_device_model/specedge_20261213"
OUT = ROOT / "experiments/edge_device_model/a800_ready/a800-panel.zip"


def manifest():
    models = {}
    refs = json.loads((SOURCE / "runner/assets.json").read_bytes())
    for f in FAMILIES:
        row = refs[f]["target"]
        base = ROOT / row["directory"]
        config = (base / "config.json").read_bytes()
        require(digest(config) == row["sha256"]["config.json"], f)
        models[f] = dict(
            alias=row["alias"],
            arch=json.loads(config)["architectures"][0],
            sha256={
                n: h
                for n, h in row["sha256"].items()
                if n.endswith("safetensors")
                or n
                in (
                    "config.json",
                    "model.safetensors.index.json",
                    "generation_config.json",
                )
            },
        )
    return models


def build():
    files = {
        n: (HERE / n).read_bytes()
        for n in (
            "README.md",
            "collector.py",
            "plan.py",
            "pricing.py",
            "verify.py",
            "workloads.json.gz",
            "test_panel.py",
            "test_pricing.py",
        )
    }
    files["models.json"] = encoded(manifest())
    files["design.json"] = encoded(describe())
    src = json.loads((SOURCE / "raw/full-qwen15-L-he-a/config.json").read_bytes())[
        "sources"
    ]
    for mod in "__init__ model_gpu graph_decode acc_head_registry decoding_types mode_features model_zoo proposal_utils protocols rl_agent_registry sampling trace_io utils".split():
        name = f"src/{mod}.py"
        data = (ROOT / name).read_bytes()
        require(digest(data) == src[name], f"production source drift: {name}")
        files[name] = data
    for n, b in files.items():
        if n.endswith(".py"):
            compile(b, n, "exec")
    files["SHA256SUMS"] = "".join(
        f"{digest(data)}  {k}\n" for k, data in sorted(files.items())
    ).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, data in sorted(files.items()):
            info = zipfile.ZipInfo("a800-panel/" + k, date_time=(2026, 12, 14, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(buf) as z:
        require(
            z.testzip() is None
            and all(z.read("a800-panel/" + k) == data for k, data in files.items()),
            "archive",
        )
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build()
    if args.check or args.output.exists():
        require(
            args.output.read_bytes() == data, "archive differs, choose a new --output"
        )
    else:
        publish(args.output, data)
    print(args.output, len(data), digest(data))
