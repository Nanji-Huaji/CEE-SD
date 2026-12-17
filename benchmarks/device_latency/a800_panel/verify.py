"""Strict CPU-only reconstruction, independent target holdout test and price export."""

import argparse
import csv
import io
import json
import math
import re
from pathlib import Path
from statistics import fmean, median

from plan import (
    BUCKETS,
    CAPS,
    FAMILIES,
    HERE,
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


def validate_clock(pair):
    ns, ms = pair
    require(
        type(ns) is int
        and 0 < ns < 120_000_000_000
        and type(ms) in (int, float)
        and math.isfinite(ms)
        and 0 < ms < 120000,
        "invalid timer",
    )
    return ns / 1e6, ms


def validate_sample(sample, shape):
    cap, kv, q, k = shape
    wall, stream, after, observed = sample
    require(type(after) is int and after == kv + q, "logical KV advance")
    # Positive witness = captured graph width; negative = eager model-logit width.
    require(
        type(observed) is int and observed == (k if kv and cap else -q),
        ("wrong dispatch", shape),
    )
    return validate_clock((wall, stream))


def records(family, cap, label, spec, data):
    if label.startswith("grid-"):
        require(len(spec) == len(data), "incomplete calibration block")
        for shape, row in zip(spec, data, strict=True):
            warm, n = repeats(shape)
            require(
                row["shape"] == list(shape)
                and len(row["samples"]) == warm + n
                and row["warm"] == warm,
                "wrong grid or repetitions",
            )
            measured = [validate_sample(s, shape) for s in row["samples"]][warm:]
            walls, streams = zip(*measured, strict=True)
            _, kv, q, k = shape
            yield dict(
                family=family,
                cap=cap,
                kv=kv,
                q=q,
                K=k,
                wall_ms=fmean(walls),
                stream_ms=fmean(streams),
                median_ms=median(walls),
                n=n,
            )
    else:
        name, request, seq = spec
        require(
            data["name"] == name
            and data["request"] == request
            and data["shapes"] == seq
            and len(data["runs"]) == REPLAYS,
            "holdout identity",
        )
        for rep, run in enumerate(data["runs"]):
            require(len(run) == len(seq), "short holdout")
            for step, (s, entry) in enumerate(zip(seq, run, strict=True)):
                require(len(entry) == 2, "trial clocks")
                sample, control = entry
                require(
                    type(control) is int and 0 <= control < 120_000_000_000,
                    "invalid reset/rollback",
                )
                wall, stream = validate_sample(sample, s)
                _, kv, q, k = s
                yield dict(
                    family=family,
                    name=name,
                    request=request,
                    repeat=rep,
                    step=step,
                    cap=cap,
                    kv=kv,
                    q=q,
                    K=k,
                    wall_ms=wall,
                    stream_ms=stream,
                    control_ns=control,
                )


def identity(meta, seal):
    require(
        meta["version"] == 1
        and meta["package"] == seal
        and meta["sku"] == SKU
        and re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", meta["uuid"]),
        "run identity",
    )
    require(
        meta["precision"] == "bf16"
        and meta["attention"] == "sdpa"
        and meta["device_cc"] == [8, 0]
        and meta["batch"] == 1
        and meta["hidden"] is False
        and meta["temperature"] == 0,
        "mode",
    )
    require(
        meta["transformers"].startswith("4.57.")
        and all(meta[i] for i in ("torch", "cuda", "python", "driver", "safetensors")),
        "environment",
    )
    require(meta["models"] == checksum(HERE / "models.json"), "model manifest")
    return digest(encoded(meta))


def payload_id(run, family, cap, job):
    return dict(run=run, family=family, cap=cap, job=job)


def validate_probe(cap, probe):
    require(
        probe["cache"] == ("StaticCache" if cap else "DynamicCache")
        and probe["captures"] == (len(BUCKETS) if cap else 0),
        "smoke cache",
    )
    require(
        probe["capacity"] == cap and probe["graphs"] == (list(BUCKETS) if cap else []),
        "smoke ladder",
    )
    for s, v in zip(smoke_shapes(cap), probe["witness"], strict=True):
        validate_sample(v, s)
    validate_clock(probe["first"])
    require(probe["suffix_challenge"] is True, "stale replay or inconsistent rollback")


def smoke_shapes(cap):
    return [
        (cap, 0, 21, 21),
        (cap, 20, 1, 1),
        (cap, 19, 3, 4 if cap else 3),
        (cap, 21, 64, 64),
    ]


def unpack(path, run, family, cap, label, spec):
    blob = path.read_bytes()
    env = json.loads(blob)
    body = env["body"]
    require(
        encoded(env) == blob and digest(encoded(body)) == env["sha256"],
        "chunk checksum",
    )
    require(body["id"] == payload_id(run, family, cap, label), "misplaced block")
    require(
        0 < body["elapsed_s"] < 3600
        and 0 < body["temp_C"] < 85
        and body["peak_bytes"] > 0
        and len(body["utc"]) > 16,
        "telemetry",
    )
    validate_probe(cap, body["probe"])
    return list(records(family, cap, label, spec, body["data"]))


def save_or_match(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"existing output differs: {path}")
    else:
        publish(path, data)


def csv_bytes(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def analyze(rows, holdout, workloads):
    from pricing import PriceBook, evaluate

    book = PriceBook(rows)
    groups_report = evaluate(book, holdout)
    wanted = (
        {(g["family"], g["name"]) for g in workloads}
        | {(f, f"wide-{c}") for f in FAMILIES for c in CAPS}
        | {(f, "gamma8-synthetic") for f in FAMILIES}
    )
    require(
        {(g["family"], g["name"]) for g in groups_report} == wanted
        and len(groups_report) == len(wanted),
        "missing group",
    )
    coverage = []
    for g in workloads:
        total = exact = 0
        cost = 0.0
        for *shape, n in g["counts"]:
            key = g["family"], *shape
            cost += book.price(*key) * n
            total += n
            exact += n * book.exact(*key)
        coverage.append(
            dict(
                family=g["family"],
                name=g["name"],
                calls=total,
                exact_calls=exact,
                interpolated_calls=total - exact,
                predicted_forward_ms=cost,
            )
        )
    failed = [(g["family"], g["name"]) for g in groups_report if not g["passed"]]
    return dict(
        passed=not failed, failed=failed, holdout=groups_report, coverage=coverage
    )


def verify(root):
    seal = check_package()
    meta = json.loads((root / "run.json").read_bytes())
    run = identity(meta, seal)
    w = groups()
    blocks = {}
    table = []
    holdout = []
    for f in FAMILIES:
        for cap in CAPS:
            for label, spec in jobs(f, cap, w):
                rel = f"{f}/{cap}/{label}.json"
                p = root / rel
                require(p.is_file() and not p.is_symlink(), f"missing: {rel}")
                values = unpack(p, run, f, cap, label, spec)
                (table if label.startswith("grid-") else holdout).extend(values)
                blocks[rel] = checksum(p)
    require(
        {
            p.relative_to(root).as_posix()
            for f in FAMILIES
            for p in (root / f).rglob("*.json")
        }
        == set(blocks),
        "unexpected block",
    )
    require(
        (root / "COMPLETE.json").read_bytes() == encoded(dict(run=run, blocks=blocks)),
        "final checksum list",
    )
    report = analyze(table, holdout, w)
    report.update(
        run=run,
        package=seal,
        grid=len(table),
        trials=len(holdout),
        gate="each group: absolute relative error of total synchronized forward ms <= 0.05",
    )
    price = csv_bytes(table)
    trials = csv_bytes(holdout)
    report.update(price_sha256=digest(price), trials_sha256=digest(trials))
    save_or_match(root / "validation.json", encoded(report))
    save_or_match(root / "trials.csv", trials)
    if not report["passed"]:
        raise ValueError(f"Failed 5% gate; no price release: {report['failed']}")
    save_or_match(root / "prices.csv", price)
    print(
        "Verified",
        len(table),
        "prices,",
        len(holdout),
        "independent forwards;",
        len(report["holdout"]),
        "groups passed",
    )
    from pricing import PriceBook

    return PriceBook(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    verify(ap.parse_args().output)
