"""Frozen measurement design. Standard library only; no GPU or data discovery."""

import gzip
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = ("qwen15", "llama", "qwen3")
CAPS = (0, 768, 1024, 512, *range(1280, 4097, 256))
BUCKETS = (1, 4, 8, 16, 24, 32, 40, 48, 64)
LIMIT = 4096
SKU = "NVIDIA A800-SXM4-80GB"
REPLAYS = 3


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def encoded(value):
    return (
        json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def publish(path, data):
    """Durable, no replacement. After interruption only an unreferenced temp can remain."""
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = path.parent.resolve(strict=True)
    with tempfile.NamedTemporaryFile(
        dir=parent, prefix=".pending-", delete=False
    ) as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    tmp = Path(out.name)
    require(
        tmp.resolve(strict=True) == tmp
        and tmp.parent == parent
        and tmp.name.startswith(".pending-"),
        "unexpected temporary path",
    )
    os.link(tmp, path, follow_symlinks=False)
    tmp.unlink()
    fd = os.open(parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_package():
    seal = HERE / "SHA256SUMS"
    require(
        seal.is_file(),
        "Use the sealed release, not the working tree, for real measurements",
    )
    manifest = {}
    for line in seal.read_text().splitlines():
        h, n = line.split("  ", 1)
        p = HERE / n
        require(
            n not in manifest
            and p.resolve(strict=True).is_relative_to(HERE)
            and checksum(p) == h,
            n,
        )
        manifest[n] = h
    require(
        {
            "plan.py",
            "collector.py",
            "verify.py",
            "pricing.py",
            "models.json",
            "workloads.json.gz",
            "src/model_gpu.py",
            "src/graph_decode.py",
        }
        <= manifest.keys(),
        "incomplete runtime",
    )
    require(
        {p.relative_to(HERE).as_posix() for p in HERE.rglob("*.py")}
        == {k for k in manifest if k.endswith(".py")},
        "unexpected Python source",
    )
    return checksum(seal)


def physical(cap, kv, q):
    return next(k for k in BUCKETS if k >= q) if cap and kv else q


def check_shape(shape):
    cap, kv, q, k = shape
    require(
        all(type(v) is int for v in shape)
        and cap in CAPS
        and 0 <= kv < LIMIT
        and 1 <= q <= (64 if kv else LIMIT)
        and k == physical(cap, kv, q)
        and kv + k <= (cap or LIMIT)
        and not (cap and not kv and q == cap),
        f"invalid forward: {shape}",
    )


def positions(cap):
    if not cap:
        return (
            1,
            8,
            32,
            64,
            96,
            *range(128, 1025, 64),
            1280,
            1536,
            1792,
            2048,
            2560,
            3072,
            3584,
            3968,
            4032,
        )
    if cap in (512, 768, 1024, 1280):
        return (1, *range(128, cap - 63, 128), cap - 64)
    return (1, cap // 4, cap // 2, cap - 64)


def grid(cap):
    """All valid q=1..64, including the final legal position for every physical width."""
    require(cap in CAPS, cap)
    if cap:
        pre = {1, 32, 128, cap // 2, cap - 64, cap - 1, *range(256, cap, 256)}
        if cap <= 1280:
            pre.update(range(64, cap, 64))
    else:
        pre = {
            1,
            8,
            16,
            *range(32, 1025, 32),
            *range(1152, 2049, 128),
            *range(2304, 4097, 256),
        }
    yield from ((cap, 0, n, n) for n in sorted(pre))
    # Full-resolution hot path (SpecEdge gamma=3); do not depend on particular prompt IDs.
    points = set() if cap else {(0, kv, 4, 4) for kv in range(1, 769)}
    for q in range(1, 65):
        k = physical(cap, 1, q)
        for kv in (*positions(cap), (cap or LIMIT) - k):
            points.add((cap, kv, q, k))
    rng = random.Random(1234 + cap)
    yield from sorted(sorted(points), key=lambda x: (x[1], rng.random()))


def repeats(shape):
    if not shape[1]:
        return 1, 3
    return (2, 7) if shape[2] <= 10 and shape[0] in (0, 768) else (1, 5)


def groups():
    workloads = json.loads(gzip.decompress((HERE / "workloads.json.gz").read_bytes()))[
        "groups"
    ]
    labels = set()
    for group in workloads:
        family, name = group["family"], group["name"]
        require(
            family in FAMILIES
            and (family, name) not in labels
            and group["counts"]
            and group["requests"],
            name,
        )
        labels.add((family, name))
        for *s, n in group["counts"]:
            check_shape(s)
            require(type(n) is int and n > 0, "frequency")
        for request in group["requests"]:
            require(request and len(request) > 1, name)
            prev = 0
            for i, s in enumerate(request):
                check_shape(s)
                cap, kv, q, k = s
                require(
                    cap == request[0][0]
                    and ((i == 0 and kv == 0) or (i > 0 and 0 < kv <= prev)),
                    (name, i, prev, s),
                )
                prev = kv + q
    return workloads


def extension(cap):
    """Independent, unpriced synthetic holdout: fill, rollback, padded and wide checks."""
    top = cap or LIMIT
    for prefix in (top // 3 + 5, top - 169):
        req = [[cap, 0, prefix, prefix]]
        offset = prefix - 2
        for q in (1, 3, 9, 16, 33, 64, 7, 2, 4):
            req.append([cap, offset, q, physical(cap, offset, q)])
            offset += max(1, q - 2)
        for s in req:
            check_shape(s)
        yield req


def gamma8_boundaries():
    # DSSD-L: a rejected first candidate, last rejected, fully accepted, or mixed.
    for accepted in ((0,) * 12, (7,) * 12, (8,) * 12, tuple(range(9))):
        base = 353
        req = [[0, 0, base + 8, base + 8]]
        for kept in accepted:
            kv = base + kept
            req.append([0, kv, 9, 9])
            base = kv + 1
        yield req


def jobs(family, cap, workloads):
    # A block is the smallest restartable unit, not a new model load or capture.
    points = list(grid(cap))
    for start in range(0, len(points), 96):
        yield f"grid-{start // 96:03}", points[start : start + 96]
    requests = [
        (g["name"], i, seq)
        for g in workloads
        if g["family"] == family
        for i, seq in enumerate(g["requests"])
        if seq[0][0] == cap
    ]
    requests.extend((f"wide-{cap}", i, seq) for i, seq in enumerate(extension(cap)))
    if not cap:
        requests.extend(
            ("gamma8-synthetic", i, seq) for i, seq in enumerate(gamma8_boundaries())
        )
    for idx, (name, i, seq) in enumerate(requests):
        yield f"validation-{idx:03}", (name, i, seq)


def describe():
    w = groups()
    points = [s for cap in CAPS for s in grid(cap)]
    for s in points:
        check_shape(s)
    require(len(points) == len(set(points)), "duplicate grid")
    trials = sum(len(seq) for group in w for seq in group["requests"])
    extra = (
        sum(len(seq) for cap in CAPS for seq in extension(cap))
        + sum(map(len, gamma8_boundaries()))
    ) * len(FAMILIES)
    return dict(
        families=list(FAMILIES),
        capacities=list(CAPS),
        shapes_per_model=len(points),
        warmups=3 * sum(repeats(s)[0] for s in points),
        timed=3 * sum(repeats(s)[1] for s in points),
        workload_groups=len(w),
        known_calls=sum(v[-1] for g in w for v in g["counts"]),
        held_requests=sum(len(g["requests"]) for g in w),
        held_forwards=trials * REPLAYS,
        synthetic_checks=extra * REPLAYS,
    )


if __name__ == "__main__":
    print(json.dumps(describe(), indent=2))
