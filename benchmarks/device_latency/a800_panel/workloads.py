"""Export target-only shape frequencies and complete held-out requests, offline.

Run with Python 3.10+ (-B); --check verifies the published file without writing.
Sources: the newer SpecEdge Orin bundle and the historical GSM8K traces selected
by cloud/cloud_time.py:trace_path. No extrapolation from N8 to N80. Counts cover
all observed calls, including those in the three independently replayed requests.

The corrected Little DSSD runs record proposal widths and rejection flags, but
not the number accepted at each rejection. The next KV cannot be identified from
those messages. Do not substitute the earlier Middle DSSD, or invent KV paths.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = HERE.parent / "collections/2026-12-13/specedge-wan20-orin.zip"
ARCHIVE_SHA = "3ad6b258f1cfd9108551674e7a6da88cac690a96c7c38f971337cbda40bc86ea"
OUTPUT = HERE / "workloads.json.gz"
FAMILIES = ("qwen3", "llama", "qwen15")
TASKS = ("gsm8k", "he", "mt")
MODES = {
    "cee": "adaptive_tridecoding",
    "static": "tridecoding",
    "dsd": "dist_spec",
    "tk-slt": "tk_slt",
    "cuhlm": "uncertainty_decoding",
}
# Raw event files only. Cross-check the forward counters and captured buckets
# against the matching native results, never those of an uninstrumented run.
TRACE_SHA = {
    "llama": {
        "cee": "7d9b5ece54c5f824b6e193241feb9696aeffb6a7832f6b61d4d34a4925329675",
        "static": "c0374f041a17add9feeee8e5d6b31ab2cc6a2b2f91f1c115dbd4278e18c24579",
        "dsd": "e2af1829faadc1ee067a7eff44837b6b5279bcbcbb8aabb103685075a49c437f",
        "tk-slt": "a0bdd8ea5d1cc4c55a23c7bcc60a9ca3bfb05a2c49d78e129ca37ca1679a0da3",
        "cuhlm": "6d116ca301c05b01d191c9e6abffe41bd42062a8b09eefea73f613cf74db9df5",
    },
    "qwen15": {
        "cee": "b30b9508c5488f9caf059f0278756d56e0d99f431e8308d6a17a47067365aab5",
        "static": "c772b9a30ce1f81cfb344ac1e18ef437c86ed4b4873c446d1fa87aefdcf6c3a0",
        "dsd": "44355732b1936c074d323f827d8d786491e0d643fa7f2249277c5048d654530e",
        "tk-slt": "1e548b34f23d5781b856c00fc05e97373e3f4691e3f53955d481467d4f3cd959",
        "cuhlm": "5b4c66c8971ab42d6e8cb2325b8a8fb650d5faa2aa310f87a57cf292c2a00d4d",
    },
    "qwen3": {
        "cee": "d5d890324814df4933f6d6dfd21ced57dfda3f607eac2db4fa609e797f5ec882",
        "static": "30ccf9bd481d1fa7670571d4647df49a2372df67a06178f77c284ef1f9adc2dc",
        "dsd": "9dc7a0ae2c3e26ffa84d5c92945f2a6abf1f12d3637d5e42426407e4e2602f2a",
        "tk-slt": "44125b9dbe44143dc4f1b4e8dfc52348c481bb7da8ed32e435878e0b5abe21e5",
        "cuhlm": "abe727d7bf23e49f527fdc1454920f1111761f9a746521dd5903553c331c3f51",
    },
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def check_request(calls):
    need(len(calls) >= 2, "missing prefill or decode")
    end = 0
    for i, (cap, kv, q, k) in enumerate(calls):
        need(all(type(n) is int for n in (cap, kv, q, k)), "noninteger shape")
        need(cap == calls[0][0] >= 0 and 0 < q <= k, "capacity or width")
        need(kv == 0 if i == 0 else 0 < kv <= end, "KV reset or impossible growth")
        need(q == k or (cap and kv), "padded eager or prefill")
        need(cap == 0 or kv + k <= cap, "static capacity exceeded")
        end = (
            kv + q
        )  # Padding is never committed. Rollback before the next call is legal.


def group(family, name, traces, *, turns=1):
    counts = Counter()
    for calls in traces:
        check_request(calls)
        counts.update(calls)
    # Sort by actual target prefill width, not generated length or measured time.
    # Stable tie-break: request order. Distinct MT turns of the same question
    # must not occupy two slots. No request indices leave this process.
    order = sorted(range(len(traces)), key=lambda i: traces[i][0][2])
    picks = [order[0], order[len(order) // 2], order[-1]]
    need(len({i // turns for i in picks}) == 3, "dependent holdouts")
    return dict(
        family=family,
        name=name,
        counts=[[*shape, n] for shape, n in sorted(counts.items())],
        requests=[[list(shape) for shape in traces[i]] for i in picks],
    )


def spec_requests(rows, metadata, turns):
    need(len(metadata) == 80 * turns, "SpecEdge request count")
    traces = [[] for _ in metadata]
    next_pos = [int(r["prompt_len"]) for r in metadata]
    for i, r in enumerate(metadata):
        need(
            (int(r["request"]), int(r["ordinal"]), int(r["turn"]))
            == (i, i // turns, i % turns + 1),
            "SpecEdge request order",
        )
    for r in rows:
        i, number, base, proposed, kv, q, advanced = (
            int(r[k])
            for k in (
                "request",
                "round",
                "base",
                "proposed",
                "tkv",
                "target_q",
                "confirmed",
            )
        )
        need(
            0 <= i < len(traces) and number == len(traces[i]) + 1,
            "SpecEdge round order",
        )
        need(
            base == next_pos[i]
            and 0 <= proposed <= 3
            and 1 <= advanced <= proposed + 1,
            "SpecEdge progression",
        )
        need(
            kv == (0 if number == 1 else base - 1) and kv + q == base + proposed,
            "SpecEdge target forward",
        )
        # portable.cap, first_q and first_K describe the DRAFT. The native
        # worker checks the target has no graph runner; see bundle replay.py.
        traces[i].append((0, kv, q, q))
        next_pos[i] += advanced
    for i, r in enumerate(metadata):
        need(
            len(traces[i]) == int(r["rounds"])
            and next_pos[i] == int(r["prompt_len"]) + int(r["gen_len"]),
            "SpecEdge incomplete",
        )
    return traces


def csv_rows(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))


def spec_groups():
    blob = ARCHIVE.read_bytes()
    need(sha(blob) == ARCHIVE_SHA, "SpecEdge archive SHA256")
    with ZipFile(io.BytesIO(blob)) as z:
        pins = {
            name: digest
            for digest, name in (
                line.split("  ") for line in z.read("SHA256SUMS").decode().splitlines()
            )
        }
        need(set(pins) == set(z.namelist()) - {"SHA256SUMS"}, "archive manifest")
        for name, digest in pins.items():
            need(sha(z.read(name)) == digest, f"archive member {name}")
        cells = {r["cell"]: r for r in csv_rows(z.read("cells.csv"))}
        meta = defaultdict(list)
        for row in csv_rows(z.read("requests.csv")):
            meta[row["cell"]].append(row)
        need(len(cells) == 18 and cells.keys() == meta.keys(), "SpecEdge cells")
        for family in FAMILIES:
            for arm in ("L", "M"):
                for task in TASKS:
                    key = f"{family}-{arm}-{task}"
                    cell, turns = cells[key], 2 if task == "mt" else 1
                    rows = csv_rows(gzip.decompress(z.read(f"portable/{key}.csv.gz")))
                    traces = spec_requests(rows, meta[key], turns)
                    need(
                        len(traces) == int(cell["decodes"])
                        and sum(map(len, traces)) == int(cell["rounds"]),
                        key,
                    )
                    yield group(family, f"specedge-{arm}-{task}", traces, turns=turns)


def trace_path(family, method):
    root = ROOT / "experiments/edge_device_model"
    full = method in ("cee", "static")
    if family == "llama":
        folder = method + ("-trace-n80-r1" if full else "-trace-n8-b1")
        return (
            root
            / "a800_main/collected/cells"
            / folder
            / ("trace.jsonl" if full else "extra-trace.jsonl")
        )
    folder = f"{family}-{method}-trace-n{80 if full else 8}-v1"
    return root / "a800_qwen/collected/cells" / folder / "observe.jsonl"


def observed_shape(event, buckets):
    kv, q, k = (event[key] for key in ("kv_before", "input_width", "physical_width"))
    cap, mode = event["cache_capacity"], event["mode"]
    need(event["kv_after"] == kv + q, "wrong logical advance")
    need(event["op"] == ("decode" if kv else "prefill"), "wrong target operation")
    if not buckets:
        need(
            mode == "eager" and cap is None and event["graph_bucket"] is None,
            "unexpected dynamic dispatch",
        )
        cap = 0
    else:
        need(cap == 768, "unexpected target capacity")
        if kv:
            need(
                mode == "graph_verify" and k == event["graph_bucket"] and k in buckets,
                f"unsupported graph dispatch or fallback: {mode}",
            )
        else:
            need(
                mode == "eager_static_prefill" and event["graph_bucket"] is None,
                "unexpected static prefill",
            )
    return cap, kv, q, k


def historical_group(family, method):
    path = trace_path(family, method)
    mode = MODES[method]
    complete = json.loads((path.parent / "complete.json").read_bytes())
    metrics = json.loads((path.parent / f"{mode}_gsm8k_metrics.json").read_bytes())
    buckets = complete["captured_verify_sizes"]["target"]
    n = 80 if method in ("cee", "static") else 8
    need(complete["rows"] == n and bool(buckets) == (n == 80), "historical regime")
    traces = [[] for _ in range(n)]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            # Avoid materializing unrelated payloads from large private traces.
            if b'"target"' not in line or b'"forward"' not in line:
                continue
            r = json.loads(line)
            if r.get("event") != "forward" or r.get("role") != "target":
                continue
            i = r["request_id"]
            need(
                type(i) is int
                and 0 <= i < n
                and r["run_id"] == complete["run_id"]
                and r["eval_mode"] == mode,
                "historical source identity",
            )
            traces[i].append(observed_shape(r, buckets))
    need(
        digest.hexdigest() == TRACE_SHA[family][method],
        f"trace SHA256: {family} {method}",
    )
    footer = json.loads(line)
    need(
        footer["event"] == "session_end"
        and footer["requests"] == n
        and footer.get("complete", True) is True,
        "incomplete session",
    )
    need(sum(map(len, traces)) == metrics["target_forward_times"], "target counter")
    return group(family, f"{method}-gsm8k", traces)


def build():
    groups = list(spec_groups())
    groups.extend(historical_group(f, m) for f in FAMILIES for m in MODES)
    need(
        len({(g["family"], g["name"]) for g in groups}) == len(groups) == 33,
        "workload group coverage",
    )
    return {"groups": groups}


def encode(data):
    out = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(
            json.dumps(data, separators=(",", ":"), allow_nan=False).encode("ascii")
        )
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="read-only comparison")
    args = parser.parse_args()
    data = build()
    blob = encode(data)
    if not args.check and not OUTPUT.exists():
        with OUTPUT.open("xb") as stream:
            stream.write(blob)
    need(OUTPUT.read_bytes() == blob, "published workload mismatch")
    groups = data["groups"]
    total = sum(row[-1] for g in groups for row in g["counts"])
    print(f"{len(groups)} groups, {total} target calls, {3 * len(groups)} holdouts")
    print(f"{sha(blob)}  {OUTPUT.name}")


if __name__ == "__main__":
    main()
