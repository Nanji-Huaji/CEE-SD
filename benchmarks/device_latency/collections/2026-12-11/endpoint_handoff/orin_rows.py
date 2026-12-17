"""Read-only Orin little-stage handoff. No launcher, device access or model imports.

Raw repetitions contain model outputs, including nested token IDs and logits. Never
serialize them. Only project the typed CSV fields below, measurement status, and a
hash of the complete original physical line (including its LF). ``proposal_tokens``
is the number of proposals, not their IDs. verify() needs only the three members.
"""

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


# RAW(G), RAW(E) and PINS from the collection's edge_evidence.py. Copying pins
# explicitly lets verification run without importing or executing collection code.
_RAW = Path("orin_qwen3_repair_1856/collected/v2")
_SOURCE = {
    "graph": "8a5a9e380ec3356534ad9757bbe4ed97f4371c2f8d758d3651096ae7f1a67dee",
    "eager": "67e2c1aab21a5c44f05dfbac33f797ab07fe2e5df13fe42525b1ed170e56a5eb",
}
_CSV = "orin/measurements.csv"
_CSV_SHA = "52689fb81544bf8b880e2cabe96eb7520bedeae3a45451d73faa16e2e47b4b67"
_MEMBER = {m: f"orin/{m}.measured.jsonl" for m in _SOURCE}
# Ordered SHA-256 commitments: ASCII `line_number:physical_line_sha256\n` per
# measured repetition of the pinned source. Do not trust arbitrary hash strings.
_LINES = {
    "graph": "9e22c8b75f896fd29cf945a864c151ade36c45f4046b84e27d12b119221848ab",
    "eager": "8cebf880d1c780cabb23fac0bd2fa5b7ff5c7c59ef7869c7008cb1ca22130877",
}
# Independent median/checkpoint anchor from each archived verification report:
# compact JSON of [request_id, op_id, kind, measured, warmup, median_wall_ms,
# median_stream_ms] per checkpoint, in source order. No generated model outputs.
_MEDIANS = {
    "graph": "fb713f608134f04176ba05ac4a81289f83bc479d0762be74c76ab560496160cd",
    "eager": "a4d2fe3c33d6accf6ab939d0222dbe4b01d2ecb3fbb9f47c3d5dcfa5babee435",
}
_FIELDS = (
    "mode",
    "request_id",
    "op_id",
    "kind",
    "rep",
    "kv_before",
    "kv_after",
    "first_q",
    "first_effective_K",
    "first_source_K",
    "proposal_tokens",
    "graph_handle_replays",
    "eager_forwards",
    "wall_us",
    "cuda_stream_us",
    "jsonl_line_1based",
    "source_sha256",
)
_INTS = (
    "request_id",
    "op_id",
    "rep",
    "kv_before",
    "kv_after",
    "first_q",
    "first_effective_K",
    "first_source_K",
    "graph_handle_replays",
    "eager_forwards",
    "jsonl_line_1based",
)
_RECORD = frozenset((*_FIELDS, "event", "warmup", "source_line_sha256"))
_KINDS = {
    "prefill": 9,
    "decode1_mid": 30,
    "decode1_long": 30,
    "verify_k": 30,
    "draft_block": 30,
}
_CACHE = {"graph": "StaticCache", "eager": "DynamicCache"}
_CAPTURES = {"graph": [1, 4, 8, 16, 24, 32, 40], "eager": []}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _key(row):
    return row["request_id"], row["op_id"], row["kind"]


def _profile(kind):
    """(measured, warmups) per checkpoint."""
    return (3, 1) if kind == "prefill" else (10, 3)


def _project(mode, raw):
    _check(_sha(raw) == _SOURCE[mode], "Orin raw source SHA-256 mismatch")
    rows = []
    seen = defaultdict(list)
    checkpoints = {}
    for n, line in enumerate(raw.splitlines(keepends=True), 1):
        e = json.loads(line)
        _check(e["mode"] == mode, "source mode mismatch")
        event = e["event"]
        if event == "env":
            _check(
                e["capacity"] == 768
                and e["compute_capability"] == [8, 7]
                and e["inputs_rows"] == 15
                and e["prefill_reps"] == 3
                and e["reps"] == 10,
                "source benchmark configuration mismatch",
            )
        elif event == "capture":
            _check(
                e["cache_type"] == _CACHE[mode] and e["sizes"] == _CAPTURES[mode],
                "source execution configuration mismatch",
            )
        elif event == "checkpoint":
            key = _key(e)
            _check(key not in checkpoints, "duplicate source checkpoint")
            checkpoints[key] = (e["measured"], e["warmup"])
        elif event == "rep":
            key = _key(e)
            _check(
                key[-1] in _KINDS and type(e["warmup"]) is bool,
                "invalid source repetition",
            )
            seen[key].append((e["warmup"], e["index"]))
            if e["warmup"]:
                continue
            operand = e["operands"][0]
            # No bulk copies from e: in particular do not copy digest, operands,
            # stage, RNG, graph replay details, environment, or unreviewed keys.
            rows.append(
                dict(
                    event="rep",
                    warmup=False,
                    mode=mode,
                    request_id=e["request_id"],
                    op_id=e["op_id"],
                    kind=e["kind"],
                    rep=e["index"],
                    kv_before=e["kv_before"],
                    kv_after=e["kv_after"],
                    first_q=operand["q"],
                    first_effective_K=operand["K"],
                    first_source_K=operand["source_K"],
                    proposal_tokens=e["stage"]["actual_gamma"]
                    if e["kind"] == "draft_block"
                    else None,
                    graph_handle_replays=len(e["graph_replays"]),
                    eager_forwards=e["eager_calls"],
                    wall_us=e["wall_us"],
                    cuda_stream_us=e["stream_us"],
                    jsonl_line_1based=n,
                    source_sha256=_SOURCE[mode],
                    source_line_sha256=_sha(line),
                )
            )
    _check(
        seen.keys() == checkpoints.keys() and len(seen) == 15,
        "source checkpoint panel mismatch",
    )
    for key, indices in seen.items():
        measured, warmups = _profile(key[-1])
        _check(
            checkpoints[key] == (measured, warmups)
            and indices == [(i < 0, i) for i in range(-warmups, measured)],
            "source checkpoint warmup/measurement indices mismatch",
        )
    return b"".join(_json(row) + b"\n" for row in rows)


def _audit_mode(mode, data, writer):
    lines = data.splitlines(keepends=True)
    _check(len(lines) == 129, "incorrect measured row count")
    groups = defaultdict(list)
    anchors = hashlib.sha256()
    previous = 0
    for line in lines:
        r = json.loads(line)
        _check(
            type(r) is dict and r.keys() == _RECORD, "nonallowlisted measured fields"
        )
        # Enforce canonical literal bytes too (no extra whitespace, hidden
        # duplicate keys, or unused text outside the object).
        _check(_json(r) + b"\n" == line, "noncanonical measured record")
        _check(
            r["event"] == "rep"
            and r["warmup"] is False
            and r["mode"] == mode
            and r["kind"] in _KINDS
            and r["source_sha256"] == _SOURCE[mode],
            "unexpected measured record identity",
        )
        _check(
            all(type(r[k]) is int and r[k] >= 0 for k in _INTS),
            "invalid count/shape/identifier",
        )
        _check(
            all(
                type(r[k]) is float and math.isfinite(r[k]) and r[k] > 0
                for k in ("wall_us", "cuda_stream_us")
            ),
            "invalid measured clock",
        )
        length = r["proposal_tokens"]
        _check(
            (type(length) is int and length > 0)
            if r["kind"] == "draft_block"
            else length is None,
            "expected scalar proposal length, not model output",
        )
        pos, digest = r["jsonl_line_1based"], r["source_line_sha256"]
        _check(
            pos > previous
            and type(digest) is str
            and re.fullmatch("[0-9a-f]{64}", digest),
            "invalid source line or digest",
        )
        previous = pos
        anchors.update(f"{pos}:{digest}\n".encode("ascii"))
        groups[_key(r)].append(r)
        writer.writerow({k: r[k] for k in _FIELDS})
    _check(
        anchors.hexdigest() == _LINES[mode],
        "source line bindings differ from pinned archive",
    )

    medians = []
    counts = Counter()
    for key, reps in groups.items():
        measured, warmups = _profile(key[-1])
        _check(
            [r["rep"] for r in reps] == list(range(measured)),
            "checkpoint repetitions differ",
        )
        medians.append(
            [
                *key,
                measured,
                warmups,
                median(r["wall_us"] for r in reps) / 1000,
                median(r["cuda_stream_us"] for r in reps) / 1000,
            ]
        )
        counts[key[-1]] += measured
    _check(
        _sha(_json(medians)) == _MEDIANS[mode],
        "checkpoint keys/counts/medians differ from archive",
    )
    _check(counts == _KINDS, "measured kind distribution mismatch")
    return list(groups), dict(
        measured_repetitions=sum(counts.values()),
        measured_by_kind=dict(counts),
        excluded_warmups=sum(_profile(key[-1])[1] for key in groups),
        checkpoints=len(groups),
        cache=_CACHE[mode],
        captured_q_sizes=list(_CAPTURES[mode]),
        source_sha256=_SOURCE[mode],
    )


def verify(entries: dict[str, bytes]) -> dict:
    """Validate Orin members in memory; never consult any files or devices."""
    names = {*_MEMBER.values(), _CSV}
    _check(
        {n for n in entries if n.startswith("orin/")} == names,
        "missing or unexpected Orin member",
    )
    _check(
        all(
            type(entries[n]) is bytes and 0 < len(entries[n]) <= 500_000 for n in names
        ),
        "invalid Orin member type or size",
    )
    _check(_sha(entries[_CSV]) == _CSV_SHA, "historical Orin CSV SHA-256 mismatch")
    csv_output = io.StringIO(newline="")
    writer = csv.DictWriter(csv_output, fieldnames=_FIELDS, lineterminator="\n")
    writer.writeheader()
    modes, panels = {}, {}
    for mode, name in _MEMBER.items():
        panels[mode], modes[mode] = _audit_mode(mode, entries[name], writer)
    # This compares every typed value, including *both* clocks, the actual
    # shape/count fields, source line numbers, repetition keys, and row order.
    _check(
        csv_output.getvalue().encode("ascii") == entries[_CSV],
        "measured records disagree with clean CSV",
    )
    _check(panels["graph"] == panels["eager"], "different checkpoints between modes")
    return dict(
        device="Jetson AGX Orin, SM87 MAXN",
        model="Qwen3-0.6B",
        modes=modes,
        measured_repetitions=sum(v["measured_repetitions"] for v in modes.values()),
        excluded_warmups=sum(v["excluded_warmups"] for v in modes.values()),
        config=dict(
            stage="little",
            source_requests=len({k[0] for k in panels["graph"]}),
            paired_checkpoints=len(panels["graph"]),
            capacity=768,
            clocks=["wall_us", "cuda_stream_us"],
        ),
    )


def export(collection: Path, live: Path) -> dict[str, bytes]:
    """Read two fixed archived JSONLs and the exact historical CSV; write nothing."""
    entries = {_CSV: (collection / "orin_qwen3_06b_measured_reps.csv").read_bytes()}
    for mode, name in _MEMBER.items():
        entries[name] = _project(
            mode, (live / _RAW / mode / "result.jsonl").read_bytes()
        )
    verify(entries)
    return entries
