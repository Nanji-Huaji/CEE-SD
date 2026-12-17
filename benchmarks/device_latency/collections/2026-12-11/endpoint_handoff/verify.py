"""Read-only verifier of the fixed 2026-12-11 endpoint handoff; stdout only.
Usage: python3 -I -B verify.py <download.zip> <independently trusted external SHA-256>
No extraction, repository imports, commands, device access or network.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
import re
import stat
import statistics
import zipfile

DE = "rtx4090_qwen15_admission.json"
MO = "rtx4060_qwen3_admission.json"
ME = "orin/measurements.csv"
OR = {m: "orin/" + m + ".measured.jsonl" for m in ("graph", "eager")}
FILES = frozenset({DE, MO, ME, *OR.values(), "COVERAGE.json", "GUIDE.zh.txt"})
# Byte commitments to the exact seven approved, data-only members of this release.
MEMBER_SHA = {
    "COVERAGE.json": "a22fa95ec026abbcca733a1be7963a956452a3bdde64677745c718e977b0cf97",
    "GUIDE.zh.txt": "ada30804b4378674f4639284d63619e99c17a8a1d3a69ae1870a00d6c3e2b634",
    "orin/eager.measured.jsonl": "fbc6f6026f5f6038445b7926ab5a76d353f3dc2800f333742e7bd7bcc7fc5aa1",
    "orin/graph.measured.jsonl": "ed92f67ca4082954b707c486afaee4a9dfd6d818f5ec4f4f874f2116dbc4ad78",
    "orin/measurements.csv": "52689fb81544bf8b880e2cabe96eb7520bedeae3a45451d73faa16e2e47b4b67",
    "rtx4060_qwen3_admission.json": "7e335073d220187c6fb8c29806c845b82e29b5dc4736982d413860704330f20f",
    "rtx4090_qwen15_admission.json": "78e36edc21fcba996368d3440b1e33f83f4610f8ca0af58e19563505e1cd9a51",
}
CSV_SHA = "52689fb81544bf8b880e2cabe96eb7520bedeae3a45451d73faa16e2e47b4b67"
RAW_SHA = {
    "graph": "8a5a9e380ec3356534ad9757bbe4ed97f4371c2f8d758d3651096ae7f1a67dee",
    "eager": "67e2c1aab21a5c44f05dfbac33f797ab07fe2e5df13fe42525b1ed170e56a5eb",
}
OPS = {
    "decode1_long": 30,
    "decode1_mid": 30,
    "draft_block": 30,
    "prefill": 9,
    "verify_k": 30,
}
HEADER = "mode,request_id,op_id,kind,rep,kv_before,kv_after,first_q,first_effective_K,first_source_K,proposal_tokens,graph_handle_replays,eager_forwards,wall_us,cuda_stream_us,jsonl_line_1based,source_sha256".split(
    ","
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def parse(b):
    def unique(pairs):
        x = dict(pairs)
        check(len(x) == len(pairs), "duplicate JSON key")
        return x

    def bad(s):
        raise ValueError("nonfinite JSON number")

    return json.loads(b, object_pairs_hook=unique, parse_constant=bad)


def canonical_zip(members):
    stream = io.BytesIO()
    with zipfile.ZipFile(
        stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False
    ) as z:
        for n, b in sorted(members.items()):
            i = zipfile.ZipInfo(n, (1980, 1, 1, 0, 0, 0))
            i.create_system = 3
            i.external_attr = 0o100644 << 16
            z.writestr(i, b)
    return stream.getvalue()


def audit_csv(b):
    table = csv.DictReader(io.StringIO(b.decode("ascii"), newline=""))
    check(table.fieldnames == HEADER, "CSV has unsafe or unknown fields")
    rows = list(table)
    check(len(rows) == 258, "expected 258 measured repetitions")
    check(
        all(len(r) == len(HEADER) and None not in r.values() for r in rows),
        "incomplete or extra CSV field",
    )
    groups = defaultdict(list)
    source_lines = {m: [] for m in OR}
    ck = {m: set() for m in OR}
    totals = {m: Counter() for m in OR}
    replays = Counter()
    eager = Counter()
    for i, r in enumerate(rows):
        m = r["mode"]
        k = r["kind"]
        check(
            m in OR and k in OPS and m == ("graph" if i < 129 else "eager"),
            "bad mode/kind/order",
        )
        check(r["source_sha256"] == RAW_SHA[m], "wrong raw source")
        q = int(r["request_id"])
        op = int(r["op_id"])
        rep = int(r["rep"])
        line = int(r["jsonl_line_1based"])
        before = int(r["kv_before"])
        after = int(r["kv_after"])
        width = int(r["first_q"])
        actual = int(r["first_effective_K"])
        src = int(r["first_source_K"])
        check(
            all(x >= 0 for x in (q, op, rep, before))
            and before < after
            and 0 < width <= actual
            and width <= src,
            "invalid actual replay shape",
        )
        check(
            not source_lines[m] or line > source_lines[m][-1],
            "duplicate/source line not ascending",
        )
        source_lines[m].append(line)
        w, t = float(r["wall_us"]), float(r["cuda_stream_us"])
        check(
            all(math.isfinite(x) and 0 < x < 1e8 for x in (w, t)),
            "invalid measured clock",
        )
        replays[m] += int(r["graph_handle_replays"])
        eager[m] += int(r["eager_forwards"])
        length = r["proposal_tokens"]
        check(
            (k != "draft_block" and length == "")
            or (k == "draft_block" and int(length) in (3, 4, 6)),
            "expected proposal LENGTH only",
        )
        cks = (q, op, k)
        groups[m, cks].append((rep, w, t))
        ck[m].add(cks)
        totals[m][k] += 1
    check(
        ck["graph"] == ck["eager"]
        and len(ck["graph"]) == 15
        and len({a[0] for a in ck["graph"]}) == 3,
        "wrong checkpoint panel",
    )
    check(all(totals[m] == OPS for m in OR), "incomplete operator types")
    check(
        replays == {"graph": 220, "eager": 0} and eager["graph"] == 9,
        "wrong execution configs",
    )
    medians = {}
    for (m, k), v in groups.items():
        n = 3 if k[-1] == "prefill" else 10
        check([x[0] for x in v] == list(range(n)), "unexpected measured indices")
        medians[m, k] = [statistics.median([x[i] for x in v]) for i in (1, 2)]
    return dict(
        count=len(rows),
        per_mode={m: dict(totals[m]) for m in OR},
        paired_checkpoints=len(ck["graph"]),
        source_requests=len({a[0] for a in ck["graph"]}),
    )


def verify_data(entries):
    check(set(entries) == FILES, "unexpected file inventory")
    audit = audit_csv(entries[ME])
    check(sha(entries[ME]) == CSV_SHA, "CSV not the archived byte-for-byte file")
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=HEADER, lineterminator="\n")
    writer.writeheader()
    anchors = {
        "graph": "9e22c8b75f896fd29cf945a864c151ade36c45f4046b84e27d12b119221848ab",
        "eager": "8cebf880d1c780cabb23fac0bd2fa5b7ff5c7c59ef7869c7008cb1ca22130877",
    }
    for m, n in OR.items():
        rows = [parse(x) for x in entries[n].splitlines()]
        check(len(rows) == 129, "invalid projected measured records")
        line_proofs = []
        for r in rows:
            check(
                isinstance(r, dict)
                and set(r) == set(HEADER) | {"event", "warmup", "source_line_sha256"}
                and r["event"] == "rep"
                and r["warmup"] is False
                and r["mode"] == m,
                "only original measured row projections allowed",
            )
            check(
                re.fullmatch("[a-f0-9]{64}", r["source_line_sha256"]),
                "invalid source-line digest",
            )
            check(
                all(
                    type(r[k]) is int
                    for k in set(HEADER)
                    - {
                        "mode",
                        "kind",
                        "source_sha256",
                        "wall_us",
                        "cuda_stream_us",
                        "proposal_tokens",
                    }
                ),
                "wrong row numerics",
            )
            check(
                all(type(r[k]) is float for k in ("wall_us", "cuda_stream_us"))
                and (r["proposal_tokens"] is None or type(r["proposal_tokens"]) is int),
                "wrong clock/proposal count types",
            )
            line_proofs.append(f"{r['jsonl_line_1based']}:{r['source_line_sha256']}\n")
            writer.writerow({k: r[k] for k in HEADER})
        check(
            sha("".join(line_proofs).encode()) == anchors[m],
            "source-line evidence list changed",
        )
    check(
        text.getvalue().encode() == entries[ME],
        "CSV is not an exact projection of the 258 measured rows",
    )

    def row(r):
        vals = r["values"]
        check(
            sha(
                json.dumps(
                    vals,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                ).encode("ascii")
            )
            == r["row_sha256"],
            "historical projection changed",
        )
        check(
            len(r["source_lines"]) > 0
            and all(
                type(x["line_1based"]) is int
                and x["line_1based"] > 0
                and re.fullmatch("[a-f0-9]{64}", x["source_line_sha256"])
                for x in r["source_lines"]
            ),
            "historical source line missing",
        )
        return vals

    desk = parse(entries[DE])
    mobile = parse(entries[MO])
    check(
        desk["authorizes_access"] is False and mobile["authorizes_access"] is False,
        "admission export grants access",
    )
    obs = desk["historical_admission_snapshots"]
    check(len(obs) == 30, "expected 30 occupancy checks")
    ts = []
    for i, obs_row in enumerate(obs):
        z = row(obs_row)
        ts.append(z["utc"])
        check(
            obs_row["source_lines"][0]["line_1based"] == i + 2
            and z["selected_card"] is None
            and z["available_count"] == 0
            and [c["card_index"] for c in z["cards"]] == [0, 1, 2, 3]
            and all(
                type(c["compute_process_count"]) is int
                and c["compute_process_count"] > 0
                for c in z["cards"]
            ),
            "not four occupied cards per original check",
        )
    check(ts == sorted(set(ts)), "duplicate or out-of-order occupancy")
    d = row(desk["historical_result"])
    f = row(desk["historical_follower"])
    check(
        d["status"] == "window_expired"
        and d["matched_point_measurements"]
        == d["independent_continuous_passes"]
        == d["accepted_count"]
        == 0
        and f["gpu_work_started"] is False
        and f["status"] == "not_launched"
        and f["reason"] == "expired",
        "4090 attempt was not started",
    )
    l = row(mobile["historical_check"])
    check(
        l["named_weight_present"]
        is l["named_interpreter_present"]
        is l["full_admission"]
        is False
        and l["measured_rows"] == l["model_forwards"] == 0
        and l["status"] == "required_files_absent"
        and (
            l["board_free_mib"],
            l["original_start_free_mib"],
            l["matching_wddm_c_plus_g_count"],
        )
        == (6723, 6144, 33)
        and l["wddm_engine_attribution"] == "not_established",
        "wrong laptop outcome",
    )
    check(
        row(desk["future_prerequisites_not_authorization"])[
            "fresh_authorized_window_required"
        ]
        is True
        and row(mobile["future_prerequisites_not_authorization"])[
            "fresh_owner_authorization_and_fresh_admission_required"
        ]
        is True,
        "future prerequisites cannot be waived",
    )
    coverage = parse(entries["COVERAGE.json"])
    check(
        coverage["hardware_measured_rows"]
        == {
            "Orin Qwen3-0.6B": 258,
            "RTX 4090 Qwen1.5-1.8B-Chat": 0,
            "RTX 4060 Laptop Qwen3-0.6B long-prefix": 0,
        },
        "hardware-only accounting",
    )
    check(
        coverage["current_device_status"] == "not_checked"
        and coverage["launch_permission_granted_by_this_handoff"] is False,
        "this archive does not grant access",
    )
    check(
        set(MEMBER_SHA) == FILES
        and all(sha(entries[n]) == MEMBER_SHA[n] for n in FILES),
        "content differs from independently approved member bytes",
    )
    return {
        "verified": True,
        "orin": audit,
        "hardware_measured_rows": coverage["hardware_measured_rows"],
        "current_device_status": "not_checked",
        "grants_launch_permission": False,
    }


def verify(path, external_sha):
    check(
        isinstance(external_sha, str) and re.fullmatch("[0-9a-f]{64}", external_sha),
        "external SHA-256 required",
    )
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    with os.fdopen(os.open(path, flags), "rb") as f:
        st = os.fstat(f.fileno())
        check(
            stat.S_ISREG(st.st_mode) and 0 < st.st_size < 2_000_000,
            "not a small regular ZIP",
        )
        b = f.read(2_000_001)
        check(len(b) == st.st_size, "unstable file")
    check(sha(b) == external_sha, "external ZIP hash mismatch")
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        xs = z.infolist()
        check(
            len(xs) == len(FILES) and {x.filename for x in xs} == FILES,
            "missing, duplicate or nonallowlisted ZIP member",
        )
        check(
            not z.comment
            and all(
                x.compress_type == zipfile.ZIP_STORED
                and 0 < x.file_size < 700_000
                and x.compress_size == x.file_size
                and x.external_attr >> 16 == 0o100644
                and not x.flag_bits
                and not x.comment
                and not x.extra
                for x in xs
            ),
            "unsafe ZIP metadata",
        )
        entries = {x.filename: z.read(x) for x in xs}
    result = verify_data(entries)
    check(
        canonical_zip(entries) == b,
        "archive has unapproved metadata, hidden tail or prefix",
    )
    return {**result, "archive_bytes": len(b), "archive_sha256": sha(b)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    p.add_argument("trusted_sha256")
    a = p.parse_args()
    print(json.dumps(verify(a.archive, a.trusted_sha256), ensure_ascii=False, indent=2))
