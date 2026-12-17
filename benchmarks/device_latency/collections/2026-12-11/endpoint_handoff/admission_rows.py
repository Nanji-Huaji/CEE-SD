"""Offline, allowlisted projections of two *unstarted* historical attempts.

export reads only fixed local evidence. verify needs only the two member bytes
and does not access files. Source line numbers are one-based; line hashes are
SHA-256 of original line bytes, excluding the line ending. row_sha256 hashes
the projected `values` object (sorted compact ASCII JSON, without newline).
These pins detect changed evidence; they do not attest hardware or grant access.
"""

import ast
import datetime as dt
import hashlib
import json
from pathlib import Path


DESKTOP = "rtx4090_qwen15_admission.json"
LAPTOP = "rtx4060_qwen3_admission.json"
MEMBERS = (DESKTOP, LAPTOP)

# Role keys, never paths. The source catalog is read as data, never executed.
_RAW = {
    "source_catalog": "4bb623a1138898b96890388d6a7187a931cab746ebfb2c589fb4804dfd9c61fa",
    "admission_log": "e62c33ad5b9086611e14d5d92f3e6a20ccca54825e65538083e1eba63f251e2f",
    "follower_log": "a7f9dab2d29bcd7721d2219439fa413baaa7b1dc37139dfa27d34e3eff3e603d",
    "dispatch_protocol": "e21ffbfb3fff9c83564feecd8f5de38209c6b1d0cbb419458911f0e5697d3e1a",
    "verified_outcome": "372cfc0a4314778094b60ed7fe3f02875eb4ef3eeffa93b6d29e88b4e6fedfa1",
    "health_receipt": "a4e99b07ac9265cb04abfe84ecf8ab1181ec54326ca0760c14001960031e0b31",
    "outcome_report": "6f67a7562543bc7fb77318e106d8ce587937852cb8c4883fb79b0e96569634e7",
    "preflight_protocol": "39ee430d05ee8ad5da77b9f7a1c428b19709d17ac6a7802b066351858f4dd4c4",
}

# Frozen public projections. The offline verifier's trust anchor is independent
# of hashes supplied by an archive. Even a re-sealed altered claim must fail.
_MEMBER_SHA256 = {
    DESKTOP: "78e36edc21fcba996368d3440b1e33f83f4610f8ca0af58e19563505e1cd9a51",
    LAPTOP: "7e335073d220187c6fb8c29806c845b82e29b5dc4736982d413860704330f20f",
}


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


class _Source:
    def __init__(self, role, root, path):
        self.role = role
        try:
            path = path.resolve(strict=True)
            path.relative_to(root.resolve(strict=True))
            self.data = path.read_bytes()
        except (OSError, ValueError, RuntimeError):
            raise ValueError("cannot read local evidence: " + role) from None
        _check(_sha(self.data) == _RAW[role], "source digest mismatch: " + role)
        self.lines = self.data.splitlines()

    def ref(self, n):
        return {
            "role": self.role,
            "line_1based": n,
            "source_line_sha256": _sha(self.lines[n - 1]),
        }

    def refs(self, *numbers):
        return [self.ref(n) for n in numbers]

    def field_ref(self, key):
        prefix = _json(key) + b":"
        match = [
            i
            for i, line in enumerate(self.lines, 1)
            if line.lstrip().startswith(prefix)
        ]
        _check(len(match) == 1, "ambiguous selected source field")
        return self.ref(match[0])


def _row(values, refs):
    return {"values": values, "row_sha256": _sha(_json(values)), "source_lines": refs}


def _sources(*roles):
    return {k: _RAW[k] for k in ("source_catalog", *roles)}


def _utc(text):
    t = dt.datetime.fromisoformat(text)
    _check(t.utcoffset() == dt.timedelta(0), "expected a UTC observation")
    return t.astimezone(dt.timezone.utc).isoformat(timespec="microseconds")


def _unix_utc(seconds):
    # No machine timezone, locale, or platform-local timestamp conversion.
    t = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=seconds)
    return t.isoformat(timespec="microseconds")


def _num(value, low, high):
    _check(type(value) is int and low <= value <= high, "invalid historical count")
    return value


def _desktop(adm, follow, doc):
    records = [json.loads(line) for line in adm.lines]
    _check(
        [r["event"] for r in records]
        == ["verified_remote_bytes"] + ["admission"] * 30 + ["window_expired"],
        "expected one complete historical admission window",
    )
    _check(
        records[0]["sha256"]["weights/model.safetensors"]
        == "a38426c7c167d39c4a9fc2e1d71d4bb03b8fdd5f83c80dcbc3b5ceaaf327ef00",
        "unexpected model binding",
    )
    times = [_utc(r["utc"]) for r in records]
    _check(all(a < b for a, b in zip(times, times[1:])), "admission times out of order")
    rows = []
    for n, record in enumerate(records[1:-1], 2):
        _check(
            record["gpu"] is None
            and record["available"] == []
            and set(record["cards"]) == {"0", "1", "2", "3"},
            "unexpected card selection",
        )
        cards = []
        for i in range(4):
            used, util, procs = record["cards"][str(i)]
            cards.append(
                {
                    "card_index": i,
                    "used_mib": _num(used, 0, 24576),
                    "utilization_pct": _num(util, 0, 100),
                    "compute_process_count": _num(procs, 1, 65535),
                }
            )
        rows.append(
            _row(
                {
                    "utc": times[n - 1],
                    "cards": cards,
                    "available_count": 0,
                    "selected_card": None,
                },
                adm.refs(n),
            )
        )

    wait, end = [json.loads(line) for line in follow.lines]
    _check(
        records[-1]["accepted"] == {}
        and wait["event"] == "waiting_for_verified_point_pair"
        and wait["gpu_work_started"] is False
        and end["event"] == "not_launched"
        and end["reason"] == "expired",
        "unexpected follower or point result",
    )
    start, finish = _unix_utc(wait["unix_s"]), _unix_utc(end["unix_s"])
    _check(times[1] <= start < times[-1] <= finish, "follower not bound to expiry")
    return {
        "schema": "historical-admission-4090-v1",
        "device": "RTX 4090",
        "model": "Qwen1.5-1.8B-Chat",
        "authorizes_access": False,
        "raw_sha256": _sources(adm.role, follow.role, doc.role),
        "historical_admission_snapshots": rows,
        "historical_result": _row(
            {
                "first_check_utc": times[1],
                "expiry_utc": times[-1],
                "accepted_count": 0,
                "status": "window_expired",
                "selected_card": None,
                "matched_point_measurements": 0,
                "independent_continuous_passes": 0,
            },
            [adm.ref(1), adm.ref(32), doc.ref(3)],
        ),
        "historical_follower": _row(
            {
                "wait_start_utc": start,
                "finish_utc": finish,
                "gpu_work_started": False,
                "status": "not_launched",
                "reason": "expired",
            },
            follow.refs(1, 2),
        ),
        "future_prerequisites_not_authorization": _row(
            {
                "fresh_authorized_window_required": True,
                "window_budget_seconds": 3600,
                "same_card_consecutive_idle_checks": 2,
                "max_compute_processes": 0,
                "max_used_mib": 300,
                "max_utilization_pct": 3,
                "same_card_after_selection": True,
                "stop_own_work_on_foreign_compute": True,
                "verified_point_receipts_before_follower": 16,
                "verified_point_measurements_before_follower": 3200,
                "verify_same_physical_card_and_recheck_idle_for_each_segment": True,
                "verify_first_segment_before_second": True,
            },
            doc.refs(8, 11),
        ),
    }


def _laptop(outcome, receipt, report, protocol):
    result = json.loads(outcome.data)
    attempt, device = result["present_attempt"], result["device"]
    _check(
        result["status"] == "BLOCKED_REQUIRED_FILES_ABSENT"
        and result["canonical_weight_present"]
        is result["historical_python_present"]
        is False
        and attempt["full_admission"] is False
        and device["ac"] == "Online",
        "unexpected historical path or health result",
    )
    historical = {
        "receipt_utc": _utc(json.loads(receipt.data)["utc"]),
        "board_free_mib": _num(device["free_mib"], 0, 8192),
        "temperature_c": _num(device["temperature_c"], 0, 120),
        "utilization_pct": _num(device["util_pct"], 0, 100),
        "ac_online": True,
        "host_free_mib": _num(device["host_free_mib"], 0, 1048576),
        "disk_free_mib": _num(device["disk_free_mib"], 0, 1073741824),
        "matching_wddm_c_plus_g_count": _num(
            device["matching_wddm_C_plus_G"], 0, 65535
        ),
        "wddm_engine_attribution": "not_established",
        "original_start_free_mib": 6144,
        "named_weight_present": False,
        "named_interpreter_present": False,
        "status": "required_files_absent",
        "full_admission": False,
        "model_forwards": _num(attempt["model_forwards"], 0, 0),
        "measured_rows": _num(attempt["measured_rows"], 0, 0),
    }
    outcome_fields = (
        "status",
        "canonical_weight_present",
        "historical_python_present",
        "free_mib",
        "temperature_c",
        "util_pct",
        "ac",
        "host_free_mib",
        "disk_free_mib",
        "matching_wddm_C_plus_G",
        "full_admission",
        "model_forwards",
        "measured_rows",
    )
    return {
        "schema": "historical-admission-4060-v1",
        "device": "RTX 4060 Laptop",
        "model": "Qwen3-0.6B",
        "authorizes_access": False,
        "raw_sha256": _sources(outcome.role, receipt.role, report.role, protocol.role),
        "historical_check": _row(
            historical,
            [outcome.field_ref(k) for k in outcome_fields]
            + [receipt.field_ref("utc"), report.ref(19), protocol.ref(3)],
        ),
        "future_prerequisites_not_authorization": _row(
            {
                "fresh_owner_authorization_and_fresh_admission_required": True,
                "owner_restored_exact_weight_or_explicitly_authorized_verified_copy": True,
                "verify_weight_size_hash_and_seed_files": True,
                "trusted_matching_native_environment_and_import_checks": True,
                "no_unspecified_search_install_or_transfer": True,
                "require_bound_adapter_pid_identity_and_positive_desktop_engine_attribution": True,
                "no_unknown_or_foreign_compute": True,
                "continuous_fail_closed_guards": True,
                "board_and_context_start_min_free_mib": 6144,
                "run_min_device_free_mib": 768,
                "start_min_host_free_mib": 6144,
                "run_min_host_free_mib": 1536,
                "min_disk_free_mib": 512,
                "ac_online_required": True,
                "start_max_utilization_pct": 12,
                "start_temperature_c_strictly_below": 78,
                "run_temperature_c_strictly_below": 83,
                "wall_seconds_strictly_below": 420,
                "separately_sealed_shared_protocol": True,
                "bounded_supervised_untimed_long_prefix_pilot_before_timing": True,
            },
            report.refs(25, 26, 27) + protocol.refs(16, 18),
        ),
    }


def export(collection: Path, live: Path) -> dict[str, bytes]:
    """Read the two exact, historical local source sets. Never run their code."""
    collection, live = Path(collection), Path(live)
    catalog = _Source("source_catalog", collection, collection / "edge_evidence.py")
    # Reuse just three relative locators from the pinned catalog. No execution,
    # archive globbing, recursive searching, or unrelated endpoint reads.
    loc = {}
    for node in ast.parse(catalog.data).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = node.targets[0]
            if isinstance(name, ast.Name) and name.id in ("A", "F", "W"):
                loc[name.id] = live / ast.literal_eval(node.value)
    desktop_dir, laptop_dir = loc["A"].parent, loc["W"].parent
    contents = {
        DESKTOP: _desktop(
            _Source("admission_log", live, loc["A"]),
            _Source("follower_log", live, loc["F"]),
            _Source("dispatch_protocol", live, desktop_dir / "README.zh.md"),
        ),
        LAPTOP: _laptop(
            _Source("verified_outcome", live, loc["W"]),
            _Source(
                "health_receipt", live, laptop_dir / "win-paths-health-receipt.json"
            ),
            _Source("outcome_report", live, laptop_dir / "REPORT.md"),
            _Source(
                "preflight_protocol",
                live,
                live / "laptop4060_shared_preflight" / "README.zh.md",
            ),
        ),
    }
    entries = {name: _json(body) + b"\n" for name, body in contents.items()}
    verify(entries)
    return entries


def verify(entries: dict[str, bytes]) -> dict:
    """Verify our two members of a larger mapping, returning public counts only."""
    docs = []
    for name in MEMBERS:
        data = entries.get(name)
        _check(
            type(data) is bytes and _sha(data) == _MEMBER_SHA256[name],
            "missing or changed historical admission member: " + name,
        )
        docs.append(json.loads(data))
    desktop, laptop = docs
    rows = desktop["historical_admission_snapshots"]
    point = desktop["historical_result"]["values"]
    follower = desktop["historical_follower"]["values"]
    health = laptop["historical_check"]["values"]
    occupied = sum(
        c["compute_process_count"] > 0 for r in rows for c in r["values"]["cards"]
    )
    return {
        "rtx_4090": {
            "model": desktop["model"],
            "admission_snapshots": len(rows),
            "occupied_card_observations": occupied,
            "selected_card": point["selected_card"],
            "new_matched_point_measurements": point["matched_point_measurements"],
            "new_independent_continuous_passes": point["independent_continuous_passes"],
            "follower_status": follower["status"],
            "authorizes_access": False,
        },
        "laptop_4060": {
            "model": laptop["model"],
            "historical_board_free_mib": health["board_free_mib"],
            "historical_temperature_c": health["temperature_c"],
            "named_model_present": health["named_weight_present"],
            "named_interpreter_present": health["named_interpreter_present"],
            "confirmed_long_prefix_forwards": health["model_forwards"],
            "confirmed_long_prefix_measurements": health["measured_rows"],
            "authorizes_access": False,
        },
    }
