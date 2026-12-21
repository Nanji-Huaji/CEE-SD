"""Load paired, held-out CE/CEE runs without importing the GPU runner."""

import hashlib
import json
import math
from pathlib import Path

from tools.ce_arch_cost import ANCHOR, N_TEST, N_VALID, counters, selected_jobs

_FIXED = {"A": "ar", **ANCHOR}
# Reuse the recorder's acceptance, clipping and payload checks, not its prices.
_ZERO_COST = dict.fromkeys(("little", "draft", "draft_verify", "target"), 0)


def _manifest(info):
    entries = info["manifest"]
    if hashlib.sha256(json.dumps(entries).encode()).hexdigest() != info["digest"]:
        raise ValueError("Manifest digest mismatch")
    prompts = {"warmup": {}, "valid": {}, "test": {}}
    seen = set()
    for split, i, pid, length in entries:
        if (split not in prompts or type(i) is not int or i < 0 or i in prompts[split]
                or not isinstance(pid, str) or not pid or pid in seen
                or type(length) is not int or length <= 0):
            raise ValueError("Invalid or duplicate manifest prompt")
        prompts[split][i] = (pid, length)
        seen.add(pid)
    if (len(prompts["warmup"]) != 1 or len(prompts["valid"]) != N_VALID
            or len(prompts["test"]) != N_TEST):
        raise ValueError("Incorrect manifest split sizes")
    return prompts


def _plan(info, prompts, choices, policy, temps):
    available = info["temps"]
    for values in (temps, available):
        if (not values or len(set(values)) != len(values)
                or any(type(t) not in (int, float) or not 0 <= t < math.inf
                       for t in values)):
            raise ValueError("Invalid or duplicate temperatures")
    if not set(temps) <= set(available):
        raise ValueError("Requested temperature not recorded")
    scenario = "b20-n50-q50" if policy == "validated" else policy
    grid = info["grid"]
    valid = {(a, w) for a in grid for w in grid[a]}
    if not _FIXED.items() <= valid:
        raise ValueError("Missing reference windows in grid")
    expected, windows = set(), {}
    for t in available:
        cells = choices[str(t)]
        if not cells or any(
            cell.keys() != grid.keys() or not cell.items() <= valid
            for cell in cells.values()
        ):
            raise ValueError(f"Invalid frozen choices for T={t}")
        for split, jobs in (("valid", valid), ("test", selected_jobs(cells))):
            expected.update(
                (split, t, a, w, i) for a, w in jobs for i in prompts[split]
            )
        if t in temps:
            cell = _FIXED if policy == "anchor" else cells.get(scenario)
            if not cell:
                raise ValueError(f"Missing policy {policy!r} for T={t}")
            windows.update({(t, a): cell[a] for a in _FIXED})
    return expected, windows


def _check_row(row, prompt, eos):
    t, i, ids = row["temp"], row["index"], row["gen_ids"]
    int_fields = ("index", "prompt_len", "seed", "verified")
    if (any(type(row[k]) is not int for k in int_fields)
            or type(t) not in (float, int)
            or (row["prompt_id"], row["prompt_len"]) != prompt
            or row["seed"] != 10_000_000 + 100 * i + round(10 * t)
            or type(row["time"]) not in (int, float) or not 0 < row["time"] < math.inf
            or not isinstance(row["correct"], bool)):
        raise ValueError("Request metadata mismatch")
    if (not isinstance(ids, list) or not ids
            or any(type(x) is not int or x < 0 for x in ids)
            or eos in ids[:-1] or (len(ids) < 128 and ids[-1] != eos)):
        raise ValueError("Invalid tokens or stopping condition")
    if row["verified"] != (len(ids) if row["arm"] in _FIXED or not t else 0):
        raise ValueError("Missing Target audit")
    counters(row, _ZERO_COST)
    if row["arm"] == "A" and any(type(x) is not int for r in row["trace"] for x in r):
        raise ValueError("Non-integer autoregressive trace")


def load_traces(
    raw: Path, policy: str = "validated", temps: tuple = (0.0, 0.2, 0.8)
) -> dict[str, list[dict]]:
    """Read an intact raw run and return unmodified test rows in (temp, index) order.

    ``validated`` uses the frozen b20-n50-q50 choices, regardless of simulated
    queueing. ``anchor`` uses fixed windows; other names select a recorded scenario.
    Pair requests, not generated token sequences: BF16 runs can diverge.
    """
    info = json.loads((raw / "inputs.json").read_bytes())
    choices = json.loads((raw / "choices.json").read_bytes())
    done = json.loads((raw / "done.json").read_bytes())
    try:
        prompts = _manifest(info)
        expected, windows = _plan(info, prompts, choices, policy, temps)
        eos = info["eos"]
        if type(eos) is not int or eos < 0:
            raise ValueError("Invalid EOS")
        if type(done["runs"]) is not int or done["runs"] != len(expected):
            raise ValueError("Invalid completed run count")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid run metadata: {exc}") from exc

    selected = {}
    with (raw / "rows.jsonl").open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                split, t, a = row["split"], row["temp"], row["arm"]
                w, i = row["window"], row["index"]
                key = (split, t, a, w, i)
                if key not in expected:
                    raise ValueError(f"Duplicate or unexpected run {key}")
                expected.remove(key)
                _check_row(row, prompts[split][i], eos)
                if split == "test" and windows.get((t, a)) == w:
                    selected[a, t, i] = row
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"rows.jsonl:{line_no}: {exc}") from exc
    if expected:
        raise ValueError(f"Missing {len(expected)} runs, including {min(expected)}")
    pairs = [(t, i) for t in sorted(temps) for i in sorted(prompts["test"])]
    return {a: [selected[a, t, i] for t, i in pairs] for a in _FIXED}
