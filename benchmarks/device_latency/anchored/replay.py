"""Conditional main20 substitution at fixed A800 workload and native link ledger.

Only warm per-forward prices transfer; there are no three-host end-to-end timers.
See README.zh.md for the assumptions behind each price and the sensitivity tests.
"""

import json
import math
from collections import Counter, defaultdict

import estimate as gsm
import main20_source as source
from main20_source import need

METHODS = tuple(source.MODES)
SPEEDS = ("wan20_tok_s", "no_credit_tok_s", "width_stress_tok_s")


def dssd_q2(trace, vocab, decodes, proposals):
    """A nonempty block after full acceptance must catch up two tokens, else one.

    generate() does not feed back its last draw. commit_window retains at most
    the physical draft KV. A rejection discards the unconfirmed suffix. The last
    (possibly zero-proposal) window has no influence on a later request.
    """
    runs = count = two = last = 0
    accepted = False
    for size, ordinal in trace:
        if ordinal == 1:
            runs += 1
            last = 0
            accepted = False
        need(runs and ordinal == last + 1 and size == int(size), "invalid DSSD round")
        rejected, payload = divmod(int(size), 2 * vocab)
        width, extra = divmod(payload - 12, 12)
        need(rejected in (0, 1) and not extra and 0 <= width <= 8, "invalid DSSD wire")
        need(not rejected or width, "rejected empty proposal")
        need(last >= 0 and (ordinal != 1 or width), "invalid terminal window")
        two += int(accepted and width > 0)
        count += width
        accepted = not rejected
        last = ordinal if width else -1
    need(runs == decodes and count == proposals, "DSSD request or proposal count")
    return two


def features(r, files):
    lengths = []
    if "audit.json" in files:
        for req in json.loads(files["audit.json"])["requests"]:
            need(len(req["input_ids"]) == req["prompt_len"] > 0, "prompt length")
            lengths.append(req["prompt_len"])
    elif r["task"] == "gsm8k":
        name = source.MODES[r["method"]] + "_gsm8k.jsonl"
        lengths = [json.loads(line)["prompt_len"] for line in files[name].splitlines()]
    else:
        need((r["family"], r["task"]) == ("llama", "he"), "missing prompts")
    need(not lengths or len(lengths) == r["decodes"], "request count")
    q2 = None
    if r["method"] == "dssd":
        vocab = json.loads(files["loaded.json"])["shared_vocab"]
        need(vocab == (32000 if r["family"] == "llama" else 151936), "DSSD vocab")
        trace = json.loads(
            next(b for k, b in files.items() if k.endswith("_metrics.json"))
        )
        q2 = dssd_q2(
            trace["comm_trace_edge_cloud"], vocab, r["decodes"], r["draft_calls"]
        )
    return lengths, q2


def price(anchors, board, model, event):
    p = anchors.estimate(board, model, event)
    need(
        p and 0 < p["ms"] <= p["stress_ms"] < math.inf, f"missing {board} {model} price"
    )
    return Counter(
        dest_s=p["ms"] / 1000,
        stress_s=p["stress_ms"] / 1000,
        clipped=int(p["kv_extrapolated"]),
        width_proxy=int(p["proxy_width"]),
        capacity_proxy=int(p["capacity_proxy"]),
    )


def prices(family, method, anchors):
    """Group non-nested warm forwards, not parent stages, samples or accepted tokens."""
    rows, met, (traced, forwards, _) = gsm.load(family, method)
    plan = gsm.role_mapping(family, method)
    costs = defaultdict(Counter)
    for i in range(1, len(traced)):
        events = forwards[i]
        alpha = gsm.scale_credit(
            rows[i]["time"], traced[i]["time"], sum(e["cuda_stream_ms"] for e in events)
        )
        for e in events:
            role = e["role"]
            if role not in plan:
                need(role == "target", "unexpected role")
                continue
            board, model = plan[role]
            pre = e["op"] == "prefill"
            if pre:
                bucket = "prefill"
            elif method == "dsd":
                need(e["input_width"] in (1, 2), "unexpected dual cache extension")
                bucket = f"q{e['input_width']}"
            else:
                bucket = "cached"
            cost = costs[role, bucket]
            cost.update(price(anchors, board, model, e))
            cost.update(n=1, old_s=alpha * e["cuda_stream_ms"] / 1000)
            if pre:
                cost["extra_tokens"] += e["input_width"] - rows[i]["prompt_len"]
    for role in plan:
        need(costs[role, "prefill"]["n"] == len(traced) - 1, "warm prefill count")
        need(
            met[role + "_forward_times"]
            >= sum(v["n"] for (k, _), v in costs.items() if k == role),
            "bad role totals",
        )
    return costs


def mixture(profile, role, calls, decodes, q2):
    need(calls >= decodes > 0, "missing prefill")
    yield "prefill", decodes
    rest = calls - decodes
    if q2 is not None:
        need(0 <= q2 <= rest, "invalid DSSD extension count")
        yield "q1", rest - q2
        yield "q2", q2
    else:
        cached = {
            b: v["n"] for (k, b), v in profile.items() if k == role and b != "prefill"
        }
        total = sum(cached.values())
        need(total > 0, "no observed cached calls")
        for bucket, n in cached.items():
            yield bucket, rest * n / total


def transfer(row, lengths, q2, profiles, anchors):
    family, method = row["family"], row["method"]
    # DSSD and DSD use the same Little propose_window/commit_window, unlike
    # the historical Middle DSSD. Borrow only shape-conditioned warm unit prices.
    ref = "dsd" if method == "dssd" else method
    profile = profiles[family, ref]
    for role, (board, model) in gsm.role_mapping(family, method).items():
        calls = row[role + "_calls"]
        for bucket, n in mixture(profile, role, calls, row["decodes"], q2):
            pool = profile[role, bucket]
            need(pool["n"] > 0, "empty price pool")
            scale = n / pool["n"]
            cost = {
                k: pool[k] * scale
                for k in (
                    "dest_s",
                    "stress_s",
                    "clipped",
                    "capacity_proxy",
                    "width_proxy",
                )
            }
            basis = "gsm8k_warm_mix"
            if bucket == "prefill" and lengths:
                # CEE Middle also prefills the initial Little proposals. Their
                # per-request count is not logged by clean runs; use its warm mean.
                offset = round(pool["extra_tokens"] / pool["n"])
                need(offset >= 0, "negative prefill offset")
                prefills = Counter()
                for length in lengths:
                    q = length + offset
                    event = dict(
                        op="prefill",
                        mode="eager_static_prefill",
                        input_width=q,
                        physical_width=q,
                        cache_capacity=768,
                        kv_before=0,
                    )
                    prefills.update(price(anchors, board, model, event))
                cost = {k: prefills[k] for k in cost}
                basis = f"prompt_length_plus_{offset}"
            yield dict(
                family=family,
                task=row["task"],
                method=method,
                runtime_role=role,
                board=board,
                model=model,
                price_method=ref,
                price_task="gsm8k",
                operation=bucket,
                price_samples=pool["n"],
                estimated_calls=n,
                basis=basis,
                old_credit_s=pool["old_s"] * scale,
                **cost,
            )


def substitute(r, parts):
    family, task, method = r["family"], r["task"], r["method"]
    n, base, wall = r["tokens"], r["sync_s"], r["protocol_s"]
    result = dict(
        family=family,
        task=task,
        method=method,
        little_board="Orin",
        middle_board="RTX 4090" if method == "cee" else "",
        target_board="A800",
        tokens=n,
        decodes=r["decodes"],
        accounting=r["accounting"],
        a800_uuid=r["uuid"],
        a800_sync_tok_s=n / base,
        a800_wan20_tok_s=n / wall,
        wan_B_per_tok=r["wan_bytes"] / n,
        lan_B_per_tok=r["lan_bytes"] / n,
        est_GFLOP_per_token=r["est_GFLOP_per_token"],
        status="missing_orin_0.5B",
        shape_source="",
        orin_s=None,
        rtx4090_s=None,
        old_credit_s=None,
        delta_s=None,
        clipped_share=None,
        width_proxy_share=None,
        compute_tok_s=None,
        wan20_tok_s=None,
        no_credit_tok_s=None,
        width_stress_tok_s=None,
    )
    if not parts:
        need(family == "qwen15", "unexpected missing prices")
        return result
    need(family != "qwen15", "unvalidated Orin Qwen1.5 pricing")
    plan = gsm.role_mapping(family, method)
    for p in parts:
        need(
            (p["family"], p["task"], p["method"]) == (family, task, method)
            and (p["board"], p["model"]) == plan[p["runtime_role"]],
            "role mismatch",
        )
    for role in plan:
        need(
            math.isclose(
                sum(p["estimated_calls"] for p in parts if p["runtime_role"] == role),
                r[role + "_calls"],
            ),
            "role call mismatch",
        )
    end, edge = (
        sum(p["dest_s"] for p in parts if p["board"] == b) for b in ("orin", "4090")
    )
    old, stress, calls = (
        sum(p[k] for p in parts)
        for k in ("old_credit_s", "stress_s", "estimated_calls")
    )
    new = end + edge
    need(0 < old < min(base, wall - r["comm_s"] - r["queue_s"]), "invalid A800 debit")
    need(
        end > 0 and (edge > 0) == (method == "cee") and stress + 1e-8 >= new,
        "migration mismatch",
    )
    delta = new - old
    shape = (
        "dssd_wire_dsd_prices"
        if method == "dssd"
        else "gsm8k_warm79"
        if method == "cee"
        else "gsm8k_warm7"
    )
    result.update(
        status="conditional" if task == "gsm8k" else "conditional_cross_task",
        shape_source=shape,
        orin_s=end,
        rtx4090_s=edge,
        old_credit_s=old,
        delta_s=delta,
        clipped_share=sum(p["clipped"] for p in parts) / calls,
        width_proxy_share=sum(p["width_proxy"] for p in parts) / calls,
        compute_tok_s=n / (base + delta),
        wan20_tok_s=n / (wall + delta),
        no_credit_tok_s=n / (wall + new),
        width_stress_tok_s=n / (wall + stress - old),
    )
    return result


def dominates(a, b, speed="wan20_tok_s", *, work=True):
    """Strict Pareto: no worse on all included axes and better on at least one."""

    def objectives(r):
        return (-r[speed], r["wan_B_per_tok"]) + (
            (r["est_GFLOP_per_token"],) if work else ()
        )

    x, y = objectives(a), objectives(b)
    return x != y and all(i <= j for i, j in zip(x, y, strict=True))


def compare(rows):
    """Never rank a panel with missing methods, or compare across tasks."""
    panels = defaultdict(dict)
    for r in rows:
        group = panels[r["family"], r["task"]]
        need(r["method"] not in group, "duplicate method")
        group[r["method"]] = r
    for group in panels.values():
        need(set(group) == set(METHODS), "partial panel")
        available = [r for r in group.values() if r["wan20_tok_s"] is not None]
        need(len(available) in (0, len(METHODS)), "partial coverage")
        cee = group["cee"]
        for r in group.values():
            for field, speed, work in [
                ("frontier_2d", SPEEDS[0], False),
                ("frontier_3d", SPEEDS[0], True),
                ("frontier_3d_no_credit", SPEEDS[1], True),
                ("frontier_3d_width_stress", SPEEDS[2], True),
            ]:
                r[field] = (
                    not any(dominates(a, r, speed, work=work) for a in available)
                    if available
                    else None
                )
            if r is cee:
                continue
            gains = [100 * (cee[s] / r[s] - 1) if available else None for s in SPEEDS]
            wire, work = (
                100 * (1 - cee[k] / r[k])
                for k in ("wan_B_per_tok", "est_GFLOP_per_token")
            )
            yield dict(
                family=r["family"],
                task=r["task"],
                baseline=r["method"],
                status=r["status"],
                same_a800_uuid=cee["a800_uuid"] == r["a800_uuid"],
                cee_wan20_gain_pct=gains[0],
                cee_wan_B_saved_pct=wire,
                cee_work_saved_pct=work,
                cee_no_credit_gain_pct=gains[1],
                cee_width_stress_gain_pct=gains[2],
                cee_dominates_3d=dominates(cee, r) if available else None,
                cee_all_ge_1pct=min(gains[0], wire, work) >= 1 if available else None,
            )


def build(dest):
    details = {}

    def collect(r, files):
        details[r["config_id"]] = features(r, files)

    native = source.build(on_cell=collect)
    need(
        source.render(native) == (source.CSV.read_bytes(), source.SHA.read_bytes()),
        "stale main20 inputs",
    )
    gsm.SOURCES.clear()
    gsm.track(source.CSV)
    anchors = gsm.Anchors(gsm.D, main20=True)
    need(
        len(anchors.cells) == 168
        and {r["board"] for r in anchors.cells} == {"orin", "4090"},
        "incomplete or incompatible calibration",
    )
    profiles = {
        (f, m): prices(f, m, anchors) for f in ("llama", "qwen3") for m in source.PRIOR
    }
    # The pre-existing frozen inventory binds the GSM8K shapes and board grids;
    # qwen3_boards pins the later files; main20_source pins clean arm evidence.
    pins = json.loads((gsm.HERE / "tables/input_sha256.json").read_bytes())
    sources = {**gsm.SOURCES, **anchors.sources}
    for path, digest in sources.items():
        if (
            "live_collection_20261211/" not in path
            and path != source.CSV.relative_to(gsm.ROOT).as_posix()
        ):
            need(pins.get(path) == digest, f"changed calibration or trace: {path}")
    rows, operations = [], []
    for r in native:
        parts = (
            []
            if r["family"] == "qwen15"
            else list(transfer(r, *details[r["config_id"]], profiles, anchors))
        )
        operations.extend(parts)
        rows.append(substitute(r, parts))
    pairs = list(compare(rows))
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in [
        ("estimates", rows),
        ("roles", operations),
        ("pairs", pairs),
        ("calibration", anchors.cells),
    ]:
        gsm.csvout(dest / (name + ".csv"), data)
    (dest / "input_sha256.json").write_text(
        json.dumps(sources, sort_keys=True, indent=2) + "\n"
    )
    estimated = sum(r["wan20_tok_s"] is not None for r in rows)
    print(
        f"{len(rows)} native A800 rows; {estimated} "
        "conditional Orin / RTX 4090 / A800 estimates; no Qwen1.5 imputation."
    )
    return rows
