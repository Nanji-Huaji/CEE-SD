"""WAN20 bills for one serial greedy request, fixed or prearranged routes.

The honest budget models BF16 wire probabilities (2 B throughout), not tensor
storage: the first Little prefill can actually promote a proposal to FP32.
Fixed k applies to both the residual indices and the reply probabilities.

For IDs, assume one reliable ordered stream per hop, no retry,
no concurrency. Request/round identity is implicit. Each prompt (including
plan), proposal or commit has a 16 B header: four uint32 fields for prefix
length, accepted count after truncation, ID count and type/route/finish flags.
IDs are int64 in both modes. The next proposal acknowledges the last commit.
"""

from collections.abc import Callable
from statistics import fmean

from src.communication import CommunicationSimulator, TransferUnit

QUEUE_S = 0.05
_ROUTES = ("full", "end_cloud", "edge_cloud")


def _validate_rounds(fixed_route, prompt_len, rounds):
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("Expected a nonempty list of rounds")
    counts = {"inner", "inner_accepted", "outer", "outer_accepted", "committed"}
    fields = counts if fixed_route is not None else counts | {"route", "catchup"}
    prefix = prompt_len
    for i, row in enumerate(rounds, 1):
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError(f"round {i}: missing or unexpected fields")
        route = fixed_route
        if route is None:
            route, catchup = row["route"], row["catchup"]
            if not isinstance(route, str) or route not in _ROUTES:
                raise ValueError(f"round {i}: unknown route {route}")
            if not isinstance(catchup, dict) or any(
                not isinstance(key, str) or type(n) is not int or n < 0
                for key, n in catchup.items()
            ):
                raise ValueError(f"round {i}: expected nonnegative catchup counts")
        if any(type(row[k]) is not int or not 0 <= row[k] < 2**32 for k in counts):
            raise ValueError(f"round {i}: expected uint32 counts")
        inner, kept = row["inner"], row["inner_accepted"]
        outer, accepted = row["outer"], row["outer_accepted"]
        if route == "full":
            if inner == 0 or kept > inner or outer < kept + 1:
                raise ValueError(f"round {i}: invalid inner decision or forwarding")
        elif inner or kept:
            raise ValueError(f"round {i}: short routes have no inner proposals")
        if outer == 0 or accepted > outer:
            raise ValueError(f"round {i}: invalid outer proposal/acceptance")
        committed = row["committed"]
        if not 1 <= committed <= accepted + 1:
            raise ValueError(f"round {i}: invalid commit length")
        if committed < accepted + 1 and i != len(rounds):
            raise ValueError(f"round {i}: truncated before the last round")
        prefix += committed
        if prefix >= 2**32:
            raise ValueError(f"round {i}: prefix length overflow")


def _honest(route, row, topk):
    def exchange(count, accepted):
        # ID + selected probability; position + correction/bonus ID. On a
        # rejection add indices + tail scalar, then reply metadata + values.
        rejection = 4 * topk + 2 + 6 + 2 * topk if accepted < count else 0
        return 10 * count + 12 + rejection

    wan = exchange(row["outer"], row["outer_accepted"])
    if route == "end_cloud":
        return wan, wan  # The edge forwards both directions unchanged.
    if route == "edge_cloud":
        return 4 + 8 * row["committed"], wan  # Length + all new IDs.
    # Historical CEE sends the forwarded segment separately as well as in
    # the joint proposal; the terminal gets just one final indexed token.
    forwarded = row["inner_accepted"] + 1
    local = exchange(row["inner"], row["inner_accepted"]) + 12
    return local, wan + 8 * forwarded


def _frame(ids):
    return 16 + 8 * ids


def _ids(route, row):
    # A cap or accepted EOS can suppress the extra correction/bonus ID.
    extra = int(row["committed"] > row["outer_accepted"])
    wan = _frame(row["outer"]) + _frame(extra)
    if route == "end_cloud":
        return wan, wan
    # The edge keeps its inner decision private until Target commits. The
    # terminal needs every committed ID, including accepted Draft extensions.
    local = _frame(row["committed"])
    if route == "full":
        local += _frame(row["inner"])
    return local, wan


def bill(
    route: str,
    prompt_len: int,
    rounds: list[dict],
    *,
    mode: str = "honest",
    topk: int = 32,
    offset: int = 0,
    on_settled: Callable[[TransferUnit, TransferUnit, float], object] | None = None,
) -> dict:
    """Bill one nonempty request in bytes and seconds, excluding compute.

    ``offset`` indexes the first WAN sample; reported bandwidth is the
    arithmetic mean of per-round payload rates, excluding NTT and queue.
    First communication includes both prompt hops and excludes queue.
    Optional observer receives copies of each completed round's LAN and WAN
    records plus queue seconds, never the simulator or standalone LAN prompt.
    """
    if route not in _ROUTES:
        raise ValueError(f"Unknown route: {route}")
    return _bill(route, prompt_len, rounds, mode, topk, offset, on_settled)


def bill_plan(
    prompt_len: int,
    rounds: list[dict],
    *,
    mode: str = "ids",
    topk: int = 32,
    offset: int = 0,
    on_settled: Callable[[TransferUnit, TransferUnit, float], object] | None = None,
) -> dict:
    """Bill a prearranged route per round, with the same observer as bill.

    Each row adds route and catchup to the five decision counts. Both peers
    retain the committed token history, so restoring local KV costs compute
    but never a retransmission. The startup plan sets the first route.

    If the next route changes, its 16 B Plan rides on this round's LAN
    reply. The next Proposal header tells the cloud; no extra RTT. Thus
    switch_control_bytes = 16 * changes, already in edge_end_data_bytes.

    IDs use the fixed-route frames unchanged. In honest sensitivity only,
    Full's historical 12 B LAN reply gains 8 * (committed - 1) B for all
    other committed IDs, including on a plan with no route changes.
    """
    return _bill(None, prompt_len, rounds, mode, topk, offset, on_settled)


def _bill(fixed_route, prompt_len, rounds, mode, topk, offset, on_settled):
    if mode not in ("honest", "ids"):
        raise ValueError(f"Unknown mode: {mode}")
    for name, value in (("prompt_len", prompt_len), ("topk", topk)):
        if type(value) is not int or not 0 < value < 2**32:
            raise ValueError(f"{name} must be a positive uint32")
    _validate_rounds(fixed_route, prompt_len, rounds)
    sim = CommunicationSimulator(
        bandwidth_edge_cloud=20,
        bandwidth_edge_end=563,
        bandwidth_cloud_end=20,
        ntt_ms_edge_end=0.317,
        ntt_ms_edge_cloud=50,
        use_stochastic=True,
        mode="static",
        bw_model="fluid",
        min_bandwidth_mbps=2,
    )
    if type(offset) is not int or not 0 <= offset < len(sim.trace_data):
        raise ValueError(f"offset must index one of {len(sim.trace_data)} samples")
    # Rotate samples so both the simulator's trace cursor and its fluid
    # clock start at the same sample, without touching its private clock.
    sim.trace_data = sim.trace_data[offset:] + sim.trace_data[:offset]
    sim.coalesce_rounds = True
    # As in CEE, the prompt precedes local round 1; its WAN copy shares
    # round 1's single exchange. Neither local time nor queue advances WAN.
    prompt = _frame(prompt_len) if mode == "ids" else 8 * prompt_len
    sim.simulate_transfer(prompt, "edge_end")
    control_bytes = 0
    for i, row in enumerate(rounds, 1):
        sim.set_round(i)
        route = fixed_route if fixed_route is not None else row["route"]
        local, wan = _ids(route, row) if mode == "ids" else _honest(route, row, topk)
        if fixed_route is None:
            if mode == "honest" and route == "full":
                local += 8 * (row["committed"] - 1)
            if i < len(rounds) and rounds[i]["route"] != route:
                plan = _frame(0)
                local += plan
                control_bytes += plan
        sim.simulate_transfer(local, "edge_end")
        sim.simulate_transfer(wan + (prompt if i == 1 else 0), "edge_cloud")
        sim.flush_round()
        if sim.ntt_edge_cloud_ms != 50:
            raise RuntimeError("WAN20 requires 50 ms NTT; disable the ping trace")
        if i == 1:
            first = sim.edge_end_comm_time + sim.edge_cloud_comm_time
        if on_settled is not None:
            on_settled(
                sim.stats["edge_end"][-1].copy(),
                sim.stats["edge_cloud"][-1].copy(),
                QUEUE_S,
            )
    result = {
        "edge_end_data_bytes": int(sim.edge_end_data),
        "edge_cloud_data_bytes": int(sim.edge_cloud_data),
        "edge_end_comm_time": sim.edge_end_comm_time,
        "edge_cloud_comm_time": sim.edge_cloud_comm_time,
        "queuing_time": QUEUE_S * len(rounds),
        "first_communication_time": first,
        "bandwidth_mbps_mean": fmean(sim.edge_cloud_bandwidth_history),
    }
    if fixed_route is None:
        result["switch_control_bytes"] = control_bytes
    return result
