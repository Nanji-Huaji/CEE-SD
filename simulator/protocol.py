"""Compile static decoding traces into immutable, reusable request programs."""

from dataclasses import dataclass

from tools.ce_arch_cost import widths


@dataclass(frozen=True, slots=True)
class Forward:
    device: str  # end, edge, cloud
    kind: str  # decode or verify; kv == 0 is the first (prefill) call
    kv: int
    q: int
    last: bool = False


@dataclass(frozen=True, slots=True)
class Packet:
    link: str
    size: int
    # Propagation in multiples of the configured round trip; never occupies wire.
    delay: float = 0.5
    deliver: int = 0


@dataclass(frozen=True, slots=True)
class Program:
    arm: str
    index: int
    temp: float
    window: str
    tokens: int
    reserve: int
    steps: tuple[Forward | Packet, ...]
    stream: bool


def compile_trace(row: dict, *, buffer_ar: bool = False,
                  round_windows: list[tuple[int, int]] | None = None) -> Program:
    """Use the exact per-round accept/commit counts, never splice decisions.

    For recomputed E paths a separate width pair is supplied at each round.
    A zero-length tail sends Draft's correction/bonus immediately.

    A streams replies asynchronously, unless buffering for the old additive bill.
    In SD the WAN prompt rides on the first round. The LAN setup exchange is
    separate. F's LAN response includes a full RTT (no proposal from the end).
    """
    arm, w = row["arm"], row["window"]
    if arm not in ("A", "C", "E", "F"):
        raise ValueError("Need an AR or shared-sampling trace")
    if round_windows is None:
        little, draft = widths(arm, w)
    elif (arm != 'E' or not round_windows or len(round_windows) != len(row['trace'])):
        raise ValueError('Need exactly one window pair per E round')
    prefix = row["prompt_len"]
    prompt_bytes = prefix * 8 + (8 if row["temp"] else 0)
    trace, n = row["trace"], len(row["gen_ids"])
    steps: list[Forward | Packet] = []
    add = steps.append
    stream = arm == "A" and not buffer_ar
    # Bound covers the final speculative window even for an early EOS.
    reserve = prefix + 128 + 16
    if arm == "A":
        add(Packet("lan_up", prompt_bytes))
        add(Packet("wan_up", prompt_bytes))
        for j in range(n):
            kv = prefix + j - 1 if j else 0
            add(Forward("cloud", "decode", kv, prefix + j - kv, j == n - 1))
        if buffer_ar:
            add(Packet("wan_down", n * 8))
            add(Packet("lan_down", n * 8, deliver=n))
    else:
        add(Packet("lan_up", prompt_bytes, 1))
        end_kv = edge_kv = cloud_kv = 0
        for r, (inner, outer, accepted, k, _, _) in enumerate(trace):
            final = r == len(trace) - 1
            if round_windows is not None:
                little, draft = round_windows[r]
                if (little < 1 or draft < 0 or not 0 <= inner <= little
                        or outer != inner + 1 + draft or outer > 15
                        or not 0 <= accepted <= outer or not 1 <= k <= accepted + 1
                        or (not final and k != accepted + 1)):
                    raise ValueError('Inconsistent adaptive trace')
            for j in range(little):
                add(Forward("end", "decode", end_kv, prefix + j - end_kv))
                end_kv = prefix + j
            if little:
                add(Packet("lan_up", little * 8))
            if arm == "E":
                add(Forward("edge", "verify", edge_kv, prefix + little - edge_kv))
                # Accept the inner prefix but not the unforwarded correction.
                edge_kv = prefix + inner
                end_kv = min(end_kv, edge_kv)
            start = prefix + outer - draft
            for j in range(draft):
                add(Forward("edge", "decode", edge_kv, start + j - edge_kv))
                edge_kv = start + j
            add(Packet("wan_up", outer * 8 + (0 if r else prompt_bytes)))
            add(Forward("cloud", "verify", cloud_kv, prefix + outer - cloud_kv, final))
            add(Packet("wan_down", 12))
            add(Packet("lan_down", 12 if arm == "C" else 4 + 8 * k,
                       1 if arm == "F" else 0.5, k))
            prefix += k
            cloud_kv = prefix - 1
            # A proposer can be more than one token behind after full acceptance.
            edge_kv = min(edge_kv, cloud_kv)
            end_kv = min(end_kv, cloud_kv)
        if prefix != row["prompt_len"] + n:
            raise ValueError("Trace does not reproduce the generation length")
    return Program(arm, row["index"], row["temp"], w, n, reserve, tuple(steps), stream)
