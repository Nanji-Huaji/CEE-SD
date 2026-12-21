"""Iteration-level, non-preemptive DES. Time is continuous, in milliseconds."""

import heapq
import math
import random
from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import count

from .pricing import SinglePrices
from .protocol import Forward, Packet, Program


@dataclass(frozen=True)
class Config:
    # Closed: fixed number of outstanding users. Open: fresh independent ends.
    users: int = 1
    rate: float = 0.0  # aggregate Poisson requests/s, zero selects closed loop
    requests: int = 144
    warmup: int = 0
    seed: int = 1234
    edges: int = 1
    batch: int = 1
    batch_tokens: int = 1024
    # Capacity after weights/workspaces, in KV token slots per device.
    edge_kv: int = 65536
    cloud_kv: int = 65536
    lan_mbps: float = 563.0
    wan_mbps: float = 20.0
    lan_rtt: float = 0.317
    wan_rtt: float = 50.0

    def __post_init__(self):
        for name in ("users", "requests", "edges", "batch", "batch_tokens",
                     "edge_kv", "cloud_kv", "warmup"):
            v = getattr(self, name)
            if type(v) is not int or v < (0 if name == "warmup" else 1):
                raise ValueError(f"Invalid {name}")
        for v in (self.rate, self.lan_rtt, self.wan_rtt, self.lan_mbps, self.wan_mbps):
            if v < 0 or not math.isfinite(v):
                raise ValueError("Invalid arrival rate or link parameter")
        if not self.lan_mbps or not self.wan_mbps:
            raise ValueError("Links need positive bandwidth")
        if self.rate and (self.warmup or self.users != 1):
            raise ValueError("Poisson uses independent users and drains all arrivals")


@dataclass(slots=True)
class Request:
    rid: int
    user: int
    edge: int
    plan: Program
    arrival: float
    pos: int = 0
    ready: float = 0.0
    first: float | None = None
    delivered: int = 0
    finish: float = 0.0
    end_ms: float = 0.0
    edge_ms: float = 0.0
    cloud_ms: float = 0.0
    edge_wait: float = 0.0
    cloud_wait: float = 0.0
    kv_wait: float = 0.0  # subset of device wait
    link_wait: float = 0.0
    wire_ms: float = 0.0  # additive demand, may overlap in streaming AR
    lan_bytes: int = 0
    wan_bytes: int = 0

    @property
    def op(self) -> Forward:
        return self.plan.steps[self.pos - 1]

    @property
    def latency(self):
        return self.finish - self.arrival


@dataclass
class Device:
    capacity: int
    queue: deque = field(default_factory=deque)
    admission: deque = field(default_factory=deque)
    used: int = 0
    peak: int = 0
    busy: bool = False
    until: float = 0.0
    scheduled: float = 0.0
    histogram: Counter = field(default_factory=Counter)
    mixed: int = 0

    def admit(self, now):
        # Reserve a whole sequence before prefill; no eviction or mid-sequence
        # allocation deadlock. Residents can bypass unadmitted new requests.
        while self.admission:
            req = self.admission[0]
            if self.used + req.plan.reserve > self.capacity:
                break
            self.used += req.plan.reserve
            self.peak = max(self.peak, self.used)
            req.kv_wait += now - req.ready
            self.queue.append(self.admission.popleft())

    def release(self, req):
        self.used -= req.plan.reserve
        if self.used < 0:
            raise RuntimeError("KV reservation underflow")

    def busy_ms(self, now):
        return self.scheduled - max(0.0, self.until - now)


@dataclass
class Result:
    completed: list[Request]
    tokens_in_window: int
    start: float
    stop: float
    devices: dict[str, Device]
    busy_ms: dict[str, float]
    backlog: int
    last_arrival: float
    # Completion counts for the open arrival period (before drain).
    served_before_drain: int
    timeline: list


class Engine:
    """One independent FIFO lane per (edge, link, direction), one shared cloud.

    Iterations use FIFO by ready time. A continuing request goes back to the
    queue after each forward. Process every event at a timestamp before batching.
    """

    def __init__(self, plans: list[Program], cfg: Config, prices: SinglePrices,
                 *, record=False):
        if not plans or cfg.batch > prices.max_batch:
            raise ValueError("Missing request programs or batch exceeds LUT")
        self.cfg, self.prices, self.plans = cfg, prices, plans
        self.timeline = [] if record else None
        self.events = []
        self.seq = count()
        self.now = self.start = self.last_arrival = 0.0
        self.finished = []
        self.sent = self.backlog = self.served = self.tokens = 0
        self.order, self.arrivals = random.Random(cfg.seed), random.Random(cfg.seed + 1)
        self.deck = []
        self.lanes = {}
        self.devices = {f"edge{i}": Device(cfg.edge_kv) for i in range(cfg.edges)}
        self.devices["cloud"] = Device(cfg.cloud_kv)
        self.baseline = {k: 0.0 for k in self.devices}
        self.dirty = set()

    def schedule(self, time, callback, *args):
        heapq.heappush(self.events, (time, next(self.seq), callback, args))

    def arrive(self, user):
        if not self.deck:
            self.deck = self.plans.copy()
            self.order.shuffle(self.deck)
        req = Request(self.sent, user, user % self.cfg.edges, self.deck.pop(), self.now)
        self.sent += 1
        self.last_arrival = self.now
        if self.cfg.rate:
            if self.sent < self.cfg.requests:
                dt = self.arrivals.expovariate(self.cfg.rate) * 1000
                self.schedule(self.now + dt, self.arrive, self.sent)
            else:
                self.served = len(self.finished)
                self.backlog = self.sent - self.served
        self.advance(req)

    def advance(self, req):
        op = req.plan.steps[req.pos]
        req.pos += 1
        if isinstance(op, Packet):
            # The edge learns of EOS or exhaustion only after the target reply.
            confirmed = op.link == "wan_down" and req.plan.arm in ("E", "F")
            self.send(req, op, self.confirmed if confirmed else self.received)
        elif op.device == "end":
            # At most one outstanding request per private end device.
            req.end_ms += self.prices.end_ms
            self.schedule(self.now + self.prices.end_ms, self.advance, req)
        else:
            key = "cloud" if op.device == "cloud" else f"edge{req.edge}"
            dev = self.devices[key]
            req.ready = self.now
            if not op.kv:
                if req.plan.reserve > dev.capacity:
                    raise ValueError(f"{key} KV pool cannot hold one request")
                dev.admission.append(req)
                dev.admit(self.now)
            else:
                dev.queue.append(req)
            self.dirty.add(key)

    def send(self, req, packet, callback):
        cfg = self.cfg
        lane = req.edge, packet.link
        lan = packet.link.startswith("lan")
        if lan:
            req.lan_bytes += packet.size
            bw, rtt = cfg.lan_mbps, cfg.lan_rtt
        else:
            req.wan_bytes += packet.size
            bw, rtt = cfg.wan_mbps, cfg.wan_rtt
        begin = max(self.now, self.lanes.get(lane, 0))
        serial = packet.size * 0.008 / bw
        propagation = rtt * packet.delay
        # Only serialization occupies this direction. Packets propagate in flight.
        self.lanes[lane] = begin + serial
        req.link_wait += begin - self.now
        req.wire_ms += serial + propagation
        self.schedule(begin + serial + propagation, callback, req, packet.deliver)

    def stream_lan(self, req, n):
        self.send(req, Packet("lan_down", 8, deliver=n), self.received)

    def confirmed(self, req, n):
        # Only the LAN delivery remains after the terminal WAN confirmation.
        if req.pos + 1 == len(req.plan.steps):
            key = f"edge{req.edge}"
            self.devices[key].release(req)
            self.devices[key].admit(self.now)
            self.dirty.add(key)
        self.received(req, n)

    def received(self, req, n):
        if n:
            if req.first is None:
                req.first = self.now
            req.delivered += n
            self.tokens += n
            if req.delivered == req.plan.tokens:
                if req.pos != len(req.plan.steps):
                    raise RuntimeError("Unexpected early completion")
                self.complete(req)
                return
        if not req.plan.stream or not n:
            self.advance(req)

    def dispatch(self, name):
        dev = self.devices[name]
        if dev.busy or not dev.queue:
            return
        first = dev.queue.popleft()
        batch = [first]
        op = first.op
        width = self.prices.width(op)
        kv = op.kv
        if width > self.cfg.batch_tokens:
            raise ValueError("One forward exceeds the batch token budget")
        # Prefill is isolated. Pad short, mixed decode/verify rows to the
        # widest query and longest context. Never wait for a batch to fill.
        if kv:
            while dev.queue and len(batch) < self.cfg.batch:
                nxt = dev.queue[0].op
                if not nxt.kv:
                    break
                q = max(width, self.prices.width(nxt))
                if q * (len(batch) + 1) > self.cfg.batch_tokens:
                    break
                width, kv = q, max(kv, nxt.kv)
                batch.append(dev.queue.popleft())
        b = len(batch)
        ms = self.prices.latency(op, b, kv, width)
        if not 0 < ms < math.inf:
            raise ValueError("Forward cost must be finite and positive")
        dev.busy = True
        dev.until = self.now + ms
        dev.scheduled += ms
        dev.histogram[b] += 1
        if b > 1 and any(r.op.kind != op.kind for r in batch):
            dev.mixed += 1
        for req in batch:
            if name == "cloud":
                req.cloud_wait += self.now - req.ready
                req.cloud_ms += ms
            else:
                req.edge_wait += self.now - req.ready
                req.edge_ms += ms
        if self.timeline is not None:
            ids = tuple(r.rid for r in batch)
            self.timeline.append((self.now, dev.until, name, ids, kv, width))
        self.schedule(dev.until, self.gpu_done, name, batch)

    def gpu_done(self, name, batch):
        dev = self.devices[name]
        dev.busy = False
        self.dirty.add(name)
        for req in batch:
            if req.op.last:
                dev.release(req)
            if req.plan.stream:
                # One RPC: don't block the next AR step on the return path.
                self.send(req, Packet("wan_down", 8, deliver=1), self.stream_lan)
                if req.op.last:
                    continue
            self.advance(req)
        dev.admit(self.now)

    def complete(self, req):
        req.finish = self.now
        self.finished.append(req)

    def begin_measurement(self):
        self.start = self.now
        self.tokens = 0
        for name, dev in self.devices.items():
            self.baseline[name] = dev.busy_ms(self.now)
            dev.histogram.clear()
            dev.mixed = 0

    def run(self) -> Result:
        if self.sent:
            raise RuntimeError("An engine is single-use")
        for user in range(self.cfg.users):
            self.schedule(0.0, self.arrive, user)
        skipped = self.cfg.warmup
        while len(self.finished) < skipped + self.cfg.requests:
            if not self.events:
                raise RuntimeError("Deadlock: outstanding requests without events")
            self.now = self.events[0][0]
            before = len(self.finished)
            while self.events and self.events[0][0] == self.now:
                _, _, callback, args = heapq.heappop(self.events)
                callback(*args)
            # Do not split simultaneous deliveries, even across separate links.
            # Closed-loop warmup and measured counts are minimums in a tie.
            if before < skipped <= len(self.finished):
                skipped = len(self.finished)
                self.begin_measurement()
            if len(self.finished) >= skipped + self.cfg.requests:
                break
            if not self.cfg.rate and before < len(self.finished):
                for req in self.finished[before:]:
                    self.arrive(req.user)
            for name in sorted(self.dirty):
                self.dispatch(name)
            self.dirty.clear()
        busy = {
            k: d.busy_ms(self.now) - self.baseline[k] for k, d in self.devices.items()
        }
        if any(not -1e-6 <= t <= self.now - self.start + 1e-6 for t in busy.values()):
            raise RuntimeError("GPU oversubscription")
        if self.cfg.rate and any(d.used for d in self.devices.values()):
            raise RuntimeError("Open-loop drain left resident KV")
        return Result(
            self.finished[skipped:], self.tokens, self.start, self.now,
            self.devices, busy, self.backlog, self.last_arrival,
            self.served, self.timeline or [],
        )
