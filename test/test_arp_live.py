"""Online decisions must not change shared-serving or trace semantics."""
from dataclasses import replace

import pytest

from simulator.arp_live import simulate
from simulator.engine import Config, Engine
from simulator.experiment import summarize
from simulator.protocol import Packet
from simulator.window_rl import Policy, rollout
from simulator.windows import EOS, Paths


class Prices:
    max_batch = 4
    end_ms = .5

    def width(self, op):
        return op.q

    def latency(self, first, batch, kv, q):
        return (4 if first.device == 'edge' else 9) + batch + .01 * kv + .02 * q


def path(index, n, temp):
    target = (*range(n - 1), EOS)
    little, draft = [], []
    for t in range(n):
        # Alternate full matches, a local mismatch, and a Target rollback.
        row = [((target[j] if j < n else 1000), .85) for j in range(t, t + 15)]
        if t % 3 == 1:
            row[0] = (700, .2)
        draft.append(tuple(row))
        if t % 3 == 2:
            row[0] = (800, .3)
        little.append(tuple(row[:5]))
    return Paths(index, 32 + index, temp, target, tuple(little), tuple(draft))


@pytest.mark.parametrize('cfg', [
    Config(requests=5),
    Config(users=12, edges=2, batch=4, requests=17, warmup=5, wan_rtt=0),
    Config(rate=200, batch=4, requests=15, cloud_kv=800),
])
def test_no_queue_features_matches_rollout_and_engine(cfg):
    data = [path(0, 25, 0.), path(1, 33, .8), path(2, 128, 0.)]
    policy = Policy(3, (.6, 0., 0., 0., .8, .36, 0., 0., 0.), True)
    replays = [rollout(p, policy) for p in data]
    expected = Engine([r.plan for r in replays], cfg, Prices()).run()
    result, stats = simulate(data, cfg, Prices(), lambda *args: policy.act(*args[:4]))
    # Include exact programs, not just latency: a KV error could be hidden by padding.
    assert result.completed == expected.completed
    assert summarize(result, cfg, 1000.) == summarize(expected, cfg, 1000.)
    if cfg.users == 1:
        assert result == expected
    else:
        assert any(d.histogram[2] for d in result.devices.values())
    cohort = [replays[r.plan.index] for r in expected.completed]
    for key in ('rounds', 'little', 'tail', 'sent', 'immediate', 'inner'):
        assert stats[key] == sum(getattr(r, key) for r in cohort)


@pytest.mark.parametrize('bottleneck', ['edge', 'cloud'])
def test_only_previous_round_wait_including_admission_reaches_policy(bottleneck):
    # One KV slot: the second arrival can only start service once the first
    # releases it, then has no queue in later rounds. Both use the same Paths.
    cfg = Config(rate=1000, requests=2, edges=1 if bottleneck == 'edge' else 2,
                 **{bottleneck + '_kv': 32 + 128 + 16})
    seen = []

    def act(remaining, little, draft, feedback, ew, cw):
        seen.append((remaining, feedback, ew, cw))
        i = int(little[0][0] == draft[0][0])
        return 1, i, i + 1 + int(ew + cw > 0)

    result, stats = simulate([path(0, 8, 0.)], cfg, Prices(), act)
    first, second = result.completed
    assert first.kv_wait == 0 < second.kv_wait
    assert second.kv_wait == getattr(second, bottleneck + '_wait')
    # Both initial decisions occur before the first verification finishes.
    assert [r for r, *_ in seen] == [128, 128, 125, 122, 125, 121]
    assert [f for _, f, *_ in seen] == pytest.approx([.6, .6, .72, .804, .72, .804])
    assert [(e, c) for _, _, e, c in seen] == (
        [(0., 0.)] * 4 + [(second.edge_wait, second.cloud_wait), (0., 0.)])
    assert stats['tail'] == 1


def test_previous_round_sums_all_edge_forwards_and_uses_partial_acceptance():
    class FixedPrices(Prices):
        end_ms = 1.  # Little's first send follows both prompt uploads.

        def latency(self, first, batch, kv, q):
            return 5. if first.device == 'edge' else 10.

    p = path(0, 6, 0.)
    # Both users get two of the three proposed IDs accepted on the first round.
    p = replace(p, draft=((*p.draft[0][:2], (99, .8)), *p.draft[1:]))
    seen = []

    def act(remaining, little, draft, feedback, ew, cw):
        seen.append((remaining, feedback, ew, cw))
        return 1, 1, 3

    # The 256-byte prompts serialize a millisecond apart. FIFO then alternates
    # verify/decode: user 0 waits 0+5 ms, user 1 waits 4+5 ms. Their cloud
    # arrivals are 5 ms apart with 10 ms service, so only user 1 waits there.
    cfg = Config(users=2, requests=1, lan_mbps=2.048)
    simulate([p], cfg, FixedPrices(), act)
    assert seen[2] == pytest.approx((125, .62, 5., 0.))
    assert seen[3] == pytest.approx((125, .62, 9., 5.))


def test_cloud_feedback_only_increases_wan_down_including_terminal_reply():
    data = [path(0, 18, .8)]
    cfg = Config(requests=1, wan_mbps=1.)
    policy = Policy(2, (.45,) + (0.,) * 8, False)

    def act(*args):
        return policy.act(*args[:4])

    ref, stats = simulate(data, cfg, Prices(), act)
    live, counts = simulate(data, cfg, Prices(), act, feedback_bytes=7)
    assert counts == stats
    before, after = ref.completed[0], live.completed[0]
    assert after.plan.steps == tuple(
        replace(op, size=19) if isinstance(op, Packet) and op.link == 'wan_down' else op
        for op in before.plan.steps)
    assert after.lan_bytes == before.lan_bytes
    assert after.wan_bytes - before.wan_bytes == 7 * stats['rounds']
    assert after.latency - before.latency == pytest.approx(.008 * 7 * stats['rounds'])
    with pytest.raises(ValueError):
        simulate(data, cfg, Prices(), act, feedback_bytes=-1)
