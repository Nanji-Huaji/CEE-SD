"""Offline value of already available Little proposals on old validation paths."""
from dataclasses import replace
from statistics import fmean

from simulator.send_shortcut import width
from simulator.send_value import committed
from simulator.windows import LIMIT


def estimate(paths, policy, threshold, cfg, prices):
    """Mean SKIP minus TAKE ms per eligible prefix, indexed by temperature and l.

    Both actions resume pure F after one round. Assume one missing edge KV token
    at the intervention only; exclude Little wait, asynchronous LAN and queues.
    """
    if policy.dynamic_end:
        raise ValueError('Expected a fixed Little length policy')
    takes = [replace(policy, little=l) for l in (1, 2, 3)]
    samples = {}

    def edge(kv, q):
        return prices.lookup('edge', 'cached', 1, kv, q) + prices.edge_extra

    for path in paths:
        gains = samples.setdefault(path.temp, [[], [], []])
        n = len(path.target)
        skip = [[0.] * 3 for _ in range(n + 1)]  # [prefix][incoming KV gap]
        for t in range(n - 1, 0, -1):
            prefix, remaining = path.prompt_len + t, LIMIT - t
            draft = path.draft[t]
            # SKIP first: one sequential decode gives one immediate output.
            actions = [(0, 0, width(draft, remaining, 10, threshold))]
            actions.extend(p.act(remaining, path.little[t], draft, .6)
                           for p in takes if remaining >= p.little + 2)
            for l, i, m in actions:
                # After i matches and a correction, KV ends at prefix+i.
                tail = sum(edge(prefix + j, 1) for j in range(i, m - 1))
                cloud = prices.lookup('cloud', 'cached', 1, prefix - 1, m + 1)
                wan = cfg.wan_rtt + (8 * m + 12) * .008 / cfg.wan_mbps
                k = committed(path, t, m)
                # Roll back to min(prefix+m-1, prefix+k-1) after the reply.
                next_gap = 2 if k == m + 1 else 1
                rest = tail + cloud + wan + skip[t + k][next_gap]
                if not l:
                    for gap in (1, 2):
                        skip[t][gap] = edge(prefix - gap, gap) + rest
                else:
                    take = edge(prefix - 1, 1 + l) + rest
                    gains[l - 1].append(skip[t][1] - take)
    return {temp: [0., *map(fmean, gains)] for temp, gains in samples.items()}
