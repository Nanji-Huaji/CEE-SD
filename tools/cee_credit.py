"""Reward committed output and price complete rounds in Qwen1.5 training only."""

import math
from dataclasses import dataclass

import numpy as np

COMMITTED = "committed_mixed"
FULL_MIXED = "full_mixed"


def compute_costs(profile):
    """Require seconds per forward for all four operations, without a speed prior."""
    if not isinstance(profile, dict):
        raise ValueError("Expected a JSON object with per-forward compute costs")
    prices = {}
    for role in ("little", "draft", "draft_verify", "target"):
        price = profile.get(role)
        if type(price) not in (int, float) or not math.isfinite(price) or price <= 0:
            raise ValueError(f"Expected finite positive seconds for {role}")
        prices[role] = price
    return prices


@dataclass
class Decision:
    state: np.ndarray
    action: int
    reward: float
    reply_cost: float = 0.0


def _take(policy, reward, reply_cost=0.0):
    state, action = policy.last_state_seq, policy.last_action
    if state is None or action is None or policy.last_reward is not None:
        raise RuntimeError("Expected one fresh decision per policy per round")
    if not np.isfinite(state).all() or not math.isfinite(reward + reply_cost):
        raise ValueError("Non-finite RL transition")
    # Don't let select_config() or save() also store a same-round transition.
    policy.last_state_seq = policy.last_action = None
    return Decision(state, action, reward, reply_cost)


def _learn(agent, episode, *, current_reply):
    # Thresholds act next round. Only a joint Main action also sets this
    # reply's k, so it counts even on the last round and on full acceptance.
    count = len(episode) if current_reply else len(episode) - 1
    for i in range(count):
        step = episode[i]
        reward = -step.reply_cost
        next_state = step.state
        if i + 1 < len(episode):
            following = episode[i + 1]
            next_state = following.state
            reward += following.reward + following.reply_cost
        agent.store_transition(
            step.state, step.action, reward, next_state, done=i + 1 == count
        )
        agent.update()


class RoundCredit:
    """Price actual per-round transfers without moving decisions or changing the wire.

    Main sees both links, Little its local link only. These are two objectives,
    not additive costs. With fixed k, each threshold pays for the complete
    following round and the first round is audit-only. A joint Main action
    instead pays for its own reply payload, including in the first round.
    """

    def __init__(self, main, little, *, mode=COMMITTED):
        if mode not in (COMMITTED, FULL_MIXED):
            raise ValueError(f"Unknown round credit: {mode}")
        self.mode = mode
        for policy in (main, little):
            cfg = policy.reward_shaper.cfg
            if (
                policy.frozen
                or policy.gamma_dim != 1
                or not policy.arp_summary
                or cfg.mode != "lagrangian"
                or cfg.lam <= 0
                or cfg.compute_mode != "model"
                or not cfg.charge_queue
            ):
                raise ValueError(
                    "Expected trainable summary agents with fixed time price and queue"
                )
        self.main, self.little = main, little
        self.learn_k = len(main.topk_candidates) > 1
        self.outer, self.inner = [], []
        self.totals = dict(
            main_bytes=0,
            main_comm_s=0.0,
            little_bytes=0,
            little_comm_s=0.0,
            reply_k_bytes=0,
            reply_k_tx_s=0.0,
        )
        if mode == COMMITTED:
            if compute_costs(main.reward_shaper.cfg.compute_cost_s) != compute_costs(
                little.reward_shaper.cfg.compute_cost_s
            ):
                raise ValueError("Expected matching compute costs for both agents")
            self.totals.update(
                committed_tokens=0,
                little_committed_tokens=0,
                main_compute_s=0.0,
                little_compute_s=0.0,
            )

    def settle(
        self,
        comm,
        n_little,
        accepted_little,
        n_draft,
        accepted_main,
        reply_bytes,
        queue_s,
        *,
        committed=None,
    ):
        """Settle after the last downlink and EOS/length clipping, before stopping."""
        if self.mode == COMMITTED and (
            type(committed) is not int or not 1 <= committed <= accepted_main + 1
        ):
            raise ValueError("Expected the number of committed output tokens")
        n = len(self.outer) + 1
        size = comm.pending_bytes("edge_cloud")
        if (
            not comm.coalesce_rounds
            or comm.bw_model != "fluid"
            or not comm.use_stochastic
            or not comm.trace_data
            or not 0 <= reply_bytes < size
        ):
            raise ValueError("Expected a pending per-round WAN20 fluid transfer")
        # The probability values selected by k_out are the last bytes on WAN.
        # Measure the marginal drain time, not q/B times the whole transfer:
        # bandwidth can change between the prefix and the tail. No extra NTT.
        if reply_bytes:
            prefix_s, _ = comm._drain_time_edge_cloud(
                size - reply_bytes, comm._trace_time_s
            )
        comm.flush_round()
        wan, local = comm.stats["edge_cloud"], comm.stats["edge_end"]
        if (
            len(wan) != n
            or len(local) != n + 1
            or local[0]["round_idx"] is not None
            or wan[-1]["round_idx"] != n
            or local[-1]["round_idx"] != n
        ):
            raise RuntimeError(
                "Expected the prompt and exactly one flush per link per round"
            )
        reply_s = wan[-1]["tx_time"] - prefix_s if reply_bytes else 0.0
        if reply_s < 0:
            raise RuntimeError("Negative reply time")
        # The end-to-edge prompt is flushed separately by the first set_round.
        ee = local if n == 1 else local[-1:]
        ee_s = sum(x["transfer_time"] for x in ee)
        ee_bytes = sum(x["data_size_bytes"] for x in ee)
        main_s = ee_s + wan[-1]["transfer_time"]
        main_bytes = ee_bytes + size
        for key, value in dict(
            main_bytes=main_bytes,
            main_comm_s=main_s,
            little_bytes=ee_bytes,
            little_comm_s=ee_s,
            reply_k_bytes=reply_bytes,
            reply_k_tx_s=reply_s,
        ).items():
            self.totals[key] += value
        local_counts = {"little": n_little}
        if self.mode == COMMITTED:
            # Standard CEE always runs one batched Draft verification. Only
            # Little's accepted prefix can survive both checks and truncation;
            # the Target correction/bonus belongs to Main alone.
            local_counts["draft_verify"] = 1
            inner_useful = min(accepted_little, accepted_main, committed)
            outer_useful = committed
            outer_window = accepted_little + 1 + n_draft + 1
        else:
            # Historical full_mixed fixed only the communication cutpoint.
            inner_useful = accepted_little
            outer_useful = accepted_main
            outer_window = n_draft
        little = self.little.compute_reward(
            accepted=inner_useful,
            generated=n_little,
            compute_s=0.0,
            forward_counts=local_counts,
            comm_s=ee_s,
            transferred_bytes=ee_bytes,
        )
        main = self.main.compute_reward(
            accepted=outer_useful,
            generated=outer_window,
            compute_s=0.0,
            forward_counts={**local_counts, "draft": n_draft, "target": 1},
            comm_s=main_s,
            transferred_bytes=main_bytes,
            queue_s=queue_s,
        )
        if self.mode == COMMITTED:
            self.totals["committed_tokens"] += outer_useful
            self.totals["little_committed_tokens"] += inner_useful
            self.totals["main_compute_s"] += self.main.last_reward_components[
                "compute_s"
            ]
            self.totals["little_compute_s"] += self.little.last_reward_components[
                "compute_s"
            ]
        charge = 0.0
        if self.learn_k:
            cfg = self.main.reward_shaper.cfg
            charge = cfg.lam * (reply_s + cfg.byte_price_s_per_mb * reply_bytes / 1e6)
        self.outer.append(_take(self.main, main, charge))
        self.inner.append(_take(self.little, little))

    def learn(self):
        if not self.outer or len(self.outer) != len(self.inner):
            raise RuntimeError("Missing or already learned episode")
        _learn(self.main.agent, self.outer, current_reply=self.learn_k)
        _learn(self.little.agent, self.inner, current_reply=False)
        self.outer.clear()
        self.inner.clear()
