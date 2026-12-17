"""Guard the 7B-only teacher-forcing and first-difference controls."""

import pytest
import torch

from tools.cee_route_audit import audit, replay


class Cache:
    """An intentionally shape-sensitive verifier which records all its inputs."""

    def __init__(self):
        self.calls = []

    def reset_for_new_sample(self):
        self.current_length = 0
        self.logits_history = torch.zeros(1, 20, 10)
        self.calls.append([])

    def forward_context(self, x):
        n = x.size(1)
        self.calls[-1].append(x[0, self.current_length :].tolist())
        for i in range(self.current_length, n):
            # A large verification block changes the answer at position 3.
            token = i + 1 + int(i == 3 and n >= 7)
            self.logits_history[0, i].zero_()[token] = 1
        self.current_length = n

    def rollback(self, end):
        self.current_length = end


X = torch.tensor([[8, 9]])
ROUNDS = [dict(outer=4, committed=1), dict(outer=2, committed=3)]


def test_replay_preserves_forward_width_and_never_feeds_the_fork():
    cache = Cache()
    logits = replay(cache, X, [2, 3, 4, 5], ROUNDS, fill=0)
    assert logits.argmax(-1).tolist() == [2, 3, 4, 5]
    assert cache.calls[-1] == [[8, 9, 0, 0, 0, 0], [2, 3, 4]]
    replay(cache, X, [2, 3, 4, 5], ROUNDS, fill=1, stop_at=2)
    assert cache.calls[-1] == [[8, 9, 1, 1, 1, 1], [2, 3, 1]]
    assert cache.current_length == 4
    replay(cache, X, [2, 3, 4, 5], ROUNDS, fill=1, stop_at=0)
    assert cache.calls[-1] == [[8, 9, 1, 1, 1, 1]]


def test_agreement_replay_and_one_fresh_common_prefill():
    cache = Cache()
    row = dict(index=757, route="end_cloud", gen_ids=[2, 3, 4, 5], rounds=ROUNDS)
    assert audit(cache, X, [row]) is None
    other = dict(
        row, route="full", gen_ids=[2, 3, 5, 5], rounds=[dict(outer=6, committed=4)]
    )
    result = audit(cache, X, [row, other])
    assert result["position"] == 2
    assert result["by_route"]["full"] == {"token": 5, "gap": 1}
    assert (
        result["by_route"]["end_cloud"]
        == result["fresh_prefill"]
        == {"token": 4, "gap": 1}
    )
    assert cache.calls[-1] == [[8, 9, 2, 3]]
    with pytest.raises(RuntimeError, match="Verifier replay differs"):
        audit(cache, X, [dict(row, gen_ids=[2, 3, 6, 5])])


@pytest.mark.parametrize("rounds", [ROUNDS[:1], [dict(outer=2, committed=4)]])
def test_reject_bad_log(rounds):
    with pytest.raises(ValueError):
        replay(Cache(), X, [2, 3, 4, 5], rounds, fill=0)
