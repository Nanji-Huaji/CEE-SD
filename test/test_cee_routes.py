"""CPU route contracts with the real CEE kernels, KVCacheModel and DynamicCache."""

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig

from src.baselines.cee import CeeSdMixin
from src.baselines.operations import SharedOperations
from src.model_gpu import KVCacheModel
from tools.cee_routes import decode_plan, decode_route

PROMPT = torch.tensor([[2, 0]])
ROUTES = ("full", "end_cloud", "edge_cloud")


class Decoder(CeeSdMixin, SharedOperations):
    vocab_size = 40


class NextToken(torch.nn.Module):
    """Predict n+1 except for scripted divergences; store actual IDs as KV rows."""

    def __init__(self, overrides):
        super().__init__()
        self.config = LlamaConfig(vocab_size=40, num_hidden_layers=1)
        table = torch.eye(40).roll(1, dims=1)
        for token, replacement in overrides.items():
            table[token].zero_()[replacement] = 1
        self.lookup = torch.nn.Embedding.from_pretrained(table)
        self.calls = []

    def get_input_embeddings(self):
        return self.lookup

    def forward(self, input_ids, past_key_values, **kwargs):
        self.calls.append(input_ids.tolist()[0])
        kv = input_ids[:, None, :, None].float()
        past_key_values.update(kv, kv, 0)
        return SimpleNamespace(
            logits=self.lookup(input_ids),
            past_key_values=past_key_values,
            hidden_states=None,
        )


def request_caches(budget, eos, overrides):
    decoder = Decoder()
    decoder.args = SimpleNamespace(
        temp=0, max_tokens=budget, transfer_top_k=32, disable_eos_stop=False
    )
    decoder.tokenizer = SimpleNamespace(eos_token_id=eos)
    caches = {
        role: KVCacheModel(NextToken(overrides.get(role, {})), temperature=0, top_k=32)
        for role in ("little", "draft", "target")
    }
    return decoder, caches


def run(route, budget, eos=39, *, events=None, **overrides):
    decoder, caches = request_caches(budget, eos, overrides)
    target = caches["target"]
    first = []

    def on_sync(role, phase):
        events.append((role, phase, caches[role].current_length))

    decode = decode_route if isinstance(route, str) else decode_plan
    output, rounds = decode(
        decoder,
        PROMPT,
        caches,
        route,
        on_first=lambda: first.append(target.current_length),
        **({"on_sync": on_sync} if events is not None else {}),
    )
    ids = output[:, PROMPT.size(1) :]
    assert torch.equal(output[:, : PROMPT.size(1)], PROMPT)
    assert first == [PROMPT.size(1) + rounds[0]["committed"] - 1]
    assert sum(r["committed"] for r in rounds) == ids.size(1)
    assert target.current_length == output.size(1) - 1
    assert torch.equal(target.logits_history[:, PROMPT.size(1) - 1 :].argmax(-1), ids)
    for cache in caches.values():
        if cache.current_length:
            assert cache.current_length <= target.current_length
            keys = cache._past_key_values.layers[0].keys.flatten()
            assert keys.tolist() == output[0, : cache.current_length].tolist()
    return ids.tolist()[0], rounds, caches


@pytest.mark.parametrize("route", ROUTES)
def test_full_windows_including_last_round_and_unfed_bonus(route):
    ids, rounds, caches = run(route, 13)
    assert ids == list(range(1, 14))
    inner, outer = (5, 11) if route == "full" else (0, 5)
    assert rounds == [
        dict(
            inner=inner,
            inner_accepted=inner,
            outer=outer,
            outer_accepted=outer,
            committed=committed,
        )
        for committed in ([12, 1] if inner else [6, 6, 1])
    ]
    target_calls = caches["target"]._model.calls
    assert target_calls[1][0] == outer + 1  # previous unforwarded target bonus
    if route != "full":
        inactive = "draft" if route == "end_cloud" else "little"
        assert not caches[inactive]._model.calls


@pytest.mark.parametrize("route", ROUTES)
def test_target_rejects_first_candidate_and_overwrites_stale_suffix(route):
    ids, rounds, caches = run(route, 4, eos=17, little={0: 17}, draft={0: 17})
    assert ids == [1, 2, 3, 4]  # rejected inner EOS must not stop the route
    assert [r["outer_accepted"] for r in rounds] == [0, 11 if route == "full" else 5]
    assert [r["committed"] for r in rounds] == [1, 3]
    assert caches["target"]._model.calls[1][0] == 1


@pytest.mark.parametrize("accepted", [0, 2])
def test_draft_corrects_little_before_extending(accepted):
    ids, rounds, _ = run("full", 3, little={accepted: 21})
    assert ids == [1, 2, 3]
    assert rounds == [
        dict(
            inner=5,
            inner_accepted=accepted,
            outer=accepted + 6,
            outer_accepted=accepted + 6,
            committed=3,
        )
    ]


def test_target_rejects_draft_bonus_with_eos_correction():
    ids, rounds, _ = run("full", 13, eos=6, draft={5: 23})
    assert ids == [1, 2, 3, 4, 5, 6]
    assert rounds == [
        dict(inner=5, inner_accepted=5, outer=11, outer_accepted=5, committed=6)
    ]


@pytest.mark.parametrize("route", ROUTES)
def test_mid_window_eos_keeps_verdict_and_crops_all_caches(route):
    ids, rounds, _ = run(route, 13, eos=2)
    assert ids == [1, 2]  # the EOS in the prompt itself must be ignored
    assert len(rounds) == 1 and rounds[0]["committed"] == 2
    assert rounds[0]["outer_accepted"] == (11 if route == "full" else 5)


@pytest.mark.parametrize(
    "before,after,cold",
    [
        ("full", "end_cloud", None),
        ("full", "edge_cloud", None),
        ("end_cloud", "full", "draft"),
        ("end_cloud", "edge_cloud", "draft"),
        ("edge_cloud", "full", "little"),
        ("edge_cloud", "end_cloud", "little"),
    ],
)
def test_switch_and_hold_last_route(before, after, cold):
    events = []
    ids, rounds, caches = run((before, after), 19, events=events)
    assert ids == list(range(1, 20))
    assert [r["route"] for r in rounds] == [before] + [after] * (len(rounds) - 1)
    assert [r["outer"] for r in rounds] == [
        11 if r["route"] == "full" else 5 for r in rounds
    ]
    assert rounds[0]["catchup"] == {}
    assert all(not r["catchup"] for r in rounds[2:])
    if cold:
        # Cold start: sync the prompt and six committed IDs before proposing.
        assert rounds[1]["catchup"] == {cold: 8}
        assert events == [(cold, "start", 0), (cold, "end", 8)]
        assert caches[cold]._model.calls[0] == [2, 0, 1, 2, 3, 4, 5, 6]
    else:
        assert rounds[1]["catchup"] == {} and not events


@pytest.mark.parametrize(
    "pause,role,first_missing",
    [("end_cloud", "draft", 11), ("edge_cloud", "little", 5)],
)
def test_long_pause_resumes_from_real_kv_endpoint_without_callback(
    pause, role, first_missing
):
    plan = ("full", pause, pause, pause, "full")
    ids, rounds, caches = run(plan, 32)
    assert ids == list(range(1, 33))
    assert [r["committed"] for r in rounds] == [12, 6, 6, 6, 2]
    # Even before pausing, Draft had not consumed 11 or 12; Little stopped at 4.
    suffix = list(range(first_missing, 31))
    assert [r["catchup"] for r in rounds] == [{}, {}, {}, {}, {role: len(suffix)}]
    assert suffix in caches[role]._model.calls


def test_aba_after_rejected_eos_replays_correction_then_stops_on_target_eos():
    events = []
    ids, rounds, caches = run(
        ("end_cloud", "edge_cloud", "end_cloud", "full"),
        budget=20,
        eos=17,
        events=events,
        little={0: 17},
        target={7: 17},
    )
    assert ids == [1, 2, 3, 4, 5, 6, 7, 17]
    assert [r["outer_accepted"] for r in rounds] == [0, 5, 0]
    assert [r["catchup"] for r in rounds] == [{}, {"draft": 3}, {"little": 7}]
    assert events == [
        ("draft", "start", 0),
        ("draft", "end", 3),
        ("little", "start", 2),
        ("little", "end", 9),
    ]
    assert caches["draft"]._model.calls[0] == [2, 0, 1]
    assert caches["little"]._model.calls[5] == list(range(1, 8))


@pytest.mark.parametrize("plan", [(), ["full"], ("full", "unknown"), (None,)])
def test_rejects_invalid_plan_even_if_first_round_would_finish(plan):
    with pytest.raises(ValueError, match="route"):
        run(plan, budget=1)


@pytest.mark.parametrize("shared", [True, False])
def test_cannot_resume_another_requests_kv_or_share_kv_between_roles(shared):
    decoder, caches = request_caches(8, 39, {})
    if shared:
        caches["draft"] = caches["little"]
    else:
        caches["draft"].forward_context(torch.tensor([[5, 6]]))
    with pytest.raises(ValueError, match="cache"):
        decode_plan(decoder, PROMPT, caches, ("end_cloud", "edge_cloud"))
    assert not caches["target"]._model.calls
