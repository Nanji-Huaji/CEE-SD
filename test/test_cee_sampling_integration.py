"""CPU end-to-end sampling ARP -> threshold-only DDQNs -> committed credit."""

from collections import Counter
from functools import partial
import json
from pathlib import Path

import pytest
import torch

from src.adapter import DecodingAdapter
from src.arp_predictor import model_pair
from src.baselines import runtime
from src.sampling_arp import FEATURES, FORMAT, SamplingPredictor
from test_cee_token_match_law import decoder  # noqa: F401
from tools.cee_temperature import TEMPS, configure, curriculum, old


def test_balanced_mixture():
    t = curriculum(400)
    assert t == curriculum(400)
    for i in range(0, 400, 50):
        assert Counter(t[i:i+50]) == dict.fromkeys(TEMPS, 10)


def test_full_policy_path_uses_filter_entropy_and_committed_credit(tmp_path, decoder, monkeypatch):
    args, _ = configure(tmp_path, 'fixed', 'shared_match', .7)
    stages = {}
    for role in ('little', 'draft'):
        a, b = model_pair(args, role)
        stages[role] = dict(proposer=a, verifier=b, bias=.1, weights=dict.fromkeys(FEATURES, .01),
                            temperatures=list(TEMPS))
    config = dict(format=FORMAT, verification='shared_match', top_k=0, top_p=0, stages=stages)
    predictor = tmp_path / 'sampling.json'
    predictor.write_text(json.dumps(config))
    args, _ = configure(tmp_path, 'train', 'shared_match', .7, predictor=predictor)
    args.use_cuda_graph = False
    args.disable_eos_stop = True
    args.max_tokens = 16
    args.rl_batch_size = 2
    args.probe_cache_max_length = 96
    decoder.args = args
    monkeypatch.setattr(runtime, 'RLNetworkAdapter', partial(runtime.RLNetworkAdapter, device='cpu'))
    main, little = runtime._build_rl_adapters(args)
    decoder.rl_adapter, decoder.little_rl_adapter = main, little
    # The fitted branch never needs to run a trainable CUDA head.
    monkeypatch.setattr(DecodingAdapter, 'device', property(lambda self: torch.device('meta')))
    monkeypatch.setattr(runtime, '_load_acc_head', lambda *a, **kw: None)
    resources = runtime._build_acc_head_resources(args)
    for attr in ('draft_target_adapter', 'small_draft_adapter'):
        adapter = resources[attr]
        assert isinstance(adapter.predictor, SamplingPredictor)
        setattr(decoder, attr, adapter)
    # An unmodified generic eval loop would mis-credit terminal thresholds.
    with pytest.raises(ValueError, match='committed round credit'):
        decoder.adaptive_tridecoding(torch.tensor([[0]]), use_stochastic_comm=True)
    totals = 0
    for temp in (.7, 0., .2):
        args.temp = temp
        credit = old.RoundCredit(main, little)
        assert not credit.learn_k
        output, m = decoder.adaptive_tridecoding(
            torch.tensor([[0]]), use_stochastic_comm=True, _round_credit=credit
        )
        assert output.size(1) == 17
        totals += m['target_forward_times'] - 1
        assert credit.totals['committed_tokens'] == 16
        assert credit.totals['main_bytes'] == m['edge_cloud_data_bytes'] + m['edge_end_data_bytes']
        assert credit.totals['main_comm_s'] == pytest.approx(m['communication_time'])
        for r, p in [('main', main), ('little', little)]:
            assert p.action_dim == len(old.THRESHOLDS[r]) and p.feature_dim == 16
            assert p.state_history[-1][-2] == pytest.approx(temp)
            assert p.state_history[-1][-1] >= 0 if temp else p.state_history[-1][-1] == 0
            assert Path(p.model_path).resolve() == old.checkpoint(tmp_path / 'policies', r)
            assert len(p.agent.memory) == totals
            assert old.verify_checkpoint(p, 0, max(totals - 1, 0), None)['after'] == max(totals - 1, 0)
    # A generic frozen evaluator reuses the decoder across requests. No prior
    # threshold (especially the last action) or state may leak into the first round.
    args.disable_rl_update = True
    args.max_tokens = 1
    main.frozen = little.frozen = True
    first = {}
    predict = DecodingAdapter.predict

    def capture(self, *a, **kw):
        first.setdefault(self, self.threshold)
        return predict(self, *a, **kw)

    monkeypatch.setattr(DecodingAdapter, 'predict', capture)
    decoder.small_draft_adapter.threshold = decoder.draft_target_adapter.threshold = .1
    decoder.adaptive_tridecoding(torch.tensor([[0]]), use_stochastic_comm=True)
    assert first == {decoder.small_draft_adapter: .6, decoder.draft_target_adapter: .7}
    for p in (main, little):
        assert all(not x.any() for x in list(p.state_history)[:-1])
        assert len(p.agent.memory) == totals
    args.cee_verification = 'token_match'
    with pytest.raises(ValueError, match='matching ID-only'):
        runtime._validate_arp_options(args)
