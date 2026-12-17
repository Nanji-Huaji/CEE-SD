"""Use real CPU attention and cache rollback, without needing model downloads."""

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.baselines.cee import CeeSdMixin
from src.baselines.operations import SharedOperations
from src.model_gpu import KVCacheModel
from tools.ce_arch import audit_target, decode
from tools.ce_arch_cost import AR_S, COST, GRID, counters, price, select, widths


class Decoder(CeeSdMixin, SharedOperations):
    vocab_size = 40

    def __init__(self, t):
        self.args = SimpleNamespace(temp=t, max_tokens=35, disable_eos_stop=True)
        self.tokenizer = SimpleNamespace(eos_token_id=39)
        cfg = Qwen2Config(vocab_size=40, hidden_size=16, intermediate_size=32,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        self.models = {r: Qwen2ForCausalLM(cfg).eval() for r in ('little', 'draft', 'target')}

    def run(self, arm, w, x, seed):
        caches = {role: KVCacheModel(model, temperature=self.args.temp, top_p=0,
                                   top_k=32 if role != 'target' and arm in 'BD' else 0)
                  for role, model in self.models.items()}
        torch.random.default_generator.manual_seed(seed)
        seq, steps = decode(self, x, caches, arm, w)
        ids = seq[0, x.size(1):].tolist()
        for role, active in zip(caches, (*widths(arm, w), 1), strict=True):
            c = caches[role]
            assert bool(c.current_length) == bool(active)
            if active:
                assert c.current_length <= seq.size(1)-1
                fresh = c._model(seq[:, :c.current_length], use_cache=False).logits
                torch.testing.assert_close(c.logits_history, fresh, atol=1e-5, rtol=1e-4)
        assert caches['target'].current_length == seq.size(1)-1
        if not self.args.temp or arm in 'ACEF':
            audit_target(caches['target'], x.size(1), ids, seed, self.args.temp)
        trace = [list(map(int, r)) for r in steps]
        record = dict(arm=arm, window=w, temp=self.args.temp, trace=trace,
                      gen_ids=ids, prompt_len=x.size(1))
        counts = counters(record, json.loads(COST.read_bytes()))
        assert counts['rounds'] == len(trace)
        return ids


@pytest.mark.parametrize('temp', [0., .8])
@torch.no_grad()
def test_target_law_and_endpoint(temp):
    x = torch.tensor([[2, 4, 3]])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(513)
        dec = Decoder(temp)
        reference = dec.run('A', 'ar', x, 52)
        for a, w in [('B', '4'), ('C', '7'), ('D', '2+5'), ('E', '1+6'),
                     ('E', '5+7'), ('F', '13')]:
            observed = dec.run(a, w, x, 52)
            if not temp or a in 'CEF':
                assert observed == reference
        dec.args.disable_eos_stop = False
        dec.tokenizer.eos_token_id = reference[5]
        assert dec.run('E', '5+5', x, 52) == reference[:reference.index(reference[5])+1]


def test_protocol_distinguishes_compute_and_wait():
    cost = dict(little=1, draft=2, draft_verify=4, target=8)
    row = dict(arm='C', window='5', trace=[[0, 5, 1, 2, 0, 0], [0, 5, 3, 2, 0, 0]],
               gen_ids=[4]*4, prompt_len=30, temp=.2)
    c = counters(row, cost)
    assert c['compute_s'] == 26
    assert c['wan_bytes'] == c['lan_bytes'] == 8*31+2*(8*5+12)
    e = counters(dict(row, arm='E', window='1+4',
                      trace=[[1, 6, 3, 4, 0, 0]]), cost)
    assert e['compute_s'] == 21 and e['lan_bytes'] == 8*31+8+4+32
    assert e['wan_bytes'] == 8*31+48+12
    a = counters(dict(row, arm='A', window='ar', trace=[[0, 0, 0, 1, 0, 0]]*4), cost)
    assert a['compute_s'] == 4*AR_S
    assert price(a, 'b20-n50-q50')['wait_s'] == .1
    assert price(c, 'b20-n50-q50')['wait_s'] == .2
    d = counters(dict(row, arm='D', window='1+4', trace=[[1, 6, 3, 4, 32, 194]]), cost)
    assert d['wan_bytes'] == e['wan_bytes']-8+6*4+194*8
    with pytest.raises(ValueError):
        counters(dict(row, trace=[[0, 5, 5, 2, 0, 0]]*2), cost)


def test_validation_only():
    valid = [dict(split='valid', prompt_id='p', seed=0, index=2, arm='C', window=w,
                  trace=[[0, int(w), 1, 2, 0, 0]], gen_ids=[4, 3], prompt_len=50, temp=.8)
             for w in GRID['C']]
    cost = json.loads(COST.read_bytes())
    assert set(d['C'] for d in select(valid, 'C', cost).values()) == {'1'}
    with pytest.raises(ValueError, match='cannot see test'):
        select([dict(valid[0], split='test')], 'C', cost)
    with pytest.raises(ValueError, match='Unpaired'):
        select(valid[1:], 'C', cost)
