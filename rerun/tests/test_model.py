"""Run from code with python -m pytest -s tests/test_model.py."""
import gc
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import core
import model
from config import eos_ids, family
from model import FakeRunner, GPUCheck, Runner, place_layers


def test_fake_no_torch():
    subprocess.run([sys.executable, "-S", "-c",
                    "from model import FakeRunner; FakeRunner(10, 1, 1).step([2])"],
                   cwd=CODE, check=True)


def test_fake_contract():
    target = FakeRunner(101, 1, 1)
    draft = FakeRunner(101, 2, 0.7)
    sample = list(range(100))
    tokens, cache = target.step(sample, None, 100, False)
    assert tokens == FakeRunner(101, 3, 1).step(sample, None, 100)[0]
    assert all(a != b for a, b in zip(tokens, FakeRunner(101, 1, 0).step(sample, None, 100)[0]))
    hits = sum(a == b for a, b in zip(tokens, draft.step(sample, None, 100)[0]))
    assert 50 < hits < 90
    assert cache.get_seq_length() == len(sample)
    assert target.check(sample, [tokens[-1]]) == []
    token, margin, entropy = target.step(sample, None, 1, True)[0]
    assert token == tokens[-1] and margin > 0 and entropy > 0
    assert target.check(sample, [(token + 1) % 101]) == [(0, margin)]
    # Earlier history matters even with a long common suffix.
    assert target.step([1] + sample, None, 5)[0] != target.step([2] + sample, None, 5)[0]
    json.dumps(draft.info())


def test_fake_rollback_and_core():
    r = FakeRunner(59, 24, 1)
    node = core.Node(r, "cloud", [])
    node.run([1, 2, 3, 4, 5], 1, "prefill")
    for seq in ([1, 2, 8, 7], [1, 2, 8], [7, 9, 1]):
        assert node.run(seq, 3, "verify") == r.step(seq, None, 3)[0]
        assert node.cache.get_seq_length() == len(seq)
    prompt = [2, 9, 3]
    result = core.cloud_only(r, FakeRunner(59, 3, .7), prompt, 23, (5, 0, 1), (0, 1, 0))
    assert r.check(prompt, result["output"]) == []


def test_placement():
    assert place_layers([7, 1, 1, 1], [8, 4]) == [1, 4]
    assert place_layers([7, 1, 1, 1], [8, 4], 2) == [2, 4]
    assert place_layers([2, 5, 2, 6, 3], [7, 8, 9], [2, 3]) == [2, 3, 5]
    with pytest.raises(MemoryError):
        place_layers([1, 5, 2], [4, 4])
    with pytest.raises(MemoryError):
        place_layers([7, 1, 1, 1], [8, 4], 3)
    with pytest.raises(ValueError):
        place_layers([1, 2, 3], [6, 6, 6], [2, 1])


def test_placement_against_all_cuts():
    rng = random.Random(42)
    for _ in range(250):
        n = rng.randint(1, 9)
        sizes = [rng.randint(1, 9) for _ in range(n)]
        free = [rng.randint(1, 25) for _ in range(rng.randint(1, min(n, 4)))]

        def cost(ends):
            return max(sum(sizes[a:b]) / cap for a, b, cap in zip([0] + ends, ends, free))

        optimum = min(cost([*cuts, n]) for cuts in itertools.combinations(range(1, n), len(free)-1))
        if optimum <= 1:
            assert cost(place_layers(sizes, free)) == optimum
        else:
            with pytest.raises(MemoryError):
                place_layers(sizes, free)


def test_process_query_unsupported(monkeypatch):
    guard = GPUCheck.__new__(GPUCheck)
    guard.cards = [{"device": 7, "uuid": "GPU-A"}]
    monkeypatch.setattr(model, "_smi", lambda _: [["Not Supported"]])
    assert "unavailable" in guard.check()[0]["process_query"]


def test_eos(tmp_path):
    (tmp_path / "config.json").write_text('{"eos_token_id": 5}')
    assert eos_ids(tmp_path) == (5,)
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [3, 4]}')
    assert eos_ids(tmp_path) == (3, 4)


def llama_config():
    transformers = pytest.importorskip("transformers")
    return transformers.LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256,
                                    num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4)


def test_random_llama(tmp_path):
    cfg = llama_config()
    import torch
    from transformers import LlamaForCausalLM
    import _weights as w
    net = LlamaForCausalLM(cfg).bfloat16().eval()
    net.save_pretrained(tmp_path)
    # Loading BF16 weights regenerates the non-persistent rotary frequencies in FP32.
    net = LlamaForCausalLM.from_pretrained(tmp_path, torch_dtype=torch.bfloat16,
                                          attn_implementation="sdpa", local_files_only=True)
    restored = w.skeleton(tmp_path, "bf16")
    w.materialize(restored, tmp_path, w.checkpoint(tmp_path, restored), [torch.device("cpu")] * 3)
    ids = torch.tensor([[3, 4, 8]])
    torch.testing.assert_close(net(ids).logits, restored(ids).logits)


def test_damaged_awq_index(tmp_path):
    cfg = llama_config()
    import _weights as w
    cfg.quantization_config = dict(bits=4, group_size=128, zero_point=True, version="gemm",
                                   quant_method="awq", modules_to_not_convert=["model.layers.1", "k_proj"])
    cfg.save_pretrained(tmp_path)
    net = w.skeleton(tmp_path, "awq")
    mapping = dict.fromkeys(net.state_dict(), "shard.safetensors")
    assert sum(k.endswith(".qweight") for k in mapping) == 12
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps(dict(weight_map=mapping)))
    assert w.checkpoint(tmp_path, net) == mapping
    path.write_text(json.dumps(dict(weight_map=mapping, metadata={"total_size": 0})))
    with pytest.raises(ValueError, match="total_size"):
        w.checkpoint(tmp_path, net)
    del mapping["model.norm.weight"]
    path.write_text(json.dumps(dict(weight_map=mapping)))
    with pytest.raises(ValueError, match="model.norm.weight"):
        w.checkpoint(tmp_path, net)
    del mapping["model.layers.0.self_attn.q_proj.qweight"]
    path.write_text(json.dumps(dict(weight_map=mapping)))
    with pytest.raises(ValueError, match="expected 12"):
        w.checkpoint(tmp_path, net)


@pytest.mark.parametrize("damage", ["shape", "dtype", "name"])
def test_damaged_shard(tmp_path, damage):
    cfg = llama_config()
    import torch
    from safetensors.torch import save_file
    import _weights as w
    cfg.save_pretrained(tmp_path)
    net = w.skeleton(tmp_path, "bf16")
    tensors = {k: torch.zeros_like(t, device="cpu") for k, t in net.state_dict().items()}
    mapping = dict.fromkeys(tensors, "shard.safetensors")
    key = "model.norm.weight"
    if damage == "shape":
        tensors[key] = tensors[key][1:]
    elif damage == "dtype":
        tensors[key] = tensors[key].float()
    else:
        del tensors[key]
    save_file(tensors, tmp_path / "shard.safetensors")
    with pytest.raises(ValueError, match="Tensor names" if damage == "name" else key):
        w.materialize(net, tmp_path, mapping, [torch.device("cpu")] * 3)


@pytest.fixture(scope="module", params=["cloud", "edge", "end"])
def real(request):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    spec = family("tiny")[request.param]
    if not (spec["folder"] / "config.json").exists() or not any(spec["folder"].glob("*.safetensors")):
        pytest.skip(f"{spec['id']} not downloaded")
    runner = Runner(spec, 0)
    yield runner
    del runner
    gc.collect()
    torch.cuda.empty_cache()


# Tokenized "The capital of France is" for the tiny family.
PROMPT = [785, 6722, 315, 9625, 374]


def test_load_and_features(real):
    import torch
    facts = real.info()
    json.dumps(facts, allow_nan=False)
    print(facts["id"], facts["audit"])
    real.guard.check()
    if facts["kind"] == "awq":
        assert set(real.audit) == {0, facts["layers"] - 1}
        for errors in real.audit.values():
            assert errors["dequant_rel"] < .006 and errors["gemm_rel"] < .012
        assert len(real.step((PROMPT * 52)[:256])[0]) == 1
    with torch.inference_mode():
        z = real.net(torch.tensor([PROMPT], device=real.devices[0]),
                     logits_to_keep=1).logits[0, -1].float()
        top = z.topk(2).values
        lp = z.log_softmax(-1)
        expected = [z.argmax().item(), (top[0] - top[1]).item(), -(lp.exp() * lp).sum().item()]
    for _ in range(2):                                                         # launched, then replayed
        got = real.step(PROMPT, None, 1, True)[0]
        assert got[0] == expected[0] and got[1:] == pytest.approx(expected[1:], abs=.13)    # one step of a BF16 logit


def test_greedy(real):
    out, cache = real.step(PROMPT)
    times = []
    for _ in range(40):
        start = time.perf_counter()
        token, cache = real.step(out[-1:], cache, 1, False)
        times.append(1000 * (time.perf_counter() - start))
        out.extend(token)
    gaps = real.check(PROMPT, out)
    print(real.info()["id"], "median ms", median(times[8:]), "gaps", gaps)
    assert all(0 <= gap <= .125 for _, gap in gaps)
    wrong = out[:-1] + [(out[-1] + 1) % real.net.config.vocab_size]
    assert real.check(PROMPT, wrong)[-1][0] == len(out) - 1


def test_block_after_crop(real, monkeypatch):
    suffix = [12095, 13, 576, 6722]
    fresh = real.step(PROMPT + suffix, None, len(suffix))[0]
    for manual in (False, True):
        if manual:
            # Exercise boundary and mask logic on one card. No inter-GPU transfer here.
            n = len(real.net.model.layers)
            monkeypatch.setattr(real, "devices", real.devices * 2)
            monkeypatch.setattr(real, "ends", [n // 2, n])
        _, cache = real.step(PROMPT + [7, 8, 9])
        cache.crop(len(PROMPT))
        assert real.graphed != manual and cache.get_seq_length() == len(PROMPT)
        got, cache = real.step(suffix, cache, len(suffix), False)
        assert got == fresh
        assert cache.get_seq_length() == len(PROMPT + suffix)
        cache.crop(0)
        assert real.step(PROMPT + suffix, cache, len(suffix))[0] == fresh


def test_graphs(real, monkeypatch):
    """A replayed pass gives exactly what the same launched pass gives, in any order of widths, and ignores what was rolled back."""
    text = (PROMPT * 60)[:250]
    calls = [(w, feats, past) for w in (1, 2, 5, 9, 24) for feats in (True, False) for past in (40, 200)]
    random.Random(42).shuffle(calls)
    real.warm()
    assert len(real.graphs) == 2 * real.WIDTH
    used = dict(real.graphs)

    def results():
        _, cache = real.step(text)
        out = []
        for w, feats, past in calls:
            cache = cache.prefix(past)
            out.append(real.step(text[past:past + w], cache, 1 if feats else max(1, w - 1), feats)[0])
            assert cache.get_seq_length() == past + w
            real.step([9] * 7, cache, 1, True)                                 # a wrong draft
            real.step(text[past + w:past + w + 7], cache.prefix(past + w))
            cache = real.step(text)[1]
        return out

    replayed = results()
    assert all(real.graphs[k] is v for k, v in used.items())
    monkeypatch.setattr(real, "WIDTH", 0)
    monkeypatch.setattr(real, "graphs", {})
    assert results() == replayed and not real.graphs
    cache = real.step(PROMPT)[1]
    real.step(PROMPT)
    with pytest.raises(RuntimeError, match="another sequence"):
        real.step([7], cache)
    with pytest.raises(ValueError, match="SD_CACHE"):
        real.step([7] * (real.CACHE + 1))


@pytest.mark.parametrize("status,partial", [(200, True), (206, True), (200, False)])
def test_download_resume(tmp_path, monkeypatch, status, partial):
    import io
    import download
    path = tmp_path / "model.safetensors"
    (tmp_path / "model.safetensors.part").write_bytes(b"abc")

    def response(request, timeout):
        assert request.get_header("Range") == "bytes=3-"
        data = io.BytesIO(b"def" if partial else b"abcdef")
        data.status = status
        data.headers = {"Content-Range": "bytes 3-5/6"} if partial else {}
        return data

    monkeypatch.setattr(download, "urlopen", response)
    download.fetch((dict(folder=tmp_path, id="test"), path.name, {"Size": 6}))
    assert path.read_bytes() == b"abcdef"


def test_guard_attribution(monkeypatch):
    import os
    import subprocess
    import model
    guard = object.__new__(model.GPUCheck)
    guard.cards = [dict(device=0, uuid="GPU-a")]
    child = subprocess.Popen(["sleep", "20"])
    other = subprocess.Popen(["sleep", "20"], start_new_session=True)
    try:
        jobs = [["GPU-a", str(os.getpid())], ["GPU-a", str(child.pid)], ["GPU-b", str(other.pid)]]
        monkeypatch.setattr(model, "_smi", lambda q: jobs)
        assert guard.check()[0]["process_query"] == "ok"
        jobs.append(["GPU-a", "99999999"])
        assert "99999999" in guard.check()[0]["process_query"]
        jobs.append(["GPU-a", str(other.pid)])
        with pytest.raises(RuntimeError, match=str(other.pid)):
            guard.check()
    finally:
        child.kill(); other.kill(); child.wait(); other.wait()
