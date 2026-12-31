# Three-tier speculative decoding on emulated devices

Greedy decoding with an end, an edge and a cloud model, next to two-tier baselines, with pre-drafting during cloud
verification. Compute is measured; the network is emulated. A recorded trace can be re-timed for other devices.
Independent of the rest of this repository.

| File | Content |
|---|---|
| `core.py` | decoding loop, rolling-back KV cache, network, cloud process |
| `clock.py` | re-timing of traces, simulation from recorded continuations, frontier margin |
| `model.py`, `_weights.py` | Qwen2 / Llama runner on one or several GPUs, original AWQ GEMM tensors, GPU checks |
| `config.py`, `models.json` | model families, devices, EOS IDs |
| `download.py`, `get_awq_op.sh` | ModelScope download, AWQ operator from the vLLM 0.9.2 wheel (x86_64 only) |

```sh
pip install torch==2.7.0 transformers==4.53.2 accelerate numpy scipy safetensors pytest   # Python >= 3.11
export SD_MODEL_ROOT=~/sd-exp/models SD_AWQ_LIB=~/sd-exp/lib/_C.abi3.so                  # the defaults
./get_awq_op.sh && python download.py tiny
python -m pytest tests                 # model tests skip without a GPU or the tiny models
python tests/smoke_gpu.py              # all policies with real models, about 10 GB of GPU memory
```

Not run yet: loading over two physical GPUs, and the 70B-110B weights (their configs and indexes were checked).
Prompt sampling, trace collection, predictor fitting and the experiment runner are still to be added.
