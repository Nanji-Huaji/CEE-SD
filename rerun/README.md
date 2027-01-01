# Three-tier speculative decoding on emulated devices

Greedy decoding with an end, an edge and a cloud model, next to two-tier baselines, with pre-drafting during cloud
verification. Compute is measured; the network is emulated. A complete trace can be re-timed for other devices.
Independent of the rest of this repository.

| File | Content |
|---|---|
| `core.py` | decoding loop, rolling-back KV cache, network, cloud process |
| `clock.py` | re-timing of traces, simulation from recorded continuations, frontier margin |
| `model.py`, `_weights.py` | Qwen2 / Llama runner on one or several GPUs, original AWQ GEMM tensors, GPU checks |
| `config.py`, `models.json` | model families, devices, EOS IDs |
| `download.py`, `get_awq_op.sh` | ModelScope download, AWQ operator from the vLLM 0.9.2 wheel (x86_64 only) |
| `prompts.py`, `prompts.json` | 120 prompts: 8 dev and 32 test each from GSM8K, HumanEval, MT-Bench |
| `steptime.py` | time of one model call by width, on any device |
| `collect.py`, `plan.py`, `run.py`, `analyze.py` | the experiment, below |

## Setup

```sh
pip install torch==2.7.0 transformers==4.53.2 accelerate numpy scipy safetensors pytest   # Python >= 3.10
export SD_MODEL_ROOT=~/sd-exp/models SD_AWQ_LIB=~/sd-exp/lib/_C.abi3.so SD_RUNS=~/sd-exp/runs   # the defaults
./get_awq_op.sh && python download.py tiny
python -m pytest tests                 # model tests skip without a GPU or the tiny models
python tests/smoke_gpu.py              # all policies with real models, about 10 GB of GPU memory
```

## Experiment

For one family, here `qwen25` with everything measured on one kind of GPU called `a800`, the cloud model on card 0 and the rest on card 1:

```sh
export SD_LIMIT=160                    # output limit; the default, and the same in every step
T=$SD_RUNS/times; M=$SD_MODEL_ROOT
python download.py qwen25              # about 60 GB
# 1. call times, each model on the card it will use; the last one is the small drafter on the edge and the end device
CUDA_VISIBLE_DEVICES=0 python steptime.py --folder $M/Qwen2.5-72B-Instruct-AWQ --kind awq  --what verify --device-name a800 --out $T/a800-Qwen2.5-72B-Instruct-AWQ-verify.json
CUDA_VISIBLE_DEVICES=1 python steptime.py --folder $M/Qwen2.5-7B-Instruct      --kind bf16 --what draft  --device-name a800 --out $T/a800-Qwen2.5-7B-Instruct-draft.json
CUDA_VISIBLE_DEVICES=1 python steptime.py --folder $M/Qwen2.5-7B-Instruct      --kind bf16 --what check  --device-name a800 --out $T/a800-Qwen2.5-7B-Instruct-check.json
CUDA_VISIBLE_DEVICES=1 python steptime.py --folder $M/Qwen2.5-1.5B-Instruct    --kind bf16 --what draft  --device-name a800 --out $T/a800-Qwen2.5-1.5B-Instruct-draft.json
# 2. recordings; only targets needs the cloud model
python collect.py qwen25 targets
python collect.py qwen25 rays --role edge; python collect.py qwen25 rays --role end
# 3. choices, on development prompts only; the plan is then frozen
python plan.py qwen25 screen --devices cloud=a800,edge=a800,end=a800
python collect.py qwen25 traces --from screen.json --split dev
python plan.py qwen25 freeze
python collect.py qwen25 traces --split test
# 4. measured run on the test prompts; can be interrupted and continued, but groups cannot be added later under the same tag
python run.py qwen25 main --groups main,nopre --native a800 --incloud
python analyze.py qwen25 main --groups main,nopre
# 5. replay: full two-tier menu, ablation, device and network sweeps; then the decision
python analyze.py qwen25 --replay
python analyze.py qwen25 main --decide
```

Before the full run, go through all steps once with `--first 4` (and `--partial` for analyze) in another `SD_RUNS` directory: this
checks memory, both cards and the in-cloud drafter. Look at the verify curve after step 1: if it jumps at some width, blocks
above it are not worth sending, and the caps in `plan.py` (at most 15 tokens) may have to change before step 3.

Other devices: measure the same call times there, save them under that device's name, and make a plan with, say,
`--devices cloud=a800,edge=spark,end=orin --screen screen-spark.json`. `run.py` then paces those tiers to the recorded times.

## Accounting

- Costs per output token: latency, time of the cloud model, time of the edge models. Times are those of synchronised calls, as a
  client sees them, including pacing. Prefill is recorded but not included.
- The frontier margin is how much worse the best mixture of two-tier policies is on its worst resource. The claim for the primary
  policy needs a 5th bootstrap percentile above 0 both against the measured baselines and, by replay, against the full two-tier menu;
  the plan holds the complete rule and `--decide` applies it.
- Ablation and sweeps are replays, not measurements, unless their group is in `--groups`.
- Greedy text can differ between methods only where two tokens are numerically tied; every output is checked against the cloud model.
- Records carry the identity of their prompt, target, model, role and policy. A mismatch stops the program.

Not run yet: loading over two physical GPUs, and the 70B-110B weights (their configs and indexes were checked).
