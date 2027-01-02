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
| `collect.py`, `plan.py`, `run.py`, `compose.py`, `analyze.py` | the experiment, below |
| `split.sh` | the experiment on two machines, one command per machine |

## Setup

```sh
# RTX 50 series, RTX PRO Blackwell: pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128   first; the default build has no kernels for them
pip install torch==2.7.0 transformers==4.53.2 accelerate numpy scipy safetensors pytest   # Python >= 3.10
export SD_MODEL_ROOT=~/sd-exp/models SD_AWQ_LIB=~/sd-exp/lib/_C.abi3.so SD_RUNS=~/sd-exp/runs   # the defaults
./get_awq_op.sh && python download.py tiny
python -m pytest tests                 # model tests skip without a GPU or the tiny models
python tests/smoke_gpu.py              # all policies with real models, about 10 GB of GPU memory
```

## Experiment on two machines

The cloud model runs on one machine, the edge and the end model on another, at different times. Every model call is timed where it
belongs; `compose.py` puts the calls and the emulated network on one time line, with overlap and cancellation. The end tier can take
its call times from a third device that only ran `steptime.py`. Copy the contents of `$SD_RUNS` (small JSON files) between the steps.

```sh
export CLOUD=pro6000 EDGE=5090d END=orin BUDGET=cloud=..,edge=..   # BUDGET is optional; see below
./split.sh cloud1 qwen25      # cloud machine: call times, targets
./split.sh end qwen25         # end device: call times
./split.sh edge qwen25        # edge machine: call times, rays, choices (the plan is frozen here), timed traces of all methods
./split.sh cloud2 qwen25      # cloud machine: answers the recorded blocks, timed; decoding inside the cloud
./split.sh report qwen25      # any machine: compose, analyse, replay, decide
```

`download.py qwen25 --roles cloud,end` fetches only what the cloud machine needs, `--roles edge,end` what the edge machine needs.
`FIRST=4` limits every step to four prompts per split; do that once in another `SD_RUNS`. Another edge device needs no new traces, only
its call times and a plan of its own: `plan.py screen --devices cloud=pro6000,edge=spark,end=orin --screen screen-spark.json`, then
`freeze --screen ... --plan plan-spark.json`, traces of policies that are new, `cloud2` with `PLAN=plan-spark.json`, and `compose.py --plan plan-spark.json`. Its edge calls then come from curves.

**Budgets.** `--budget cloud=C,edge=E` is the GPU time a deployment allows per output token, in ms. For a GPU that gives a share `u` of its
time to `n` users who each read `r` tokens per second it is `1000 u / (n r)`. Set it from the scenario before looking at any result: it is frozen with
the plan. The analysis then asks how much slower the quickest two-tier mixture (and the quickest single two-tier policy) is within the same budget;
if the three-tier policy uses more than the budget on the test prompts, the baselines may use as much. A grid of 25 budgets shows where two tiers are enough.

## Experiment on one machine with two cards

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

- Live runs (`run.py`) measure latency; composed runs (`compose.py`) measure every call and compute the time line. Say which one a number is.
  In a composed run the time the program spends between calls is not included, and tiers outside "timed call by call" come from curves.
- On one card every model, in every method, runs short passes as recorded CUDA graphs on a cache of fixed length (`SD_CACHE`, default 640,
  which fits the longest prompt with 160 new tokens). Launched kernel by kernel, a 1.5B step takes 55 ms on a Jetson Orin, of which 50 are
  the CPU; recorded, it takes 25. Call times from before this change (no `cache` in their `info`) must not be mixed with new ones.
  `SD_GRAPH=0` launches as before, for comparison. A model over several cards is always launched.
- Costs per output token: latency, time of the cloud model, time of the edge models. Times are those of synchronised calls, as a
  client sees them, including pacing. Prefill is recorded but not included.
- The frontier margin is how much worse the best mixture of two-tier policies is on its worst resource. The claim for the primary
  policy needs a 5th bootstrap percentile above 0 both against the measured baselines and, by replay, against the full two-tier menu;
  the plan holds the complete rule and `--decide` applies it.
- Ablation and sweeps are replays, not measurements, unless their group is in `--groups`.
- Greedy text can differ between methods only where two tokens are numerically tied; every output is checked against the cloud model.
- Records carry the identity of their prompt, target, model, role and policy. A mismatch stops the program.

Check of the composed latency with the `tiny` family (4 prompts, 21 policies, everything on one RTX 3090): the live run was 0.1-3.7% slower
(median 2.1%), part of it because overlapping calls share the card in the live run.

Not run yet: loading over two physical GPUs, and the 70B-110B weights (their configs and indexes were checked).
