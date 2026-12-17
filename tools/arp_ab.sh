#!/usr/bin/env bash
# From repo root: CUDA_VISIBLE_DEVICES=0 bash tools/arp_ab.sh
set -euo pipefail
py=${PYTHON:-.venv/bin/python}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
unset ARP_FIT_TRACE ARP_CALIB_TRACE ARP_CALIB_MAP COMM_TRACE TOPK_TRACE APPEND_TRACE CACHE_CHECK_TRACE
unset RL_ACTION_TRACE RL_REWARD_TRACE RL_VERIFY_TRACE RL_ACC_PROB_TRACE
unset DUODEC_DEBUG_CEE_TRANSFER DUODEC_DEBUG_SD_ALIGNMENT DUODEC_DEBUG_NUMERICS

config=configs/arp/llama-gsm8k-demo.json
heads=src/SpecDec_pp/checkpoints/acc_head
main=checkpoints/rl/main/tiny-llama-1.1b--to--llama-2-13b/latest.pth
little=checkpoints/rl/little/llama-68m--to--tiny-llama-1.1b/latest.pth
for file in "$config" "$main" "$little"; do
  [[ -s $file ]] || { echo "Missing: $file" >&2; exit 1; }
done
mkdir -p exp
out=$(mktemp -d "$PWD/exp/arp_ab.XXXXXXXX")
echo "Results: $out"

# On the 1,319-row test split, seed 1241 (32) avoids all 80 trace rows (1234).
run() {
  "$py" eval/eval_gsm8k.py --exp_name "$out/$1" --arp_predictor "$2" \
    --eval_mode adaptive_tridecoding --protocol honest \
    --temp 0 --seed 1234 --random_sample --sample_seed 1241 --eval_data_num 32 \
    --num_shots 3 --num_samples_per_task 1 --max_tokens 128 --gamma 3 --gamma1 16 --gamma2 16 \
    --edge_end_bandwidth 563 --edge_cloud_bandwidth 20 --cloud_end_bandwidth 20 \
    --min_bandwidth_mbps 2 --comm_bw_model fluid --comm_trace_mode static \
    --state_bw_scaling log --state_latency_scaling centi \
    --ntt_ms_edge_cloud 50 --ntt_ms_edge_end 0.317 --batch_delay 0.05 --transfer_top_k 300 \
    --small_draft_threshold 0.6 --draft_target_threshold 0.7 --uncertainty_threshold 0.8 \
    --little_model llama-68m --draft_model tiny-llama-1.1b --target_model llama-2-13b \
    --model_source local --model_dtype bf16 --use_cuda_graph \
    --little_quantization none --draft_quantization none --target_quantization none \
    --small_draft_acc_head_path "$heads/llama-68m--to--tiny-llama-1.1b/exp-weight6-layer3" \
    --draft_target_acc_head_path "$heads/tiny-llama-1.1b--to--llama-2-13b/exp-weight6-layer3" \
    --use_rl_adapter --disable_rl_update --main_rl_path "$main" --main_rl_best_path "$main" \
    --little_rl_path "$little" --little_rl_best_path "$little"
}
run head head
run demo "$config"

"$py" - "$out" <<'PY' | tee "$out/summary.txt"
import json, sys
from pathlib import Path

def report(arm):
    base = Path(sys.argv[1]) / arm / 'adaptive_tridecoding_gsm8k'
    m = json.loads(base.with_name(base.name + '_metrics.json').read_text())
    rows = list(map(json.loads, base.with_suffix('.jsonl').read_text().splitlines()))
    if len(rows) != 32:
        raise SystemExit(f'{arm}: expected 32 questions, found {len(rows)}')
    elapsed = sum(r['time'] for r in rows)
    tokens = sum(len(r['gen_ids']) for r in rows)
    print(f"{arm}: tokens={tokens} modeled TPS={m['throughput']:.3f} wall={m['wall_time']:.3f}s "
          f"compute={m['computation_time']:.3f}s comm={m['communication_time']:.3f}s "
          f"queue={m['queuing_time']:.3f}s target_rounds={m['target_forward_times']} "
          f"little accepted/proposed={m['little_accepted_tokens']}/{m['little_generated_tokens']} "
          f"outer accepted/proposed={m['draft_accepted_tokens']}/{m['draft_generated_tokens']} "
          f"measured decode={elapsed:.3f}s TPS={tokens/elapsed:.3f}")
    return rows

a, b = report('head'), report('demo')
if [r['question'] for r in a] != [r['question'] for r in b]:
    raise SystemExit('Question order differs')
diff = [i for i, (x, y) in enumerate(zip(a, b)) if x['gen_ids'] != y['gen_ids']]
print(f'Identical gen_ids: {32-len(diff)}/32; differing rows (0-based): {diff}')
sys.exit(bool(diff))
PY
