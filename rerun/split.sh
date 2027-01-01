#!/usr/bin/env bash
# One half of the experiment per machine: ./split.sh {cloud1|end|edge|cloud2|report} FAMILY        finished work is skipped
# CLOUD, EDGE, END: device names. BUDGET=cloud=..,edge=..  FIRST=n prompts per split. PLAN, TAG, PY optional.
set -euo pipefail
cd "$(dirname "$0")"; step=$1; fam=$2; PY=${PY:-python}; PLAN=${PLAN:-plan.json}; TAG=${TAG:-composed}; G=main,nopre,budget
: "${CLOUD:?}" "${EDGE:?}" "${END:?}"; export SD_RUNS=${SD_RUNS:-$HOME/sd-exp/runs} SD_MODEL_ROOT=${SD_MODEL_ROOT:-$HOME/sd-exp/models}
first=(${FIRST:+--first "$FIRST"}); field() { $PY -c "from config import MODELS; print(MODELS['$fam'].get('$1', {}).get('$2', ''))"; }
curve() { # device role what
    local m k; m=$(field "$2" folder); k=$(field "$2" kind); [[ -z $m ]] && return; local f="$SD_RUNS/times/$1-$m-$3.json"
    [[ -e $f ]] || $PY steptime.py --folder "$SD_MODEL_ROOT/$m" --kind "$k" --what "$3" --device-name "$1" --out "$f"; }
case $step in
cloud1) curve "$CLOUD" cloud verify; curve "$CLOUD" end draft; $PY collect.py "$fam" targets "${first[@]}";;
end) curve "$END" end draft;;
edge)
    for f in "$CLOUD-$(field cloud folder)-verify" "$CLOUD-$(field end folder)-draft" "$END-$(field end folder)-draft"; do
        [[ -e $SD_RUNS/times/$f.json || $f == "$EDGE"-* ]] || { echo "Missing call times: $f.json" >&2; exit 1; }; done
    curve "$EDGE" edge draft; curve "$EDGE" edge check; curve "$EDGE" end draft; curve "$EDGE" extra draft
    for r in edge end extra; do [[ -z $(field $r folder) ]] || $PY collect.py "$fam" rays --role $r "${first[@]}"; done
    if [[ ! -e $SD_RUNS/$fam/$PLAN ]]; then
        $PY plan.py "$fam" screen --devices "cloud=$CLOUD,edge=$EDGE,end=$END" ${BUDGET:+--budget "$BUDGET"} "${first[@]}"
        $PY collect.py "$fam" traces --from screen.json --split dev --device "$EDGE"; $PY plan.py "$fam" freeze --plan "$PLAN"; fi
    $PY collect.py "$fam" traces --from "$PLAN" --split test --all --groups $G --device "$EDGE" "${first[@]}"
    $PY collect.py "$fam" traces --from "$PLAN" --split test --device "$EDGE" "${first[@]}";;   # the ablation, for the replay
cloud2) $PY collect.py "$fam" verify --from "$PLAN" --split test --groups $G --device "$CLOUD" --incloud "${first[@]}";;
report)
    $PY compose.py "$fam" "$TAG" --groups $G --plan "$PLAN" "${first[@]}"
    if [[ -n ${FIRST:-} ]]; then $PY analyze.py "$fam" "$TAG" --groups $G --plan "$PLAN" --partial; exit; fi
    $PY analyze.py "$fam" "$TAG" --groups $G --plan "$PLAN"; $PY analyze.py "$fam" --replay --plan "$PLAN"; $PY analyze.py "$fam" "$TAG" --decide --plan "$PLAN";;
*) echo "Unknown step $step" >&2; exit 1;;
esac
