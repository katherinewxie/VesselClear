#!/usr/bin/env bash
# One fold: train without the held-out stacks, then trace and score those stacks. usage: scripts/training/run_fold.sh NAME GPU STEPS OUT "HELD_OUT ..."
set -euo pipefail; cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$2; N=$1; O=$4; read -ra H <<< "${5:-}"; P=.venv/bin/python; mkdir -p outputs/logs "$O/cache" "$O/swc"
[ "$3" = 0 ] || $P scripts/training/train_fold.py "${MODELS:-models}/vesselclear_$N.pt" "$3" "$(IFS=,; echo "${H[*]:-none}")"
for s in "${H[@]}"; do $P scripts/training/network_maps.py "$s" "${MODELS:-models}/vesselclear_$N.pt" "$O/cache"; done
p=(); for s in "${H[@]}"; do ( $P scripts/training/trace_stack.py "$s" "$O/swc" "$O/cache" && $P scripts/training/score_trace.py "$s" "$O/swc" ) & p+=($!); done; e=0; for i in "${p[@]:-}"; do [ -z "$i" ] || wait "$i" || e=1; done; exit $e
