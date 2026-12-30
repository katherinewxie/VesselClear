#!/usr/bin/env bash
# Split-slice test for several stacks with one held-out network. usage: scripts/validation/split_slices.sh WEIGHTS GPU OUT FULL_SWCDIR STACK...
set -uo pipefail; cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=$2; W=$1 O=$3 F=$4; shift 4; P=.venv/bin/python; p=()
for s in "$@"; do for h in 0 1; do [ -s $O/cache$h/$s.json ] || $P scripts/validation/split_slices.py maps $s $W $h $O || exit 1; $P scripts/training/trace_stack.py $s $O/swc$h $O/cache$h & p+=($!); done; done
wait "${p[@]}"; for s in "$@"; do $P scripts/validation/split_slices.py score $s $O $F & done; wait
