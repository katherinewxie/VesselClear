#!/bin/bash
# neuTube's own automatic tracing, default settings, no manual correction, on a matched block of every stack
# (slices 1-40, x and y 256-767; full stacks take hours). usage: scripts/analysis/neutube_auto.sh NEUTU_ENV
# NEUTU_ENV: conda environment with neutu 0.9.10.post7 (channels flyem-forge/label/obsolete, flyem-forge, conda-forge).
# The program sometimes crashes in its first second for no reason linked to the image, so a crash at launch is retried.
set -uo pipefail; cd "$(dirname "$0")/../.."; E=$1; O=outputs/neutube_auto/block; mkdir -p $O
.venv/bin/python - <<'P'
import sys; sys.path[:0] = ["src"]
import tifffile; from vesselclear.study.data import *
for n in STACKS: tifffile.imwrite(ROOT / f"outputs/neutube_auto/block/{n}.tif", load_stack(n)[:40, 256:768, 256:768], photometric="minisblack")
P
export QT_QPA_PLATFORM=offscreen LD_LIBRARY_PATH=$E/lib OMP_NUM_THREADS=1; cd $O
one() { local n=$1 s e t; for t in 1 2 3 4 5 6; do s=$(date +%s); nice -n 5 "$E/bin/neutu" --command --trace "$n.tif" -o "$n.swc" < /dev/null > "$n.log" 2>&1; e=$?; echo "$n exit $e $(( $(date +%s) - s )) s"; [ $e -eq 139 ] && [ $(( $(date +%s) - s )) -lt 20 ] || break; done; }
for f in *.tif; do one "${f%.tif}" & done; wait
