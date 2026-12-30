"""Cached maps -> SWC and companions. usage: scripts/training/trace_stack.py STACK [OUTDIR] [CACHEDIR] [CONFIG]"""
import sys, json, yaml; sys.path.insert(0, "src")
import numpy as np; from vesselclear.study.data import *; from vesselclear import pipeline as P
a = sys.argv[1:] + [None] * 4; n = a[0]; O = ROOT / (a[1] or "outputs/first_version/swc"); C = ROOT / (a[2] or "outputs/first_version/cache"); cfg = yaml.safe_load(open(ROOT / (a[3] or "src/vesselclear/configs/default.yaml")))
M = {k: np.load(C / f"{n}_{k}.npy") for k in ("norm", "clean", "hair", "removed", "fine", "medium", "coarse", "hair_idx", "hair_dirs", "hairp") if (C / f"{n}_{k}.npy").exists()}; info = json.load(open(C / f"{n}.json"))
V, R, t, _ = P.trace(M, cfg, log=lambda s: print(n, s, flush=True)); info.update(t); s = P.save(O / f"{n}.swc", V, R, M, info, cfg, load_stack(n) if n in STACKS else M["norm"], qc=n in STACKS, src=RAW / f"{n}.tif" if n in STACKS else None)
print(n, {k: s[k] for k in ("nodes", "length_voxels", "length_by_slices", "components", "loops", "uncertain_length", "hair_segments_removed")})
