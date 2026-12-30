"""Artifact-aware maps for one stack with a given network. usage: scripts/training/network_maps.py STACK WEIGHTS.pt OUTDIR"""
import sys, json, time, yaml; sys.path.insert(0, "src")
import numpy as np, torch; from vesselclear.study.data import *; from vesselclear import pipeline as P
n, w, O = sys.argv[1], sys.argv[2], ROOT / sys.argv[3]; O.mkdir(parents=True, exist_ok=True); cfg = yaml.safe_load(open(ROOT / "src/vesselclear/configs/default.yaml")); t = time.time()
d, info = P.compute_maps_v2(load_stack(n), cfg, weights=ROOT / w); info.update(seconds=time.time() - t, peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
for k, a in d.items(): np.save(O / f"{n}_{k}.npy", a)
json.dump(info, open(O / f"{n}.json", "w"), indent=1); print(n, info)
