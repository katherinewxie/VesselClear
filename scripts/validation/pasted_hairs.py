"""Controlled test: real hairs from a held-out KO stack pasted onto a held-out hair-free WT stack.
Truth is known: anything newly traced inside the pasted hairs is a hair error, any vessel lost there is a vessel error.
usage: scripts/validation/pasted_hairs.py make WT KO OUTDIR | maps METHOD(v1|v2) WT OUTDIR [WEIGHTS] | score WT KO CLEAN_SWC HAIRY_SWC"""
import sys, json, yaml; sys.path[:0] = ["src"]
import numpy as np; from scipy.spatial import cKDTree; from scipy import ndimage as nd
from vesselclear.study.data import *; from vesselclear import pipeline as P
L = ROOT / "outputs/training/labels"
def layer(ko, Z):
    d = np.load(L / f"{ko}.npz"); p, h = d["paste"], d["hair"] > 0; k = min(Z, len(p)); o = np.zeros((Z, *p.shape[1:]), np.uint8); m = np.zeros_like(o, bool); o[:k] = p[:k]; m[:k] = h[:k] & (nd.gaussian_filter(p[:k].astype(np.float32), (0, 2, 2)) > 12); ig = np.zeros_like(m); ig[:k] = (d["vessel"][:k] == 2) & (p[:k] > 0); ig = np.stack([nd.binary_dilation(q, iterations=2) for q in ig]); return o[:, :, ::-1], m[:, :, ::-1], ig[:, :, ::-1]     # mirrored, so the pasted hairs never sit where the KO vessels were
if sys.argv[1] == "make":
    _, wt, ko, out = sys.argv[1:5]; O = ROOT / out; O.mkdir(parents=True, exist_ok=True); v = np.load(L / f"{wt}.npz")["norm"]; p, m, _ = layer(ko, len(v)); np.save(O / f"{wt}_input.npy", np.clip(v.astype(np.int16) + p, 0, 255).astype(np.uint8)); np.save(O / f"{wt}_truth.npy", m); print(wt, "+", ko, "hair volume", round(float(m.mean()), 3))
elif sys.argv[1] == "maps":
    me, wt, out = sys.argv[2:5]; O = ROOT / out; v = np.load(ROOT / out / f"{wt}_input.npy" if (ROOT / out / f"{wt}_input.npy").exists() else L / f"{wt}.npz"); v = (v["norm"] if hasattr(v, "files") else v).astype(np.float32) / 255; cfg = yaml.safe_load(open(ROOT / ("scripts/training/first_version.yaml" if me == "v1" else "src/vesselclear/configs/default.yaml")))
    d, info = P.compute_maps(None, cfg, v=v) if me == "v1" else P.compute_maps_v2(None, cfg, weights=ROOT / sys.argv[5], v=v); C = O / me; C.mkdir(exist_ok=True); [np.save(C / f"{wt}_{k}.npy", a) for k, a in d.items()]; json.dump(info, open(C / f"{wt}.json", "w")); print(me, wt, info)
else:
    from vesselclear.measure import points
    wt, ko, a, b = sys.argv[2:6]; Pa, wa, *_ = points(load_swc(a)); Pb, wb, *_ = points(load_swc(b)); _, m, ig = layer(ko, load_stack(wt).shape[0]); inn = lambda Q, m=m: m[tuple(np.clip(np.rint(Q[:, ::-1]).astype(int), 0, np.array(m.shape) - 1).T)]
    ia, ib = inn(Pa), inn(Pb); new = (cKDTree(Pa).query(Pb)[0] > 5) & ~inn(Pb, ig); kept = cKDTree(Pb).query(Pa)[0] <= 5; dens = wa[~ia].sum() / (~m).sum()
    r = dict(wt=wt, ko=ko, vessel_len_in_hair=round(float(wa[ia].sum())), kept_in_hair=round(float(wa[ia & kept].sum() / wa[ia].sum()), 3), kept_outside=round(float(wa[~ia & kept].sum() / wa[~ia].sum()), 3), false_in_hair=round(float(wb[ib & new].sum())), false_per_vessel_in_hair=round(float(wb[ib & new].sum() / wa[ia].sum()), 3), extra_outside=round(float(wb[~ib & new].sum() / wa[~ia].sum()), 3)); print(json.dumps(r))
