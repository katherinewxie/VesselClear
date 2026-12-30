"""Score a VesselClear SWC against the existing trace. usage: scripts/training/score_trace.py STACK [DIR]"""
import sys, json; sys.path[:0] = ["src"]
import numpy as np; from vesselclear.study.data import *; from vesselclear.study import evaluate as E
def raster(tr, shape): m = np.zeros(shape, bool); i = np.rint(tr["P"][:, ::-1]).astype(int); i = i[((i >= 0) & (i < shape)).all(1)]; m[tuple(i.T)] = True; return m
if __name__ == "__main__":
    st = sys.argv[1]; D = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "outputs/first_version/swc"); new = E.sample_trace(load_swc(D / f"{st}.swc"), step=.5); s = json.load(open(D / f"{st}_summary.json")); shape = tuple(s["shape"]); m = raster(new, shape)
    tr = E.sample_trace(load_trace(st), load_hair_nodes(st)); mf = m.astype(np.uint8); out = {}
    def cov(k, tol=3, d=0): v = E.ball_max(mf, tr["P"][k] + d, tol); w = tr["w"][k]; g = ~np.isnan(v); return float((w[g] * (v[g] > 0)).sum() / w[g].sum()) if g.any() else None
    c = tr["call"]; z = E.slice_no(tr["P"])
    for t in (2, 3, 5): out[f"recall_{t}"] = cov(c == 0, t)
    out["chance_3"] = float(np.mean([cov(c == 0, 3, d) for d in E.random_shifts()])); out["hair_3"], out["unsure_3"] = cov(c == 1), cov(c == 2); out["hair_chance_3"] = float(np.mean([cov(c == 1, 3, d) for d in E.random_shifts()])) if (c == 1).any() else None
    out["by_depth"] = {f"{a}-{min(b, shape[0])}": cov((c == 0) & (z >= a) & (z <= b)) for a, b in E.DEPTH_BINS}
    old = raster(tr, shape).astype(np.uint8); v = E.ball_max(old, new["P"], 5); out["share_near_old_trace"] = float((new["w"] * (np.nan_to_num(v) > 0)).sum() / new["w"].sum()); out["length_new"], out["length_old"] = float(new["w"].sum()), float(tr["w"].sum())
    if (R := ROOT / f"outputs/first_version/cache/{st}_hair.npy").exists(): h = np.load(R, mmap_mode="r"); out["length_in_hair_mask"] = float((new["w"] * np.nan_to_num(E.lookup(h, new["P"]))).sum() / new["w"].sum())
    json.dump(out, open(D / f"{st}_eval.json", "w"), indent=1); print(st, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}))
