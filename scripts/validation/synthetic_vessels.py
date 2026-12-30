"""Synthetic stack with exactly known vessels: real background (vessels painted out), neuTube-shaped vessels at a range of
brightness, real hairs and real dots. HAIR = none keeps the background's own hairs. usage: scripts/validation/synthetic_vessels.py make BACKGROUND GEOMETRY HAIR OUTDIR | score OUTDIR SWC [HAIR_SWC]"""
import sys, json; sys.path[:0] = ["src"]
import numpy as np; from scipy import ndimage as nd; from scipy.spatial import cKDTree
from vesselclear.study.data import *; from vesselclear.swc import paths as branches
from vesselclear.measure import points
O = ROOT / (sys.argv[5] if sys.argv[1] == "make" else sys.argv[2]); O.mkdir(parents=True, exist_ok=True); L = ROOT / "outputs/training/labels"; ZB = ((2, 4), (4, 6), (6, 10), (10, 16))
if sys.argv[1] == "make":
    bgs, geo, hs = sys.argv[2:5]; d = np.load(L / f"{bgs}.npz"); v = d["norm"].astype(np.float32) / 255; C = ROOT / "outputs/first_version/cache"; g = np.random.default_rng(5); Z, Y, X = v.shape
    pr = np.maximum(np.load(C / f"{bgs}_fine.npy", mmap_mode="r"), np.load(C / f"{bgs}_medium.npy", mmap_mode="r")); lb, n = nd.label(pr > 64, np.ones((3, 3, 3))); sz = np.bincount(lb.ravel()); big = sz > 250; big[0] = False; bad = (big[lb] & (d["hair"] != 1)) | (d["vessel"] == 1); del lb; bad = np.stack([nd.distance_transform_edt(~s) <= 4 for s in bad]); bg = np.empty_like(v)
    for z in range(Z):
        o = (~bad[z]).astype(np.float32); b = nd.gaussian_filter(v[z] * o, 12) / np.maximum(nd.gaussian_filter(o, 12), 1e-3); e = np.where(bad[z], np.nan, v[z] - b)
        for _ in range(40):
            m = np.isnan(e)
            if not m.any(): break
            e = np.where(m, np.roll(e, tuple(g.integers(-150, 150, 2)), (0, 1)), e)
        bg[z] = b + np.nan_to_num(e)
    nodes = load_trace(geo); hn = load_hair_nodes(geo); nodes = nodes[[hn.get(int(r[0]), "") == "" for r in nodes]]; B = branches(nodes); sd = nd.uniform_filter1d(np.array([np.median(np.abs(nd.gaussian_filter(s, 1.) - np.median(s))) * 1.48 for s in bg]), 5)
    out = bg.copy(); line = []; tex = np.clip(1 + nd.gaussian_filter(g.standard_normal((Z, Y, X)).astype(np.float32), (.6, 1.1, 1.1)) * 3.4 * .55, .15, None)      # CD31 vessels are grainy
    amp = np.zeros_like(v)
    for j, p in enumerate(B):
        p = p.copy(); p[:, 2] = X - 1 - p[:, 2]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
        if s[-1] < 6: continue
        t = np.arange(0, s[-1] + .5, .5); q = np.stack([np.interp(t, s, p[:, i]) for i in range(4)], 1); q[:, 3] = np.clip(nd.gaussian_filter1d(q[:, 3], 4, mode="nearest"), 1.5, 8); zz = float(np.exp(g.uniform(np.log(2.), np.log(16.)))); r = float(q[:, 3].max()); lo = np.maximum(np.floor(q[:, :3].min(0) - r - 3), 0).astype(int); hi = np.minimum(np.ceil(q[:, :3].max(0) + r + 4), [Z, Y, X]).astype(int)
        if (hi <= lo).any(): continue
        G = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1); D, i = cKDTree(q[:, :3]).query(G.reshape(-1, 3), distance_upper_bound=r + 3); i = np.minimum(i, len(q) - 1); R = q[i, 3]; prof = 1 / (1 + np.exp(np.clip((D - R) * 2.5, -30, 30))); prof = np.where(R > 4.5, prof * (.55 + .45 * np.clip(D / R, 0, 1) ** 2), prof)        # wide vessels: bright walls
        sl = tuple(slice(a, b) for a, b in zip(lo, hi)); a = (prof * zz).reshape(G.shape[:3]).astype(np.float32) * sd[lo[0]:hi[0], None, None]; amp[sl] = np.maximum(amp[sl], a); line.append(np.c_[q, np.full(len(q), zz), np.full(len(q), j)])
    out += amp * tex; hm = np.zeros(v.shape, bool); own = hs == "none"; h = d if own else np.load(L / f"{hs}.npz"); k = min(Z, len(h["paste"])); f = 1 if own else -1; hm[:k] = (h["hair"][:k, ::f] > 0) & (nd.gaussian_filter(h["paste"][:k, ::f].astype(np.float32), (0, 2, 2)) > 12)
    if not own: out[:k] += h["paste"][:k, ::-1] / 255.
    ig = np.zeros(v.shape, bool); ig[:k] = (h["vessel"][:k, ::f] == 2) & (h["paste"][:k, ::f] > 0); ig = np.stack([nd.binary_dilation(s, iterations=2) for s in ig])      # doubtful real vessels that came along with the hairs: not scored
    np.save(O / "phantom_input.npy", np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)); np.savez_compressed(O / "truth.npz", line=np.concatenate(line), hair=hm, ignore=ig); T = np.concatenate(line); print("true length", len(T) / 2, "by brightness", [round(float(((T[:, 4] >= a) & (T[:, 4] < b)).sum() / 2)) for a, b in ZB], "hair volume", round(float(hm.mean()), 3))
else:
    t = np.load(O / "truth.npz"); T, hm = t["line"], t["hair"]; P, w, r, _ = points(load_swc(ROOT / sys.argv[3])); Q = P[:, ::-1]; kt, kq = cKDTree(T[:, :3]), cKDTree(Q); o = {}; ih = lambda A: hm[tuple(np.clip(np.rint(A).astype(int), 0, np.array(hm.shape) - 1).T)]
    dt, dq = kq.query(T[:, :3])[0], kt.query(Q); ig = t["ignore"][tuple(np.clip(np.rint(Q).astype(int), 0, np.array(hm.shape) - 1).T)] & (dq[0] > 5); o["not_scored"] = float(w[ig].sum()); P, w, r, Q = P[~ig], w[~ig], r[~ig], Q[~ig]; dq = (dq[0][~ig], dq[1][~ig])
    for tol in (2, 3, 5): R_, P_ = float((dt <= tol).mean()), float((w * (dq[0] <= tol)).sum() / w.sum()); o[f"recall_{tol}"], o[f"precision_{tol}"], o[f"f1_{tol}"] = R_, P_, 2 * R_ * P_ / (R_ + P_)
    o["recall_by_brightness"] = {f"{a}-{b}": float((dt <= 3)[(T[:, 4] >= a) & (T[:, 4] < b)].mean()) for a, b in ZB}; o["recall_by_slice"] = {f"{a + 1}-{b}": float((dt <= 3)[q].mean()) for a, b in ((0, 15), (15, 30), (30, 50), (50, 100)) if (q := (T[:, 0] >= a) & (T[:, 0] < b)).sum() > 200}
    a, b = ih(T[:, :3]), ih(Q); f = dq[0] > 5; o.update(recall_in_hair=float((dt <= 3)[a].mean()), false_length=float(w[f].sum()), false_in_hair=float(w[f & b].sum()), false_per_vessel_in_hair=float(w[f & b].sum() / (a.sum() / 2)), hair_volume=float(hm.mean())); ok = dq[0] <= 3; o["radius_error_median"] = float(np.median(np.abs(r[ok] - T[dq[1][ok], 3]))); o["radius_bias_median"] = float(np.median(r[ok] - T[dq[1][ok], 3])); o["true_length"], o["traced_length"] = len(T) / 2, float(w.sum()); json.dump(o, open((ROOT / sys.argv[3]).with_name("phantom_score.json"), "w"), indent=1); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else {q: round(x, 3) for q, x in v.items()} if isinstance(v, dict) else v) for k, v in o.items()}))
