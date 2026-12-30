"""Split-slice test. Even and odd slices are traced separately, and each trace is tested on the slices it never saw.
usage: scripts/validation/split_slices.py maps STACK WEIGHTS HALF(0|1) OUT | score STACK OUT FULL_SWCDIR"""
import sys, json, time, yaml; sys.path[:0] = ["src"]
import numpy as np; from scipy.spatial import cKDTree; from vesselclear.study.data import *
O = ROOT / (sys.argv[5] if sys.argv[1] == "maps" else sys.argv[3]); O.mkdir(parents=True, exist_ok=True); n = sys.argv[2]
def half(v, h):
    """Keep every second slice; the others are interpolated from them."""
    Z = len(v); k = np.arange(h, Z, 2); q = np.clip(np.arange(Z), k[0], k[-1]); i = np.clip(np.searchsorted(k, q, side="right") - 1, 0, len(k) - 2); w = ((q - k[i]) / 2.)[:, None, None].astype(np.float32); return v[k[i]] * (1 - w) + v[k[i + 1]] * w
norm = lambda: np.load(ROOT / f"outputs/training/labels/{n}.npz")["norm"].astype(np.float32) / 255
if sys.argv[1] == "maps":
    from vesselclear import pipeline as P
    h = int(sys.argv[4]); d, info = P.compute_maps_v2(None, yaml.safe_load(open(ROOT / "src/vesselclear/configs/default.yaml")), weights=ROOT / sys.argv[3], v=half(norm(), h)); C = O / f"cache{h}"; C.mkdir(exist_ok=True); [np.save(C / f"{n}_{k}.npy", a) for k, a in d.items()]; json.dump(info, open(C / f"{n}.json", "w")); print(n, h, info)
else:
    from vesselclear.study import evaluate as E; from vesselclear import validate as W; from vesselclear.swc import paths as swc_paths; from vesselclear.measure import surface
    F = ROOT / sys.argv[4]; v = norm(); H = [half(v, h) for h in (0, 1)]; tr = E.sample_trace(load_trace(n), load_hair_nodes(n)); old = tr["P"][:, ::-1]; ot = cKDTree(old); zs, _ = surface(load_stack(n)); B = {k: swc_paths(load_swc(p)) for k, p in ((0, O / f"swc0/{n}.swc"), (1, O / f"swc1/{n}.swc"), ("full", F / f"{n}.swc"))}; R = {}; rows = []
    al = {k: cKDTree(np.concatenate([p for p in W.pieces([b[:, :3] for b in q], 24.)[0]])) for k, q in B.items()}
    for k, tests in ((0, (1,)), (1, (0,))):
        ps, own = W.pieces([b[:, :3] for b in B[k]], 24.); rs = np.array([np.median(B[k][j][:, 3]) for j in own]); ln = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in ps]); near = np.array([(ot.query(p)[0] <= 5).mean() for p in ps]); m = np.array([p[len(p) // 2] for p in ps]); dep = m[:, 0] - zs[tuple(np.clip(np.rint(m[:, 1:]).astype(int), 0, 1023).T)]
        s = W.passes(W.tube_scores(H[1 - k], ps, rs)); rep = np.array([(al[1 - k].query(p)[0] <= 4).mean() >= .6 for p in ps]); g = np.random.default_rng(0); pick = g.choice(len(ps), min(3000, len(ps)), replace=False); sh, i = W.shifted([ps[j] for j in pick], al["full"], v.shape); c = W.passes(W.tube_scores(H[1 - k], sh, rs[pick][i])); crep = np.array([(al[1 - k].query(p)[0] <= 4).mean() >= .6 for p in sh])
        rows += [("confirmed" if a > .8 else "additional" if a < .2 else "mixed", d, l, x, y) for a, d, l, x, y in zip(near, dep, ln, s, rep)]; rows += [("control", dep[pick][j], ln[pick][j], x, y) for j, x, y in zip(i, c, crep)]
    K = np.array([r[0] for r in rows]); D, Ln, T, A = (np.array([r[j] for r in rows], float) for j in (1, 2, 3, 4)); ctl = K == "control"
    for nm, q in (("all", D > -99), ("0-20", (D >= 0) & (D < 20)), ("20-40", (D >= 20) & (D < 40)), ("40+", D >= 40)):
        R[nm] = {k: dict(length=float(Ln[q & (K == k)].sum() / 2), tube=float(np.average(T[q & (K == k)], weights=Ln[q & (K == k)])), found_again=float(np.average(A[q & (K == k)], weights=Ln[q & (K == k)]))) for k in ("confirmed", "additional", "control") if (q & (K == k)).any()}
    json.dump(R, open(O / f"{n}_split.json", "w"), indent=1); print(n, json.dumps({a: {k: {q: round(x, 3) for q, x in v.items()} for k, v in b.items()} for a, b in R.items()}))
