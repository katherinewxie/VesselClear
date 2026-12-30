"""Blinded visual check of traced points in 3D. Mixes three hidden kinds: additional (not in neuTube), confirmed (in neuTube) and
control (a path moved to an empty place). The key goes to a separate file. usage: scripts/validation/review_sheets.py STACK SWCDIR OUTDIR [SEED]"""
import sys, csv; sys.path[:0] = ["src"]
import numpy as np, networkx as nx; from scipy import ndimage as nd; from scipy.spatial import cKDTree
from vesselclear.study.data import *; from vesselclear import validate as W; from vesselclear.network import at; from vesselclear.measure import surface
from vesselclear.study import evaluate as E; from vesselclear.swc import paths as swc_paths
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def raster(tr, shape): m = np.zeros(shape, bool); i = np.rint(tr["P"][:, ::-1]).astype(int); i = i[((i >= 0) & (i < shape)).all(1)]; m[tuple(i.T)] = True; return m
def load(st, D):
    a = load_stack(st); B = swc_paths(load_swc(D / f"{st}.swc")); ps, own = W.pieces([b[:, :3] for b in B], 30.); rs = np.array([np.median(B[j][:, 3]) for j in own]); tr = E.sample_trace(load_trace(st), load_hair_nodes(st)); old = tr["P"][:, ::-1]; f = cKDTree(old).query(np.concatenate(ps))[0] <= 5; n = np.cumsum([0] + [len(p) for p in ps]); near = np.array([f[i:j].mean() for i, j in zip(n[:-1], n[1:])]); zs, ok = surface(a); mid = np.array([p[len(p) // 2] for p in ps]); yi, xi = np.clip(np.rint(mid[:, 1:]).astype(int), 0, 1023).T; return a, ps, rs, near, mid[:, 0] - zs[yi, xi], np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in ps])
def panel(ax, a, p, all_pts, num):
    v = a; m = p[len(p) // 2]; H = 32; y0, x0 = (int(np.clip(m[i] - H, 0, v.shape[i] - 2 * H)) for i in (1, 2)); z0, z1 = max(0, int(round(m[0])) - 2), min(len(v), int(round(m[0])) + 3); g = nd.gaussian_filter(v[z0:z1, y0:y0 + 64, x0:x0 + 64].max(0).astype(float), .6); lim = dict(cmap="gray", vmin=np.percentile(g, 1), vmax=np.percentile(g, 99.7))
    ax[0].imshow(g, **lim); ax[1].imshow(g, **lim); k = (abs(all_pts[:, 0] - m[0]) <= 3) & (abs(all_pts[:, 1] - y0 - H) < H) & (abs(all_pts[:, 2] - x0 - H) < H); ax[1].plot(all_pts[k, 2] - x0, all_pts[k, 1] - y0, ".", color="cyan", ms=1.5); ax[1].plot(p[:, 2] - x0, p[:, 1] - y0, "-", color="red", lw=1)
    t, _, _ = W.frames(p); h = np.maximum(np.hypot(t[:, 1], t[:, 2]), 1e-3); nm = np.stack([0 * h, t[:, 2] / h, -t[:, 1] / h], 1); o = np.arange(-14, 15); side = np.mean([at(v, (p[:, None] + d * nm[:, None] + o[None, :, None] * [1., 0, 0]).reshape(-1, 3)).reshape(len(p), -1) for d in (-1, 0, 1)], 0).T; w = np.arange(-14, 15); cross = np.mean([at(v, (q + w[None, :, None] * n + o[:, None, None] * [1., 0, 0]).reshape(-1, 3)).reshape(29, 29) for q, n in zip(p, nm)], 0)
    for b, im, tt in ((ax[2], side, "along path (up = shallower)"), (ax[3], cross, "cross-section")): im = nd.gaussian_filter(im, .5); b.imshow(im, cmap="gray", vmin=np.percentile(im, 2), vmax=np.percentile(im, 99.5), aspect="auto")
    ax[2].axhline(14, color="r", lw=.5, xmax=.06); ax[0].set_title(f"#{num}", fontsize=15, loc="left"); [q.axis("off") for q in ax]
if __name__ == "__main__":
    st, D, O = sys.argv[1], ROOT / sys.argv[2], ROOT / sys.argv[3]; O.mkdir(parents=True, exist_ok=True); a, ps, rs, near, dep, ln = load(st, D); g = np.random.default_rng(int((sys.argv[4:] or [100])[0]) + list(STACKS).index(st)); T = cKDTree(np.concatenate(ps)); items = []
    for kind, q, n in (("additional", (near < .2) & (dep >= 0) & (dep < 20), 14), ("additional", (near < .2) & (dep >= 20), 14), ("confirmed", (near > .8) & (dep >= 0), 4)): k = np.flatnonzero(q); items += [(kind, ps[i], i) for i in g.choice(k, min(n, len(k)), replace=False, p=ln[k] / ln[k].sum())]
    k = np.flatnonzero((near < .2) & (dep >= 0)); s, i = W.shifted([ps[j] for j in g.choice(k, 40, replace=False)], T, a.shape, seed=int(g.integers(1e6))); items += [("control", p, -1) for p in s[:4]]; items = [items[j] for j in g.permutation(len(items))]
    zs, _ = surface(a); allp = np.concatenate(ps); rows = []; fig, ax = plt.subplots(9, 16, figsize=(27, 16), gridspec_kw=dict(width_ratios=[1, 1, 1, .8] * 4))
    for q in ax.flat: q.axis("off")
    for j, (kind, p, i) in enumerate(items): m = p[len(p) // 2]; panel(ax[j // 4, (j % 4) * 4:(j % 4) * 4 + 4], a, p, allp, j + 1); rows.append(dict(stack=st, number=j + 1, x=round(m[2], 1), y=round(m[1], 1), slice=round(m[0] + 1, 1), depth_below_surface=round(float(m[0] - zs[int(np.clip(m[1], 0, 1023)), int(np.clip(m[2], 0, 1023))]), 1), kind=kind))
    plt.subplots_adjust(0, 0, 1, .965, .03, .14); plt.savefig(O / f"{st}.jpg", dpi=60)
    for f, c in (("sheet", ("stack", "number", "x", "y", "slice", "depth_below_surface", "human_call", "ai_provisional")), ("KEY", ("stack", "number", "kind"))):
        with open(O / f"{st}_{f}.csv", "w", newline="") as h: w = csv.DictWriter(h, c, extrasaction="ignore"); w.writeheader(); w.writerows([dict(r, human_call="", ai_provisional="") for r in rows])
    print(st, "items", len(items))
