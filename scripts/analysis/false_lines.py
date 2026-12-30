"""KO against WT after taking away the share of additional lines judged false in the blinded review. usage: scripts/analysis/false_lines.py SWCDIR CACHEDIR OUT.json

The review gives one false share per group and layer, not per vessel size, so the same share is used for every size.
"worst": the top of the 95% range for WT and the bottom for KO, the ends that shrink the gap most.
Additional: more than 5 voxels from the manually corrected trace. Slices 0-20 below the tissue surface."""
import sys, json; sys.path[:0] = ["src"]
import numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
from vesselclear.study.data import ROOT, STACKS, load_stack, load_swc, load_trace
from vesselclear.measure import points, surface

A = [ROOT / a for a in sys.argv[1:4]]
RATES = {r["set"]: r for r in json.load(open(ROOT / "outputs/validation/review_final/rates.json"))}
SIZES = {"small": (0, 4), "medium": (4, 8), "wide": (8, 1e9)}


def one(n):
    a = load_stack(n)
    zs, ok = surface(a)
    dep = np.arange(len(a))[:, None, None] - zs[None]
    hair = np.load(A[1] / f"{n}_hairp.npy") > 127
    layer = ok[None] & (dep >= 0) & (dep < 20)
    P, w, r = points(load_swc(A[0] / f"{n}.swc"))[:3]
    add = cKDTree(points(load_trace(n))[0]).query(P)[0] > 5
    i = tuple(np.clip(np.rint(P[:, ::-1]).astype(int), 0, np.array(a.shape) - 1).T)
    out = {}
    for name, region in (("all", layer), ("outside_hair", layer & ~hair)):
        V, k = region.sum() / 1e6, region[i]
        for s, (lo, hi) in SIZES.items():
            m = k & (r > lo) & (r <= hi)
            out[f"{s}_{name}"] = [float(w[m].sum() / V), float(w[m & add].sum() / V)]
    return n, out


if __name__ == "__main__":
    R = dict(Pool(6).map(one, STACKS))
    f = {g: [RATES[f"additional {q} 0-20"][k] / 100 for k in ("false_pct", "false_lo", "false_hi")] for g, q in (("WT", "WT"), ("KO", "rh"))}
    share = {"traced": (0, 0), "reviewed": (f["WT"][0], f["KO"][0]), "worst": (f["WT"][2], f["KO"][1])}
    res = {}
    for k in next(iter(R.values())):
        for c, (fw, fk) in share.items():
            v = {n: R[n][k][0] - R[n][k][1] * (fw if n.startswith("WT") else fk) for n in STACKS}
            mean = lambda p: np.mean([x for n, x in v.items() if n.startswith(p)])
            wt, ko = mean("WT"), (mean("rhojko_") + mean("rhojko2")) / 2
            ws, ks = [x for n, x in v.items() if n.startswith("WT")], [x for n, x in v.items() if not n.startswith("WT")]
            res.setdefault(k, {})[c] = dict(change=float(100 * (ko / wt - 1)), apart=bool(max(ks) < min(ws) or min(ks) > max(ws)))
        print(k.ljust(22), "additional share", " ".join(f"{R[n][k][1] / max(R[n][k][0], 1e-9):.2f}" for n in STACKS), "|", " ".join(f"{c} {x['change']:+.1f}{'*' if x['apart'] else ''}" for c, x in res[k].items()))
    json.dump(dict(shares=share, stacks=R, result=res), open(A[2], "w"), indent=1)
    print(share)
