"""Score three traces of every stack on the same terms: neuTube automatic, neuTube with manual correction, VesselClear.
usage: scripts/analysis/neutube_score.py AUTODIR SWCDIR CACHEDIR OUT.json [block]   (block: slices 1-40, x and y 256-767, as traced in AUTODIR/block)

For each trace: length, share of the manually corrected trace it finds, share of the listed hairs it follows, length that runs
inside hairs, share of length that passes the label-free tube test, and network shape. Precision is not given, because the
corrected traces are incomplete."""
import sys, json; sys.path[:0] = ["src"]
import numpy as np, networkx as nx
from multiprocessing import Pool
from scipy.spatial import cKDTree
from vesselclear.study.data import ROOT, STACKS, load_hair_nodes, load_swc, load_trace
from vesselclear.measure import points
from vesselclear.swc import paths
from vesselclear.validate import check, structure

AUTO, SW, CA = (ROOT / a for a in sys.argv[1:4])
BLOCK = "block" in sys.argv[5:]


def crop(rows):
    """Nodes inside the block, in block coordinates."""
    k = (rows[:, 2:4] >= 256).all(1) & (rows[:, 2:4] < 768).all(1) & (rows[:, 4] < 40)
    r = rows[k].copy(); r[~np.isin(r[:, 6], r[:, 0]), 6] = -1; r[:, 2:4] -= 256
    return r


def network(rows):
    G, k = nx.MultiGraph(), {}

    def node(p):
        q = tuple(np.round(p[:3], 2)); k.setdefault(q, len(k)); G.add_node(k[q], z=q[0], y=q[1], x=q[2]); return k[q]

    for p in paths(rows):
        G.add_edge(node(p[0]), node(p[-1]), length=float(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1).sum()), radius=float(np.median(p[:, 3])))
    return G


def one(n):
    cut = crop if BLOCK else (lambda r: r)
    ref, calls = cut(load_trace(n)), load_hair_nodes(n)
    Q, v, _, node = points(ref)
    call = np.array([calls.get(i, "") for i in node])
    norm = np.load(CA / f"{n}_norm.npy").astype(np.float32) / 255
    hair = np.load(CA / f"{n}_hairp.npy") > 127
    if BLOCK:
        norm, hair = (a[:40, 256:768, 256:768] for a in (norm, hair))
    rng = np.random.default_rng(0)
    moves = [(d * np.cos(a), d * np.sin(a), 0) for a, d in zip(rng.uniform(0, 6.283, 8), rng.uniform(25, 60, 8))]
    out = {}
    for name, f in (("auto", (AUTO / "block" if BLOCK else AUTO) / f"{n}.swc"), ("manual", None), ("vesselclear", SW / f"{n}.swc")):
        if f is not None and not f.exists():
            continue
        d = ref if f is None else cut(load_swc(f)) if name == "vesselclear" else load_swc(f)
        P, w, r, _ = points(d)
        T = cKDTree(P)
        found = lambda X, y: float((y * (T.query(X, distance_upper_bound=3)[0] <= 3)).sum() / y.sum()) if len(y) and y.sum() else None
        i = tuple(np.clip(np.rint(P[:, ::-1]).astype(int), 0, np.array(hair.shape) - 1).T)
        ok, hl = call == "", call == "likely hair"
        s = structure(network(d))
        o = dict(length=float(w.sum()), roots=int((d[:, 6] == -1).sum()), found=None if f is None else found(Q[ok], v[ok]), chance=None if f is None else float(np.mean([found(Q[ok] + m, v[ok]) for m in moves])),
                 hair_followed=None if f is None else found(Q[hl], v[hl]), hair_chance=None if f is None or not hl.any() else float(np.mean([found(Q[hl] + m, v[hl]) for m in moves])),
                 listed_hair=float(v[hl].sum()), in_hair=float((w * hair[i]).sum()), median_radius=float(np.median(r)), tube=check(norm, d)["traced"]["tube"])
        o.update({k: s[k] for k in ("networks", "in_large_networks", "three_way", "free_ends_per_1000")})
        out[name] = o
    return n, out


if __name__ == "__main__":
    with Pool(6) as p:
        R = dict(p.imap(one, STACKS))
    json.dump(R, open(ROOT / sys.argv[4], "w"), indent=1)
    f = lambda v: "–".rjust(8) if v is None else f"{v:8.2f}" if abs(v) < 100 else f"{v:8,.0f}"
    for k in next(iter(R.values()))["manual"]:
        print(k.ljust(20), " | ".join(" ".join(f(o[m][k]) if m in o else "       ?" for m in ("auto", "manual", "vesselclear")) for o in R.values()))
