"""Validation without expert labels.

tube_test     is there a compact bright spot, closed on all sides, in the plane across the path, and does it persist along it?
              Run on slices that the tracer never saw, so noise that the tracer happened to pick cannot pass.
agreement     length of one trace that another trace finds again
structure     3D network statistics
phantom       synthetic stack with exactly known vessels (see scripts/validation/synthetic_vessels.py)
"""

from __future__ import annotations
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from .network import at, plen


def pieces(paths, length=24.0):
    """Cut paths into pieces of about `length` voxels, resampled to unit steps. Returns list of [n, 3] (z, y, x), owner index."""
    out, own = [], []
    for j, p in enumerate(paths):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if s[-1] < 8:
            continue
        k = max(1, int(round(s[-1] / length)))
        e = np.linspace(0, s[-1], k + 1)
        for a, b in zip(e[:-1], e[1:]):
            t = np.linspace(a, b, max(9, int(b - a) + 1))
            out.append(np.stack([np.interp(t, s, p[:, i]) for i in range(3)], 1))
            own.append(j)
    return out, np.array(own, int)


def frames(p):
    t = nd.gaussian_filter1d(np.gradient(p, axis=0), 2, axis=0, mode="nearest")
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    a = np.cross(t, np.where(np.abs(t[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return t, a, np.cross(t, a)


RING = np.arange(8) * np.pi / 4


def tube_scores(vol, ps, rs, chunk=4000):
    """Per piece: z (centre minus surround, in local noise units), sides (of 8, how many are darker than the centre), run (share of the
    path whose contrast is at least a quarter of the average, so dots joined by a line fail), weak (contrast of the
    weakest tenth of the path relative to its average)."""
    out = []
    vol = np.asarray(vol, np.float32)
    for p, r in zip(ps, rs):
        t, a, b = frames(p)
        r = float(np.clip(r, 1.0, 8.0))
        c = [p] + [p + 0.6 * r * (np.cos(q) * a + np.sin(q) * b) for q in RING[::2]]
        R = [[p + d * (np.cos(q) * a + np.sin(q) * b) for d in (2 * r + 2.5, 2 * r + 4.5)] for q in RING]
        n = len(p)
        X = np.concatenate(c + [x for q in R for x in q])
        v = at(vol, X)
        cv = v[: 5 * n].reshape(5, n)
        C = cv.max(0) if r > 4 else cv.mean(0)
        S = v[5 * n :].reshape(8, 2, n).mean(1)
        m = S.mean(1)
        sd = np.sqrt(np.median((S - m[:, None]) ** 2) / 0.455) + 1e-3
        cs = nd.uniform_filter1d(C - np.median(S, 0), 5, mode="nearest")
        gap = 0.25 * max(float(cs.mean()), 1e-6)
        out.append(
            (
                (C.mean() - np.median(m)) / (sd / np.sqrt(n / 3)),
                int((C.mean() > m + 1.0 * sd / np.sqrt(n / 3)).sum()),
                float((cs > gap).mean()),
                float(np.percentile(cs, 10) / max(float(cs.mean()), 1e-6)),
            )
        )
    return np.array(out)


SOLID = 0.3  # chosen on the synthetic stacks


def passes(s, z=3.0):
    return (s[:, 0] >= z) & (s[:, 1] >= 7) & (s[:, 2] >= 0.8)


def shifted(ps, tree, shape, seed=0, lo=15, hi=45, clear=10.0):
    """The same pieces moved sideways to places with no traced vessel: what the test gives by chance."""
    g = np.random.default_rng(seed)
    out = []
    idx = []
    for j, p in enumerate(ps):
        for _ in range(12):
            a = g.uniform(0, 2 * np.pi)
            d = g.uniform(lo, hi)
            q = p + [0, d * np.sin(a), d * np.cos(a)]
            if (
                (q[:, 1:] > 3).all()
                and (q[:, 1:] < np.array(shape[1:]) - 4).all()
                and tree.query(q)[0].min() > clear
            ):
                out.append(q)
                idx.append(j)
                break
    return out, np.array(idx, int)


def agreement(P, w, Q, tol=3.0):
    """Share of the length (P, w) that has a point of Q within tol voxels."""
    return (
        float((w * (cKDTree(Q).query(P, distance_upper_bound=tol)[0] <= tol)).sum() / w.sum())
        if len(P) and len(Q)
        else float("nan")
    )


def structure(G):
    """Network statistics from a graph with x, y, z on nodes and length, radius on edges."""
    import networkx as nx

    L = sum(d["length"] for *_, d in G.edges(data=True))
    deg = np.array([d for _, d in G.degree()])
    C = sorted(
        (sum(d["length"] for *_, d in G.subgraph(c).edges(data=True)) for c in nx.connected_components(G)),
        reverse=True,
    )
    big = sum(c for c in C if c >= 300)
    E = [
        (np.linalg.norm([G.nodes[u][k] - G.nodes[v][k] for k in "xyz"]), d["length"])
        for u, v, d in G.edges(data=True)
        if u != v and d["length"] >= 10
    ]
    return dict(
        length=L,
        networks=len(C),
        in_large_networks=big / L,
        largest_network=C[0] / L,
        branch_points=int((deg >= 3).sum()),
        three_way=float((deg == 3).sum() / max((deg >= 3).sum(), 1)),
        free_ends_per_1000=1000 * float((deg == 1).sum()) / L,
        branch_points_per_1000=1000 * float((deg >= 3).sum()) / L,
        loops=G.number_of_edges() - G.number_of_nodes() + len(C),
        tortuosity=float(np.median([l / max(c, 1e-6) for c, l in E])),
    )


def check(raw01, rows, G=None, sample=2000, seed=0):
    """Label-free quality report for any SWC on its image: how much of it is a tube in 3D, against moved copies of itself."""
    from .swc import paths

    B = paths(rows)
    ps, own = pieces([b[:, :3] for b in B], 24.0)
    rs = np.array([np.median(B[j][:, 3]) for j in own])
    g = np.random.default_rng(seed)
    k = g.choice(len(ps), min(sample, len(ps)), replace=False)
    ps_, rs_ = [ps[j] for j in k], rs[k]
    w = np.array([plen(p) for p in ps_])
    s = tube_scores(raw01, ps_, rs_)
    q, i = shifted(ps_, cKDTree(np.concatenate(ps)), raw01.shape, seed)
    c = tube_scores(raw01, q, rs_[i])
    f = lambda s, w: dict(
        tube=float(np.average(passes(s), weights=w)),
        continuous=float(np.average(passes(s) & (s[:, 3] >= SOLID), weights=w)),
    )
    r = dict(traced=f(s, w), moved_copies=f(c, w[i]) if len(q) else None)
    if G is not None:
        r["structure"] = structure(G)
    return r
