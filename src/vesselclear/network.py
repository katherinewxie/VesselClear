"""Centerline network: masks -> graph -> cleaned graph. Paths are float [n, 3] (z, y, x); graph nodes are ints
with attribute p; edges of an nx.MultiGraph carry path (from u to v), r (radius per point) and attributes."""

from __future__ import annotations
import numpy as np
import networkx as nx
from scipy import ndimage as nd
from scipy.spatial import cKDTree

FULL = np.ones((3, 3, 3), bool)


def per_slice(f, *vols, workers=6):
    """np.stack([f(slice) ...]) over z, in threads (scipy's filters release the GIL)."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(f, *vols)))


def plen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def at(vol, p, order=1):
    return nd.map_coordinates(vol, np.asarray(p, float).T, order=order, mode="nearest", output=np.float32)


# ---------- masks ----------
def close_slices(m, r):
    """Per-slice closing with a disk: bridges the two walls of a hollow vessel up to 2r apart."""
    k = int(r) + 2

    def one(s):
        if not s.any():
            return np.zeros_like(s)
        d = nd.distance_transform_edt(~np.pad(s, k)) <= r
        return (nd.distance_transform_edt(np.pad(d, 1, constant_values=True)) > r)[1:-1, 1:-1][k:-k, k:-k] | s

    return per_slice(one, m)


def split_wide(mask, coarse_mask, r_wide=7.0, r_max=24.0, min_elong=3.0):
    """Separate wide vessels from thin ones. Holes and hollow walls are filled per slice first.
    Returns (wide mask, rejected wide regions). Regions too thick or not elongated are not vessels."""
    m = mask | coarse_mask

    def one(s):
        s = nd.binary_closing(np.pad(s, 3), iterations=1)[3:-3, 3:-3]
        f = nd.binary_fill_holes(s) & ~s
        if f.any():
            lb, n = nd.label(f)
            a = np.bincount(lb.ravel())
            ok = a < 500
            ok[0] = False
            s = s | ok[lb]
        d = nd.distance_transform_edt(np.pad(s, 1))[1:-1, 1:-1]
        core = d >= r_wide
        return (nd.distance_transform_edt(~core) <= r_wide) & s if core.any() else np.zeros_like(s)

    out = per_slice(one, m)
    lb, n = nd.label(out, FULL)
    keep = np.zeros(n + 1, bool)
    rej = np.zeros(n + 1, bool)
    for i, b in enumerate(nd.find_objects(lb), 1):
        c = lb[b] == i
        fp = c.any(0)
        d = nd.distance_transform_edt(np.pad(fp, 1))
        r = float(d.max())
        d2 = max(nd.distance_transform_edt(np.pad(s, 1)).max() for s in c)
        ext = np.hypot(*fp.shape)
        el = max(ext / (2 * d2), len(c) / (2 * d2)) if d2 else 0
        keep[i] = d2 <= r_max and el >= min_elong
        rej[i] = not keep[i]
    return keep[lb], rej[lb]


def skeleton_graph(skel):
    """Voxel skeleton -> MultiGraph; touching junction voxels become one node."""
    s = np.pad(skel.astype(bool), 1)
    I = np.argwhere(s)
    G = nx.MultiGraph()
    if len(I) == 0:
        return G
    ix = np.full(s.shape, -1, np.int32)
    ix[tuple(I.T)] = np.arange(len(I))
    off = np.argwhere(FULL) - 1
    off = off[(off != 0).any(1)]
    nb = np.stack([ix[tuple((I + o).T)] for o in off], 1)
    deg = (nb >= 0).sum(1)
    I = I - 1.0
    J = deg > 2
    jl = np.zeros(len(I), int)
    # cluster junction voxels
    a, b = np.nonzero(nb >= 0)
    e = np.c_[a, nb[a, b]]
    g = nx.Graph()
    g.add_nodes_from(np.where(J)[0])
    g.add_edges_from(e[J[e[:, 0]] & J[e[:, 1]]])
    node_of = {}
    k = 0
    for c in nx.connected_components(g):
        c = list(c)
        G.add_node(k, p=I[c].mean(0))
        node_of.update({q: k for q in c})
        k += 1
    seen = np.zeros(len(I), bool)
    N = [r[r >= 0] for r in nb]

    def walk(a, b):
        """follow from a (terminal or junction) through b until a terminal or junction"""
        P = [a, b]
        while not J[P[-1]] and deg[P[-1]] == 2:
            q = [x for x in N[P[-1]] if x != P[-2]]
            if not q:
                break
            if q[0] == P[0]:
                if J[P[0]]:
                    P.append(q[0])
                break
            P.append(q[0])
        return P

    def node(q):
        nonlocal k
        if q not in node_of:
            G.add_node(k, p=I[q])
            node_of[q] = k
            k += 1
        return node_of[q]

    done = set()
    for a in np.where(J | (deg == 1))[0]:
        for b in N[a]:
            if J[a] and J[b]:
                continue
            P = walk(a, b)
            key = tuple(sorted(((P[0], P[1]), (P[-1], P[-2]))))
            if key in done:
                continue
            done.add(key)
            seen[P] = True
            u, v = node(P[0]), node(P[-1])
            p = I[P].copy()
            p[0], p[-1] = G.nodes[u]["p"], G.nodes[v]["p"]
            G.add_edge(u, v, path=p)
    for a in np.where((deg == 2) & ~seen)[0]:  # pure rings
        if seen[a]:
            continue
        P = walk(a, N[a][0])
        seen[P] = True
        u = node(a)
        G.add_edge(u, u, path=I[P + [a]])
    return G


def wide_graph(wide):
    """Single centerlines for wide vessels (TEASAR), already with radii from the mask."""
    import kimimaro

    G = nx.MultiGraph()
    lb, n = nd.label(wide, FULL)
    if n == 0:
        return G
    sk = kimimaro.skeletonize(
        lb.astype(np.uint32),
        teasar_params=dict(
            scale=2.0,
            const=12,
            pdrf_scale=100000,
            pdrf_exponent=4,
            soma_detection_threshold=1e9,
            soma_acceptance_threshold=1e9,
            soma_invalidation_scale=1,
            soma_invalidation_const=1,
        ),
        dust_threshold=300,
        anisotropy=(1, 1, 1),
        fix_branching=True,
        progress=False,
        parallel=1,
    )
    k = 0
    for s in sk.values():
        g = nx.Graph()
        g.add_edges_from(s.edges.tolist())
        V = s.vertices.astype(float)
        key = [q for q in g if g.degree(q) != 2] or [next(iter(g))]
        m = {}
        for q in key:
            G.add_node(k, p=V[q])
            m[q] = k
            k += 1
        done = set()
        for q in key:
            for b in g[q]:
                P = [q, b]
                while g.degree(P[-1]) == 2 and P[-1] not in m:
                    P.append(next(x for x in g[P[-1]] if x != P[-2]))
                e = tuple(sorted(((P[0], P[1]), (P[-1], P[-2]))))
                if e not in done:
                    done.add(e)
                    G.add_edge(m[P[0]], m[P[-1]], path=V[P], wide=True)
    return G


# ---------- graph edits ----------
def oriented(G, u, v, k):
    """edge path running from u to v"""
    p = G.edges[u, v, k]["path"]
    return p if np.linalg.norm(p[0] - G.nodes[u]["p"]) <= np.linalg.norm(p[-1] - G.nodes[u]["p"]) else p[::-1]


def merge_chains(G):
    """Remove degree-2 nodes, joining their two edges when both are wide or both are thin."""
    for n in list(G.nodes):
        if n not in G or G.degree(n) != 2:
            continue
        E = list(G.edges(n, keys=True))
        if len(E) != 2:
            continue
        (_, a, ka), (_, b, kb) = E
        da, db = G.edges[n, a, ka], G.edges[n, b, kb]
        if da.get("wide", False) != db.get("wide", False) or a == n or b == n:
            continue
        p = np.r_[oriented(G, n, a, ka)[::-1], oriented(G, n, b, kb)[1:]]
        at_ = {k: v for k, v in da.items() if k in ("wide",)}
        j = [*da.get("joined", []), *db.get("joined", [])]
        G.remove_node(n)
        G.add_edge(a, b, path=p, **at_, **({"joined": j} if j else {}))
    return G


def prune(G, radius_at, base=8.0, factor=1.6, loop_len=26.0, rounds=3):
    """Drop spurs short relative to the local radius, and tiny false loops."""
    for _ in range(rounds):
        cut = []
        for u, v, k, d in G.edges(keys=True, data=True):
            L = plen(d["path"])
            du, dv = G.degree(u), G.degree(v)
            if (du == 1) != (dv == 1) and max(du, dv) > 2:
                j = v if du == 1 else u
                if L < max(base, factor * radius_at(G.nodes[j]["p"]) + 3):
                    cut.append((u, v, k))
            elif u == v and L < loop_len:
                cut.append((u, v, k))
        G.remove_edges_from(cut)
        par = []
        for u, v in {tuple(sorted((a, b))) for a, b in G.edges() if a != b}:
            ks = sorted(G[u][v], key=lambda k: plen(G.edges[u, v, k]["path"]))
            for k in ks[1:]:
                if plen(G.edges[u, v, ks[0]]["path"]) + plen(G.edges[u, v, k]["path"]) < max(
                    loop_len, 5 * radius_at(G.nodes[u]["p"])
                ):
                    par.append((u, v, k))
        G.remove_edges_from(par)
        G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
        merge_chains(G)
        if not cut and not par:
            break
    return G


def contract_short(G, radius_at, base=4.0):
    """Merge clusters of false junctions: junctions joined by an edge shorter than the local radius."""
    for u, v, k in sorted(G.edges(keys=True), key=lambda e: plen(G.edges[e]["path"])):
        if u == v or not G.has_edge(u, v, k):
            continue
        if (
            G.degree(u) > 2
            and G.degree(v) > 2
            and plen(G.edges[u, v, k]["path"]) < max(base, 0.9 * radius_at(G.nodes[u]["p"]))
        ):
            c = (G.nodes[u]["p"] + G.nodes[v]["p"]) / 2
            if G[u][v][k].get("wide"):
                continue
            G.remove_edge(u, v, k)
            for a, b, kk, d in list(G.edges(v, keys=True, data=True)):
                p = oriented(G, v, b, kk).copy()
                G.remove_edge(a, b, kk)
                p[0] = c
                if b == v:
                    b = u
                    p[-1] = c
                G.add_edge(u, b, **{**d, "path": p})
            for _, b, kk in list(G.edges(u, keys=True)):
                p = oriented(G, u, b, kk).copy()
                p[0] = c
                if b == u:
                    p[-1] = c
                G.edges[u, b, kk]["path"] = p
            G.nodes[u]["p"] = c
            G.remove_node(v)
    return merge_chains(G)


def split_many(G, e, idxs):
    """Insert nodes at several path indices of one edge; returns {index: node}."""
    u, v, k = e
    p = oriented(G, u, v, k) if u != v else G.edges[e]["path"]
    d = {q: w for q, w in G.edges[e].items() if q != "path"}
    out = {}
    inner = sorted({int(i) for i in idxs if 0 < i < len(p) - 1})
    for i in idxs:
        if i <= 0:
            out[i] = u
        elif i >= len(p) - 1:
            out[i] = v
    if inner:
        G.remove_edge(u, v, k)
        prev, pn = 0, u
        for i in inner:
            n = max(G.nodes) + 1
            G.add_node(n, p=p[i].copy())
            G.add_edge(pn, n, path=p[prev : i + 1], **d)
            out[i] = n
            prev, pn = i, n
        G.add_edge(pn, v, path=p[prev:], **d)
    return out


def attach_thin(G, W, wide, reach=5.0, hug=7.0):
    """Join thin-vessel ends that touch a wide vessel to its centerline."""
    if W.number_of_edges() == 0:
        return G
    d = nd.distance_transform_edt(~wide).astype(np.float32)
    o = max(G.nodes, default=-1) + 1
    # leftovers of the wide vessel's own wall: thin edges that never leave its surroundings
    G.remove_edges_from(
        [(u, v, k) for u, v, k, q in G.edges(keys=True, data=True) if at(d, q["path"]).max() <= hug]
    )
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    ends = [n for n in G if G.degree(n) == 1 and at(d, [G.nodes[n]["p"]])[0] <= reach]
    H = nx.compose(G, nx.relabel_nodes(W, {n: n + o for n in W}))
    if not ends:
        return H
    E = [(u, v, k) for u, v, k, q in H.edges(keys=True, data=True) if q.get("wide")]
    P = [oriented(H, *e) for e in E]
    X = np.concatenate(P)
    own = np.repeat(np.arange(len(E)), [len(p) for p in P])
    idx = np.concatenate([np.arange(len(p)) for p in P])
    L, J = cKDTree(X).query([H.nodes[n]["p"] for n in ends])
    by = {}
    for n, l, j in zip(ends, L, J):
        if l <= 40:
            by.setdefault(own[j], []).append((n, int(idx[j]), l))
    for e, qs in by.items():
        c = split_many(H, E[e], [q[1] for q in qs])
        for n, i, l in qs:
            H.add_edge(
                n, c[i], path=np.linspace(H.nodes[n]["p"], H.nodes[c[i]]["p"], max(2, int(l))), stub=True
            )
    return H


def recenter(G, ridge, iters=15, step=0.5, max_shift=4.5):
    """Pull thin centerlines onto the brightest ridge of a lightly smoothed image. Each point climbs the
    gradient across the path, stays within max_shift of its start, and is smoothed along the path."""
    V = list(G.nodes)
    E = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if not d.get("wide") and not d.get("stub")]
    if not E:
        return G
    wideN = {n for u, v, d in G.edges(data=True) if d.get("wide") or d.get("stub") for n in (u, v)}

    def climb(x, x0, t=None):
        h = 1.0
        g = np.stack([at(ridge, x + h * e) - at(ridge, x - h * e) for e in np.eye(3)], 1)
        if t is not None:
            g -= (g * t).sum(1, keepdims=True) * t
        x = x + step * g / (np.linalg.norm(g, axis=1, keepdims=True) + 0.01 * ridge.max())
        d = x - x0
        n = np.linalg.norm(d, axis=1, keepdims=True)
        return np.clip(x0 + d * np.minimum(1, max_shift / np.maximum(n, 1e-6)), 0, np.array(ridge.shape) - 1)

    q0 = np.array([G.nodes[n]["p"] for n in V])
    q = q0.copy()
    mv = np.array([n not in wideN and G.degree(n) > 1 for n in V])
    for _ in range(iters):
        if mv.any():
            q[mv] = climb(q[mv], q0[mv])
    P = [G.edges[e]["path"] if e[0] == e[1] else oriented(G, *e) for e in E]
    for n, x in zip(V, q):
        G.nodes[n]["p"] = x
    n = np.cumsum([0] + [len(p) for p in P])
    X0 = np.concatenate(P).astype(float)
    X = X0.copy()
    own = np.repeat(np.arange(len(P)), np.diff(n))
    i = np.arange(len(X))
    a, b = np.maximum(i - 2, n[own]), np.minimum(i + 2, n[own + 1] - 1)
    for _ in range(iters):
        t = X[b] - X[a]
        t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
        X = climb(X, X0, t)
        l, r = np.maximum(i - 1, n[own]), np.minimum(i + 1, n[own + 1] - 1)
        X = 0.25 * X[l] + 0.5 * X + 0.25 * X[r]
    for j, e in enumerate(E):
        x = X[n[j] : n[j + 1]].copy()
        x[0], x[-1] = G.nodes[e[0]]["p"], G.nodes[e[1]]["p"]
        G.edges[e]["path"] = x
    for u, v, k, d in G.edges(keys=True, data=True):  # wide and stub ends follow their nodes
        if d.get("stub"):
            d["path"] = np.linspace(G.nodes[u]["p"], G.nodes[v]["p"], len(d["path"]))
    return G


def smooth_paths(G, s=2.0):
    """Gaussian smoothing along the path with fixed ends."""
    for u, v, k, d in G.edges(keys=True, data=True):
        p = oriented(G, u, v, k) if u != v else d["path"]
        if len(p) > 4:
            q = nd.gaussian_filter1d(np.r_[2 * p[0] - p[1:7][::-1], p, 2 * p[-1] - p[-7:-1][::-1]], s, axis=0)
            n = len(p[1:7])
            q = q[n : n + len(p)]
            q[0], q[-1] = p[0], p[-1]
            d["path"] = np.clip(q, p.min(0), p.max(0))
        else:
            d["path"] = p.copy()
    return G


# ---------- gap joining ----------
def tangent(G, n, reach=8):
    """Outward unit direction at a free end."""
    u, v, k = next(iter(G.edges(n, keys=True)))
    p = oriented(G, u, v, k)
    q = p[min(reach, len(p) - 1)]
    d = p[0] - q
    return d / max(np.linalg.norm(d), 1e-6)


def join_gaps(G, prob, blocked=None, max_gap=18.0, max_dz=5.0, cos_min=0.5, ev_mean=0.22, ev_min=0.06):
    """Join free ends to other ends (or to the side of a segment) when distance, direction and image
    evidence agree. `prob` is a soft vessel map; `blocked(path)` vetoes joins (e.g. along a hair)."""
    from skimage.graph import route_through_array

    ends = [n for n in G if G.degree(n) == 1]
    if not ends:
        return G, 0
    E = list(G.edges(keys=True))
    P = [oriented(G, *e) for e in E]
    own = np.repeat(np.arange(len(E)), [len(p) for p in P])
    idx = np.concatenate([np.arange(len(p)) for p in P])
    X = np.concatenate(P)
    t = cKDTree(X)
    T = {n: tangent(G, n) for n in ends}
    e_id = {}
    for i, (u, v, k) in enumerate(E):
        e_id.setdefault(u, set()).add(i)
        e_id.setdefault(v, set()).add(i)
    cand = []
    for n in ends:
        q = G.nodes[n]["p"]
        mine = e_id[n]
        best = {}
        for j in t.query_ball_point(q, max_gap):
            if own[j] in mine:
                continue
            d = X[j] - q
            L = np.linalg.norm(d)
            if L < 1e-6 or abs(d[0]) > max_dz:
                continue
            c = float(d @ T[n]) / L
            if c < cos_min and L > 4:
                continue
            s = L * (2 - c)
            if own[j] not in best or s < best[own[j]][0]:
                best[own[j]] = (s, j)
        cand += [(s, n, j) for s, j in best.values()]
    cand.sort(key=lambda c: c[0])
    used = set()
    plan = []
    for s, n, j in cand:
        if n in used:
            continue
        u, v, k = E[own[j]]
        i = idx[j]
        tgt = u if i == 0 else v if i == len(P[own[j]]) - 1 else None
        if tgt in used and G.degree(tgt) == 1:
            continue
        if (
            tgt is not None
            and G.degree(tgt) == 1
            and np.linalg.norm(X[j] - G.nodes[n]["p"]) > 6
            and float(-T[tgt] @ T[n]) < 0.2
        ):
            continue
        a, b = np.rint(G.nodes[n]["p"]).astype(int), np.rint(X[j]).astype(int)
        lo = np.maximum(np.minimum(a, b) - [2, 5, 5], 0)
        hi = np.minimum(np.maximum(a, b) + [3, 6, 6], prob.shape)
        b_ = tuple(slice(*q) for q in zip(lo, hi))
        w = prob[b_].astype(np.float32)
        r, _ = route_through_array(1 / (w + 0.03), a - lo, b - lo, fully_connected=True, geometric=True)
        r = np.array(r)
        val = w[tuple(r.T)]
        r = r + lo
        inner = val[1:-1] if len(val) > 2 else val
        if (
            plen(r.astype(float)) > 1.6 * np.linalg.norm(b - a) + 3
            or inner.mean() < ev_mean
            or np.percentile(inner, 10) < ev_min
            or (blocked is not None and blocked(r.astype(float)))
        ):
            continue
        used.add(n)
        if tgt is not None and G.degree(tgt) == 1:
            used.add(tgt)
        plan.append((n, own[j], i, tgt, r.astype(float), float(inner.mean())))
    byedge = {}
    for q in plan:
        byedge.setdefault(q[1], []).append(q)
    for e, qs in byedge.items():
        c = split_many(G, E[e], [q[2] for q in qs if q[3] is None])
        for n, _, i, tgt, r, ev in qs:
            w = tgt if tgt is not None else c[i]
            r = r.copy()
            r[0], r[-1] = G.nodes[n]["p"], G.nodes[w]["p"]
            G.add_edge(n, w, path=r, joined=[ev])
    return G, len(plan)
