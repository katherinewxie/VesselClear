"""Graph -> SWC forest + loop list. 0-based voxel coordinates, x y z order."""

from __future__ import annotations
import csv
import numpy as np
import networkx as nx


def resample(p, r, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if s[-1] == 0:
        return p[:1], r[:1]
    n = max(1, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, p[:, i]) for i in range(3)], 1), np.interp(t, s, r)


def to_swc(G, step=3.0):
    """Returns (rows [id type x y z r parent], loops [(a, b, length)]). Each loop is cut at its least
    confident edge: the cut edge is still written, only its last link is moved to the loop list."""
    rows, loops, nid = [], [], {}
    from .network import oriented

    for u, v, k, d in G.edges(keys=True, data=True):
        d["_w"] = d["length"] * (1.2 - min(d.get("prob", 1.0), 1.0)) if "length" in d else 1.0

    def add(p, r, par):
        rows.append((len(rows) + 1, 0, p[2], p[1], p[0], max(float(r), 0.1), par))
        return len(rows)

    for comp in sorted(nx.connected_components(G), key=len, reverse=True):
        S = G.subgraph(comp)
        if S.number_of_edges() == 0:
            continue
        conf = {(u, v, k): d.get("prob", 1.0) for u, v, k, d in S.edges(keys=True, data=True)}
        T = nx.MultiGraph()
        T.add_nodes_from(S)
        uf = nx.utils.UnionFind(S)
        rest = []
        for e in sorted(conf, key=lambda e: -conf[e]):
            if e[0] != e[1] and uf[e[0]] != uf[e[1]]:
                uf.union(e[0], e[1])
                T.add_edge(*e)
            else:
                rest.append(e)
        root = max(S, key=lambda n: S.degree(n))
        e0 = next(iter(S.edges(root, keys=True)))
        nid[root] = add(S.nodes[root]["p"], np.median(S.edges[e0]["r"]), -1)
        for a, b, k in nx.edge_bfs(T, root):
            if b in nid:
                a, b = b, a
            if b in nid:
                continue
            d = S.edges[a, b, k]
            p = oriented(G, a, b, k)
            r = d["r"] if np.allclose(p[0], d["path"][0]) else d["r"][::-1]
            q, qr = resample(p, r, step)
            par = nid[a]
            for x, y in zip(q[1:], qr[1:]):
                par = add(x, y, par)
            nid[b] = par
        for a, b, k in rest:
            d = S.edges[a, b, k]
            p = oriented(G, a, b, k) if a != b else d["path"]
            r = d["r"] if np.allclose(p[0], d["path"][0]) else d["r"][::-1]
            q, qr = resample(p, r, step)
            par = nid[a]
            for x, y in zip(q[1:-1], qr[1:-1]):
                par = add(x, y, par)
            loops.append((par, nid[b], float(np.linalg.norm(q[-1] - q[-2])) if len(q) > 1 else 0.0))
    return np.array(rows, float).reshape(-1, 7), loops


def validate(rows):
    if len(rows) == 0:
        return []
    e = []
    ids = rows[:, 0].astype(int)
    par = rows[:, 6].astype(int)
    seen = set()
    if len(set(ids)) != len(ids):
        e.append("duplicate ids")
    if not np.isfinite(rows).all():
        e.append("non-finite values")
    if (rows[:, 5] <= 0).any():
        e.append("radius <= 0")
    for i, p in zip(ids, par):
        if p != -1 and p not in seen:
            e.append(f"node {i}: parent {p} not listed before it")
            break
        seen.add(i)
    return e


def write(path, rows, header=""):
    err = validate(rows)
    if err:
        raise ValueError(f"invalid SWC: {err}")
    with open(path, "w") as f:
        f.write(
            "".join(f"# {x}\n" for x in header.splitlines()) + "# id type x y z radius parent (0-based)\n"
        )
        for r in rows:
            f.write(f"{int(r[0])} {int(r[1])} {r[2]:.3f} {r[3]:.3f} {r[4]:.3f} {r[5]:.3f} {int(r[6])}\n")


def write_loops(path, loops):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id_a", "node_id_b", "length"])
        w.writerows((a, b, round(l, 3)) for a, b, l in loops)


def paths(d):
    """SWC rows -> unbranched paths of (z, y, x, radius)."""
    kids, row = {}, {int(r[0]): r for r in d}
    for r in d:
        kids.setdefault(int(r[6]), []).append(int(r[0]))
    out = []
    for i in row:
        if len(kids.get(i, [])) != 1 or int(row[i][6]) not in row:
            for c in kids.get(i, []):
                p = [i, c]
                while len(kids.get(p[-1], [])) == 1:
                    p.append(kids[p[-1]][0])
                out.append(np.array([[row[q][4], row[q][3], row[q][2], row[q][5]] for q in p]))
    return out
