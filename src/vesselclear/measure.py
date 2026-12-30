"""Vessel measurements by size class and depth layer, and group tables.

Depth is counted from the local tissue surface, not from the first slice. All densities are per tissue volume:
length per million voxels, or mm per mm3 when a voxel size in micrometers is given.
"""

from __future__ import annotations
import numpy as np
import networkx as nx
from edt import edt as edt3d
from scipy import ndimage as nd

LAYERS = {"0-10": (0, 10), "10-20": (10, 20), "0-20": (0, 20), "20-40": (20, 40)}
SMALL, WIDE = 4.0, 8.0  # radius limits: small <= SMALL < medium <= WIDE < wide


def surface(stack, frac=0.5, step=4, search=45):
    """Local tissue surface and tissue mask.

    The surface is the first slice where the blurred column reaches `frac` of its own maximum within the first `search`
    slices. Returns (depth of the surface [y, x], tissue mask [y, x]).
    """
    f = stack[:, ::step, ::step].astype(np.float32)
    f = np.stack([nd.gaussian_filter(q, 16 / step) for q in f])
    f = nd.gaussian_filter1d(f, 1, axis=0)[:search]
    m = f.max(0)
    z = (f >= frac * m).argmax(0).astype(np.float32)
    z = nd.gaussian_filter(nd.median_filter(z, 9), 4)
    ok = m > 0.35 * np.median(m)
    Y, X = stack.shape[1:]
    grow = lambda a, t: np.kron(a, np.ones((step, step), t))[:Y, :X]
    return grow(z, np.float32), grow(ok, bool)


def points(rows):
    """Sample every SWC link about once per voxel: positions (x, y, z), length each stands for, radius, child node id."""
    ix = {int(r[0]): i for i, r in enumerate(rows)}
    k = np.array([int(r[6]) in ix for r in rows], bool)
    a = rows[k]
    b = rows[[ix[int(p)] for p in a[:, 6]]]
    L = np.linalg.norm(a[:, 2:5] - b[:, 2:5], axis=1)
    n = np.maximum(1, np.rint(L)).astype(int)
    i = np.repeat(np.arange(len(a)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[i]
    return (
        b[i, 2:5] + t[:, None] * (a[i, 2:5] - b[i, 2:5]),
        (L / n)[i],
        ((a[:, 5] + b[:, 5]) / 2)[i],
        a[i, 0].astype(int),
    )


def _index(P, shape):
    return tuple(np.clip(np.rint(P[:, ::-1]).astype(int), 0, np.array(shape) - 1).T)


def measure(
    rows,
    stack,
    graph=None,
    hair=None,
    drop=(),
    layers=None,
    small=SMALL,
    wide=WIDE,
    voxel=None,
    shift=0.0,
    distance=True,
):
    """Measure one trace.

    rows   SWC rows in voxel coordinates
    stack  the image, used only to find the tissue surface
    graph  network written by `trace` (branch points, segment lengths); optional
    hair   boolean hair mask; optional. Without it, everything about hair is NaN (unknown), never 0
    drop   ids of nodes to leave out
    voxel  (x, y, z) size in micrometers; `small`, `wide` are then micrometers too. Layers are always in slices
    distance  also compute the mean distance from tissue to the nearest vessel (the slowest step)
    shift  moves the surface down by this many slices, to test how much the result depends on it
    """
    layers = layers or LAYERS
    shape = stack.shape
    vx = np.array(voxel or (1.0, 1.0, 1.0), float)
    zs, ok = surface(stack)
    dep = np.arange(shape[0])[:, None, None] - (
        zs[None] + shift
    )  # double precision: flat areas sit on slice limits
    known = hair is not None
    hair = hair.astype(bool) if known else np.zeros(shape, bool)

    P, w, r, node = points(rows)
    if voxel is not None:  # physical length of every sample
        ix = {int(q[0]): i for i, q in enumerate(rows)}
        d = {int(q[0]): q[2:5] - rows[ix[int(q[6])]][2:5] for q in rows if int(q[6]) in ix}
        ratio = {i: np.linalg.norm(v * vx) / max(np.linalg.norm(v), 1e-9) for i, v in d.items()}
        w, r = w * np.array([ratio[i] for i in node]), r * vx[0]
    drop = set(drop)
    if drop:
        k = np.array([i not in drop for i in node])
        P, w, r = P[k], w[k], r[k]
    i = _index(P, shape)
    D, K, inh = dep[i], ok[i[1:]], hair[i]
    if distance:
        line = np.zeros(shape, bool)
        line[i] = True
        # exact Euclidean distance to the nearest traced voxel, on every second pixel
        edt = edt3d(
            ~line[:, ::2, ::2], anisotropy=(vx[2], 2 * vx[1], 2 * vx[0]), black_border=False, parallel=4
        )
    tissue = ok[None] & (dep >= 0)
    top, bottom = float(zs.min() + shift), float(zs.max() + shift)
    unit = float(np.prod(vx)) / 1e6

    if graph is not None:
        pos = lambda n: np.array([graph.nodes[n][q] for q in "xyz"])
        J = np.array([pos(n) for n in graph if graph.degree(n) >= 3]).reshape(-1, 3)
        j = _index(J, shape)
        dJ, kJ = dep[j], ok[j[1:]]
        S = [
            (pos(u), pos(v), e["length"], e["radius"] * vx[0])
            for u, v, e in graph.edges(data=True)
            if e["length"] >= 10
        ]
        m = _index(np.array([(a + b) / 2 for a, b, *_ in S]).reshape(-1, 3), shape)
        dM, kM = dep[m], ok[m[1:]]
        sl, sr = np.array([s[2] for s in S]), np.array([s[3] for s in S])
        tort = np.array([s[2] / max(np.linalg.norm(s[0] - s[1]), 1.0) for s in S])

    out = {}
    for name, (lo, hi) in layers.items():
        z = slice(max(0, int(top + lo)), min(shape[0], int(bottom + hi) + 2))  # slices this layer can reach
        T = tissue[z] & (dep[z] >= lo) & (dep[z] < hi)
        voxels, in_hair = int(T.sum()), int((T & hair[z]).sum())
        V, Vh = voxels * unit, (voxels - in_hair) * unit
        if V == 0:
            continue
        q = K & (D >= lo) & (D < hi)
        s, md, wd = r <= small, (r > small) & (r <= wide), r > wide
        den = lambda k: float(w[q & k].sum() / V)
        out_h = lambda k: float(w[q & k & ~inh].sum() / Vh) if Vh and known else float("nan")
        total = w[q].sum()
        o = dict(
            tissue=float(V),
            small=den(s),
            medium=den(md),
            wide=den(wd),
            total=den(r > 0),
            small_outside_hair=out_h(s),
            medium_outside_hair=out_h(md),
            wide_outside_hair=out_h(wd),
            total_outside_hair=out_h(r > 0),
            small_share=float(w[q & s].sum() / total) if total else float("nan"),
            radius=(
                float(np.median(np.repeat(r[q], np.maximum(1, np.rint(w[q] * 2)).astype(int))))
                if total
                else float("nan")
            ),
            distance=float(edt[z][T[:, ::2, ::2]].mean()) if distance else float("nan"),
            hair_volume=in_hair / voxels if known else float("nan"),
            radius_hist=(np.histogram(r[q], np.arange(0, 16.5, 0.5) * vx[0], weights=w[q])[0] / V).tolist(),
        )
        if graph is not None:
            g = kM & (dM >= lo) & (dM < hi) & (sr <= small)
            o.update(
                branch=float((kJ & (dJ >= lo) & (dJ < hi)).sum() / V),
                segment_length=float(np.median(sl[g])) if g.any() else float("nan"),
                tortuosity=float(np.median(tort[g])) if g.any() else float("nan"),
            )
        out[name] = o
    # per-slice profile: count voxels and sum lengths by whole slice below the surface
    n = min(40, shape[0])
    bins = np.where(tissue & (dep < n), dep, n).astype(np.int16)
    count = np.bincount(bins.ravel(), minlength=n + 1)[:n]
    hairs = np.bincount(bins[hair], minlength=n + 1)[:n]
    inside = K & (D >= 0) & (D < n)
    level = np.where(inside, D, n).astype(int)
    classes = dict(small=r <= small, medium=(r > small) & (r <= wide), wide=r > wide)
    sums = {c: np.bincount(level[k], w[k], minlength=n + 1)[:n] for c, k in classes.items()}
    sums_out = {c: np.bincount(level[k & ~inh], w[k & ~inh], minlength=n + 1)[:n] for c, k in classes.items()}
    prof = []
    for k in range(n):
        V, Vh = count[k] * unit, (count[k] - hairs[k]) * unit
        e = dict(depth=k, tissue=float(V), hair=float(hairs[k] / max(count[k], 1)) if known else float("nan"))
        for c in classes:
            e[c] = float(sums[c][k] / V) if V else 0.0
            e[c + "_outside_hair"] = (float(sums_out[c][k] / Vh) if Vh else 0.0) if known else float("nan")
        prof.append(e)
    return dict(
        units="um" if voxel is not None else "voxel",
        limits=dict(small=small, wide=wide),
        surface_p5_p50_p95=np.percentile(zs[ok], [5, 50, 95]).tolist(),
        layers=out,
        profile=prof,
    )


def group_table(
    entries, layer="0-20", keys=("small", "medium", "wide", "total", "branch", "distance", "hair_volume")
):
    """Compare groups. `entries`: list of dict(name, group, sample, measures) with `measures` from `measure`.

    Stacks are averaged within a sample first, then samples within a group, because positions of one animal are not
    independent. No significance test is made. Returns a list of dicts, one per measurement.
    """
    groups = list(dict.fromkeys(e["group"] for e in entries))
    rows = []
    for k in keys:
        x = {e["name"]: e["measures"]["layers"][layer].get(k, float("nan")) for e in entries}
        by = {}
        for e in entries:
            by.setdefault(e["group"], {}).setdefault(e["sample"], []).append(x[e["name"]])
        mean = {g: float(np.mean([np.mean(v) for v in s.values()])) for g, s in by.items()}
        row = dict(
            layer=layer, measurement=k, stacks=x, mean=mean, samples={g: len(s) for g, s in by.items()}
        )
        if len(groups) == 2:
            a, b = groups
            va, vb = ([x[e["name"]] for e in entries if e["group"] == g] for g in groups)
            row["change_pct"] = 100 * (mean[b] / mean[a] - 1) if mean[a] else float("nan")
            row["separated"] = bool(
                max(vb) < min(va) or min(vb) > max(va)
            )  # every stack of b on one side of every a
        rows.append(row)
    return rows


def load_graph(path):
    g = nx.read_graphml(path)
    return g if g.is_multigraph() else nx.MultiGraph(g)
