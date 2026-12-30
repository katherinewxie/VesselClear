"""Automatic training labels for the artifact-aware network. These are NOT human labels.

vessel: 1 = confident vessel, 0 = confident background or artifact, 2 = ignore (no loss there)
hair:   1 = hair, 0 = no hair, 2 = ignore
wide:   1 = wide vessel (target of the coarse scale)
Confident vessels are traced segments that follow a manual (neuTube) trace, or long, bright, well-connected ones away from
hairs. Anything doubtful is ignored rather than guessed.
"""

from __future__ import annotations
import networkx as nx
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from ..network import FULL, per_slice


def _draw(shape, paths):
    m = np.zeros(shape, bool)
    for p in paths:
        i = np.clip(np.rint(p).astype(int), 0, np.array(shape) - 1)
        m[tuple(i.T)] = True
    return m


def grow(m, r, rz=1):
    """Dilate by r voxels in XY and rz slices."""
    o = per_slice(lambda s: nd.distance_transform_edt(~s) <= r if s.any() else s, m)
    return nd.binary_dilation(o, np.ones((2 * rz + 1, 1, 1), bool)) if rz else o


def tighten(vessel, fine, wide):
    """Shrink confident vessels to the body seen at full resolution, so centerlines stay sharp and neighbours stay apart.
    Just outside is background again; the inside of a hollow vessel is ignored."""
    from ..network import close_slices

    core = (vessel == 1) & ((fine > 128) | wide)
    inside = close_slices(core, 3.0) & ~core
    out = vessel.copy()
    shell = (vessel != 0) & ~core & grow(core, 6)
    out[(vessel == 1) & ~core] = 2
    out[shell & (fine < 50) & ~inside] = 0
    return out


def make_labels(M, V, info, manual=None, listed_hair=None):
    """M: maps, V: traced graph, info: masks from pipeline.trace, manual / listed_hair: [n, 3] (z, y, x) points or None."""
    full, wide, edt2 = info["full"], info["wide"], info["edt2"]
    shape = full.shape
    prob = np.maximum(M["fine"], M["medium"])
    hair = M.get("hair")
    hair = hair if hair is not None and hair.any() else None
    comp = {}
    for c in nx.connected_components(V):
        s = sum(d["length"] for *_, d in V.subgraph(c).edges(data=True))
        for n in c:
            comp[n] = s
    tree = cKDTree(manual) if manual is not None and len(manual) else None
    good, doubt, dots = [], [], []
    for u, v, d in V.edges(data=True):
        near = (
            tree is not None and float((tree.query(d["path"], distance_upper_bound=4.0)[0] < 4).mean()) >= 0.5
        )
        clear = (
            d["z"] >= 4 and d["cont"] >= 2 and d["length"] >= 20 and comp[u] >= 300 and d["hair_frac"] < 0.2
        )
        (good if near or clear else dots if comp[u] < 40 and not near else doubt).append(d["path"])
    # a voxel of the vessel mask belongs to the nearest centerline
    lines = np.zeros(shape, np.uint8)
    for k, P in ((3, dots), (2, doubt), (1, good)):
        lines[_draw(shape, P)] = k
    dist, i = nd.distance_transform_edt(lines == 0, return_indices=True)
    owner = lines[tuple(i)]
    reach = np.maximum(edt2, 2.0) + 3
    body = full | (prob > 128)
    near_line = body & (dist <= np.maximum(reach, 5))
    vessel = np.where((prob < 40) & (M["coarse"] < 90), 0, 2).astype(np.uint8)
    pos = near_line & (owner == 1)
    vessel[pos] = 1
    vessel[near_line & (owner == 2)] = 2
    man = grow(_draw(shape, [manual]), 4) if tree is not None else np.zeros(shape, bool)
    vessel[man & (prob > 50)] = 1
    vessel[man & (vessel == 0)] = 2
    # isolated dots: small mask components far from any confident vessel
    far = (
        nd.distance_transform_edt(~(vessel == 1)[:, ::2, ::2], sampling=(2, 1, 1))
        .repeat(2, 1)
        .repeat(2, 2)[:, : shape[1], : shape[2]]
        > 6
    )
    lb, n = nd.label(prob > 90, FULL)
    keep = np.zeros(n + 1, bool)
    for j, b in enumerate(nd.find_objects(lb), 1):
        keep[j] = max(b[1].stop - b[1].start, b[2].stop - b[2].start) <= 16 and b[0].stop - b[0].start <= 8
    vessel[keep[lb] & far & (vessel != 1)] = 0
    h = np.zeros(shape, np.uint8)
    if hair is not None:
        v1 = vessel == 1
        edge = grow(hair, 5, 0)
        h[grow(hair, 10)] = 2
        h[hair] = 1
        h[grow(v1, 1, 0) & (h == 1)] = 2
        strong = _draw(
            shape,
            [
                d["path"]
                for *_, d in V.edges(data=True)
                if d["hair_frac"] > 0.3 and d["hair_align"] < 0.7 and d["z"] >= 6
            ],
        )
        strong = grow(strong, 6)
        v0 = edge & ~grow(v1, 3) & ~strong
        vessel[v0] = 0
    if listed_hair is not None and len(listed_hair):
        q = grow(_draw(shape, [listed_hair]), 6) & ~grow(vessel == 1, 2)
        vessel[q] = 0
        h[q] = 1
    w = wide & (vessel == 1)
    return dict(vessel=tighten(vessel, M["fine"], w), hair=h, wide=w.astype(np.uint8))


def hair_layer(norm, hair, vessel, removed):
    """Real hair signal (texture included) lifted off its background, for pasting onto hair-free images. uint8 in, uint8 out."""
    ves = grow(vessel == 1, 4, 1)

    def one(v, h, q, smooth):
        if not h.any():
            return np.zeros_like(v)
        v, o = v.astype(np.float32), (~h).astype(np.float32)
        bg = nd.gaussian_filter(v * o, 20) / np.maximum(nd.gaussian_filter(o, 20), 0.02)
        soft = nd.gaussian_filter((nd.distance_transform_edt(~h) <= 4).astype(np.float32), 1.5)
        return np.clip(np.where(q, smooth, v - bg) * soft, 0, 255).astype(np.uint8)

    return per_slice(one, norm, hair, ves, removed)
