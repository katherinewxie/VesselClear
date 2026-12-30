"""Evaluation against INCOMPLETE traces (shared by Phase 1 and Phase 2).

The SWCs miss many vessels and contain some hairs, so this module deliberately offers no
precision / Dice. It offers recall, a chance control, hair pickup, large-vessel checks and
amounts. Masks are [z, y, x]; points are (x, y, z), 0-based voxels.
"""

from __future__ import annotations
import numpy as np
from scipy import ndimage as nd

CALLS = {"": 0, "likely hair": 1, "unsure": 2}
# 1-based inclusive slice ranges
DEPTH_BINS = [(1, 15), (16, 30), (31, 40), (41, 50), (51, 65), (66, 10**6)]
TOLS = (2, 3, 5)


# ---------- geometry ----------
def sample_trace(swc, hair_nodes=None, step=1.0):
    """Sample every parent-child edge at ~`step` voxels.

    Returns dict: P [n,3] xyz, w [n] length represented, call [n] (0 normal, 1 likely hair,
    2 unsure), node [n] child node id. sum(w) equals total trace length.
    """
    hair_nodes = hair_nodes or {}
    row = {int(r[0]): k for k, r in enumerate(swc)}
    P, w, c, nid = [], [], [], []
    for r in swc:
        par = int(r[6])
        if par not in row:
            continue
        a, b = swc[row[par], 2:5], r[2:5]
        L = float(np.linalg.norm(b - a))
        if L == 0:
            continue
        n = max(1, int(round(L / step)))
        t = (np.arange(n) + 0.5) / n
        P.append(a + t[:, None] * (b - a))
        w.append(np.full(n, L / n))
        c.append(np.full(n, CALLS[hair_nodes.get(int(r[0]), "")]))
        nid.append(np.full(n, int(r[0])))
    if not P:
        return dict(P=np.zeros((0, 3)), w=np.zeros(0), call=np.zeros(0, int), node=np.zeros(0, int))
    return dict(P=np.concatenate(P), w=np.concatenate(w), call=np.concatenate(c), node=np.concatenate(nid))


def sample_polyline(pts, step=1.0):
    pts = np.asarray(pts, float)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(round(np.linalg.norm(b - a) / step)))
        out.append(a + ((np.arange(n) + 0.5) / n)[:, None] * (b - a))
    return np.concatenate(out)


def crop_trace(tr, y0, y1, x0, x1):
    """Keep samples inside an XY window and move them to the window's coordinates."""
    P = tr["P"]
    k = (P[:, 0] >= x0) & (P[:, 0] <= x1 - 1) & (P[:, 1] >= y0) & (P[:, 1] <= y1 - 1)
    out = {q: v[k] for q, v in tr.items()}
    out["P"] = out["P"] - [x0, y0, 0]
    return out


def distance_to(mask, sampling=(1, 1, 1)):
    """Distance (voxels) of every voxel to the mask; inf everywhere if the mask is empty."""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return nd.distance_transform_edt(~mask, sampling=sampling).astype(np.float32)


def lookup(vol, P):
    """Nearest-voxel value at xyz points; NaN outside the volume."""
    i = np.rint(P[:, ::-1]).astype(int)
    ok = ((i >= 0) & (i < np.array(vol.shape))).all(1)
    out = np.full(len(P), np.nan)
    out[ok] = vol[tuple(i[ok].T)]
    return out


# ---------- trace metrics ----------
def covered(dist, P, w, tol):
    """Length-weighted share of points within `tol` of the mask. Points outside are ignored."""
    v = lookup(dist, P)
    k = ~np.isnan(v)
    return float((w[k] * (v[k] <= tol)).sum() / w[k].sum()) if k.any() and w[k].sum() > 0 else np.nan


def random_shifts(n=8, lo=25, hi=60, seed=0):
    r = np.random.default_rng(seed)
    a, g = r.uniform(0, 2 * np.pi, n), r.uniform(lo, hi, n)
    return np.c_[g * np.cos(a), g * np.sin(a), np.zeros(n)]


def chance(dist, P, w, tol, shifts=None):
    """Mean and sd of `covered` over random XY shifts of 25-60 voxels."""
    s = [covered(dist, P + d, w, tol) for d in (random_shifts() if shifts is None else shifts)]
    return float(np.nanmean(s)), float(np.nanstd(s))


def slice_no(P):
    return np.rint(P[:, 2]).astype(int) + 1


def trace_metrics(mask, tr, tols=TOLS, bins=DEPTH_BINS, dist=None):
    """Recall (likely-hair and unsure excluded), chance control, hair pickup, by depth."""
    d = distance_to(mask) if dist is None else dist
    P, w, c = tr["P"], tr["w"], tr["call"]
    v, h, u = c == 0, c == 1, c == 2
    out = {"trace_len": float(w[v].sum()), "hair_len": float(w[h].sum()), "unsure_len": float(w[u].sum())}
    for t in tols:
        out[f"recall_{t}"] = covered(d, P[v], w[v], t)
        out[f"chance_{t}"], out[f"chance_sd_{t}"] = chance(d, P[v], w[v], t)
        for q, k in (("hair", h), ("unsure", u)):
            out[f"{q}_pickup_{t}"] = covered(d, P[k], w[k], t)
            out[f"{q}_chance_{t}"] = chance(d, P[k], w[k], t)[0] if k.any() else np.nan
    out["hair_inside"] = covered(d, P[h], w[h], 0)
    s = slice_no(P)
    for a, b in bins:
        k = v & (s >= a) & (s <= b)
        n = f"{a}-{b}" if b < 10**6 else f"{a}+"
        out[f"len_{n}"] = float(w[k].sum())
        out[f"recall_3_{n}"] = covered(d, P[k], w[k], 3)
        out[f"chance_3_{n}"] = chance(d, P[k], w[k], 3)[0] if k.any() else np.nan
    return out


# ---------- large vessels ----------
def path_coverage(mask, path_xy, slices, tol=0):
    """Share of an XY path covered by the mask within a 1-based inclusive slice range."""
    m = mask[slices[0] - 1 : slices[1]].any(0)
    p = sample_polyline(path_xy)
    d = distance_to(m[None], (1, 1, 1))[0]
    return covered(d[None], np.c_[p, np.zeros(len(p))], np.ones(len(p)), tol)


def hollow_check(skel, path_xy, slices, half_width=15, every=5, gap=3):
    """Skeleton lines crossed by perpendicular cuts along a large vessel.

    0 = missed, 1 = single centerline (correct), >=2 = double wall / extra lines.
    Crossings closer than `gap` voxels count as one line.
    """
    m = nd.binary_dilation(skel[slices[0] - 1 : slices[1]].any(0), np.ones((2, 2)))
    n = []
    for a, b in zip(np.asarray(path_xy, float)[:-1], np.asarray(path_xy, float)[1:]):
        L = np.linalg.norm(b - a)
        if L == 0:
            continue
        t = (b - a) / L
        nrm = np.array([-t[1], t[0]])
        o = np.arange(-half_width, half_width + 1)
        for s in np.arange(every / 2, L, every):
            q = a + s * t + o[:, None] * nrm
            hit = np.where(np.nan_to_num(lookup(m[None], np.c_[q, np.zeros(len(q))])) > 0)[0]
            n.append(0 if len(hit) == 0 else 1 + int((np.diff(hit) > gap).sum()))
    n = np.array(n)
    return {
        "missed": float((n == 0).mean()),
        "single": float((n == 1).mean()),
        "multiple": float((n > 1).mean()),
        "cuts": len(n),
    }


# ---------- amounts ----------
def skeletonize(mask):
    from skimage.morphology import skeletonize as sk

    return sk(np.ascontiguousarray(mask)).astype(bool)


def skeleton_length(skel):
    """Sum of links between touching skeleton voxels.

    A diagonal link is skipped when the two voxels are already joined through a shorter link.
    """
    s = np.pad(skel.astype(bool), 1)
    tot = 0.0
    I = np.argwhere(s)
    if len(I) == 0:
        return 0.0
    off = [
        (dz, dy, dx)
        for dz in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dz, dy, dx) > (0, 0, 0)
    ]
    for o in off:
        J = I + o
        k = s[tuple(J.T)]
        ax = [i for i in range(3) if o[i]]
        if len(ax) > 1:
            for sub in range(1, 2 ** len(ax) - 1):
                st = np.zeros(3, int)
                for q, i in enumerate(ax):
                    if sub >> q & 1:
                        st[i] = o[i]
                k &= ~s[tuple((I + st).T)]
        tot += k.sum() * np.sqrt(len(ax))
    return float(tot)


def amounts(mask, skel=None, bins=DEPTH_BINS):
    out = {"volume_pct": 100 * float(mask.mean()), "components": int(nd.label(mask, np.ones((3, 3, 3)))[1])}
    if skel is not None:
        out["skel_len"] = skeleton_length(skel)
    for a, b in bins:
        m = mask[a - 1 : b]
        if len(m) == 0:
            continue
        n = f"{a}-{b}" if b < 10**6 else f"{a}+"
        out[f"volume_pct_{n}"] = 100 * float(m.mean())
        out[f"components_{n}"] = int(nd.label(m, np.ones((3, 3, 3)))[1])
        if skel is not None:
            out[f"skel_len_{n}"] = skeleton_length(skel[a - 1 : b])
    return out


# ---------- method comparison ----------
def ball_max(vol, P, tol):
    """Max of vol over voxels within `tol` of each point's voxel; NaN if the point is outside.

    ball_max(prob) > t is identical to distance_to(prob > t) <= tol, for every t at once.
    """
    r = int(tol)
    g = np.mgrid[-r : r + 1, -r : r + 1, -r : r + 1].reshape(3, -1).T
    g = g[(g**2).sum(1) <= tol * tol]
    i = np.rint(P[:, ::-1]).astype(int)
    sh = np.array(vol.shape)
    ok = ((i >= 0) & (i < sh)).all(1)
    out = np.full(len(P), -np.inf, np.float32)
    for o in g:
        j = i + o
        k = ok & ((j >= 0) & (j < sh)).all(1)
        out[k] = np.maximum(out[k], vol[tuple(j[k].T)])
    out[~ok] = np.nan
    return out


def sweep(prob, tr, thresholds, tol=3, shifts=None):
    """Per-threshold recall / chance / hair pickup / volume for a score map (higher = vessel)."""
    sh = random_shifts() if shifts is None else shifts
    c = tr["call"]

    def curve(k, d):
        if not k.any():
            return np.full(len(thresholds), np.nan)
        v, w = ball_max(prob, tr["P"][k] + d, tol), tr["w"][k]
        ok = ~np.isnan(v)
        return np.array([(w[ok] * (v[ok] > t)).sum() / w[ok].sum() for t in thresholds])

    cols = {}
    for nm, k in (("recall", c == 0), ("hair", c == 1)):
        cols[nm] = curve(k, np.zeros(3))
        cols["chance" if nm == "recall" else "hair_chance"] = (
            np.nanmean([curve(k, d) for d in sh], 0) if k.any() else np.full(len(thresholds), np.nan)
        )
    return [
        dict(
            threshold=float(t),
            volume_pct=100 * float((prob > t).mean()),
            **{q: float(v[i]) for q, v in cols.items()},
        )
        for i, t in enumerate(thresholds)
    ]


def at_recall(rows, target):
    """Linear interpolation of every column at a recall; None if the method never reaches it."""
    r = sorted(rows, key=lambda q: q["recall"])
    rec = np.array([q["recall"] for q in r])
    if rec[-1] < target or rec[0] > target:
        return None
    return {k: float(np.interp(target, rec, [q[k] for q in r])) for k in r[0]}


def separation_auc(rows):
    """Area under recall (y) vs chance (x). 0.5 = no better than shifted traces, 1 = perfect."""
    x = np.r_[0, sorted(q["chance"] for q in rows), 1]
    y = np.r_[0, sorted(q["recall"] for q in rows), 1]
    return float(np.trapz(y, x))
