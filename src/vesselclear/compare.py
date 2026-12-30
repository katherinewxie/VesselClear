"""Compare two traces of the same stack, for example an automatic one with a manually corrected one."""

from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from .measure import points


def _found(P, w, tree, tol):
    return float((w * (tree.query(P, distance_upper_bound=tol)[0] <= tol)).sum() / w.sum())


def compare(new, ref, shape, drop=(), tols=(2, 3, 5), shifts=8, seed=0):
    """How much of each trace the other one finds.

    `drop` holds reference node ids to leave out, such as known hairs. `chance` is the same score after moving the reference
    sideways by 25-60 voxels. A low share of `new` found in `ref` does not mean errors when `ref` is incomplete.
    """
    drop = set(drop)
    P, w, r, _ = points(new)
    Q, v, s, node = points(ref)
    keep = np.array([i not in drop for i in node], bool)
    Q, v, s = Q[keep], v[keep], s[keep]
    tn, tr = cKDTree(P), cKDTree(Q)
    g = np.random.default_rng(seed)
    chance = {t: [] for t in tols}
    for _ in range(shifts):
        a, d = g.uniform(0, 2 * np.pi), g.uniform(25, 60)
        M = Q + [d * np.cos(a), d * np.sin(a), 0]
        ok = (M[:, :2] >= 0).all(1) & (M[:, 0] < shape[2]) & (M[:, 1] < shape[1])
        for t in tols:
            chance[t].append(_found(M[ok], v[ok], tn, t))
    near, i = tn.query(Q)
    m = near <= min(tols[-1], 3)
    ratio = r[i[m]] / np.maximum(s[m], 0.1)
    return dict(
        length_new=float(w.sum()),
        length_ref=float(v.sum()),
        length_ratio=float(w.sum() / v.sum()),
        ref_found_in_new={str(t): _found(Q, v, tn, t) for t in tols},
        new_found_in_ref={str(t): _found(P, w, tr, t) for t in tols},
        chance={str(t): float(np.mean(c)) for t, c in chance.items()},
        radius_ratio_median=float(np.median(ratio)) if len(ratio) else float("nan"),
        radius_correlation=float(np.corrcoef(r[i[m]], s[m])[0, 1]) if m.sum() > 2 else float("nan"),
    )
