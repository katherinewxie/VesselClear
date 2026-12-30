"""Hair-shaft detection and suppression.

A hair is a straight, ~18-voxel-wide rod that crosses the stack at a slant, so its cross-section
moves by a constant (dx, dy) per slice, shared with its neighbours. A vessel crossing it does not
move that way. We (1) score every (dx, dy) by how many wide, bright structures persist along it,
(2) accept hairs only if one direction clearly beats its mirror image, (3) keep the best local
direction near the dominant one, and (4) subtract the hair estimated as the median brightness
along that direction. No angle is hard-coded; stacks without a consistent direction are unchanged.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn.functional as F


def _g1(s, dev):
    r = max(1, int(3 * s + 0.5))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2 * s * s))
    return k / k.sum(), r


def low(q, frac=0.25):
    """Low order statistic along dim 0: nearly all samples on the line must be bright."""
    return q.kthvalue(max(1, int(round(frac * len(q)))), 0)[0]


def blur(v, s):
    """Gaussian blur in XY of [z, y, x]."""
    k, r = _g1(s, v.device)
    r2 = min(r, min(v.shape[1:]) - 1)
    if r2 < r:
        k = k[r - r2 : len(k) - (r - r2)]
        k = k / k.sum()
        r = r2
    x = v[:, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))[:, 0]


def half_for(slant, reach=80.0, lo=4, hi=9):
    """Slices each way so that the line spans ~2*reach voxels in XY (longer than one hair cross-section)."""
    return int(np.clip(round(reach / slant), lo, hi))


def drift_stack(v, dx, dy, ks, z0=0, z1=None):
    """Samples v[z+k, y+k*dy, x+k*dx] for k in ks -> [K, z, y, x]; slices beyond the stack are clamped to NaN-free edges
    by reusing the mirrored offset (-k), so a hair ending at the surface is still measured."""
    Z, Y, X = v.shape
    out = []
    T = torch.arange(z0, Z if z1 is None else min(z1, Z), device=v.device)
    n = len(T)
    for k in ks:
        zz = T + k
        bad = (zz < 0) | (zz >= Z)
        kk = torch.where(bad, -k, k)
        zz = (T + kk).clamp(0, Z - 1)
        ty, tx = kk * dy, kk * dx
        th = torch.zeros(n, 2, 3, device=v.device)
        th[:, 0, 0] = th[:, 1, 1] = 1
        th[:, 0, 2] = 2 * tx / X
        th[:, 1, 2] = 2 * ty / Y
        out.append(
            F.grid_sample(
                v[zz][:, None],
                F.affine_grid(th, (n, 1, Y, X), align_corners=False),
                align_corners=False,
                padding_mode="reflection",
            )[:, 0]
        )
    return torch.stack(out)


@dataclass
class HairModel:
    found: bool
    direction: tuple = (0.0, 0.0)  # dominant (dx, dy) voxels per slice
    ratio: float = 0.0  # dominant score / best mirrored score
    score: float = 0.0
    mask: np.ndarray | None = None  # bool [z, y, x]
    info: dict = field(default_factory=dict)


@torch.no_grad()
def detect(
    vol01,
    width=18.0,
    slants=(7, 9, 11, 13.5, 17, 22),
    dtheta=10.0,
    thr=0.5,
    min_ratio=2.0,
    min_score=0.3,
    device="cuda:0",
):
    v = torch.from_numpy(np.ascontiguousarray(vol01)).float().to(device)
    Z, Y, X = v.shape
    h = F.avg_pool2d(v[:, None], 2, ceil_mode=True)[:, 0]
    w = width / 2
    B = blur(h, w / 3.6) - blur(h, w * 0.9)
    B = B / (blur(B**2, 40.0).sqrt() + 0.02)
    B = B.clamp(-3, 3)
    small = F.avg_pool2d(B[:, None], 2)[:, 0]
    f = 4
    top = min(Z, 45)
    G = []
    for s in slants:
        for a in np.arange(0, 360, dtheta):
            dx, dy = s * np.cos(np.radians(a)), s * np.sin(np.radians(a))
            q = drift_stack(small[: min(Z, 54)], dx / f, dy / f, range(-half_for(s), half_for(s) + 1), 0, top)
            q = low(q)
            G.append((100 * float((q > thr).float().mean()), s, float(a)))
    G.sort(reverse=True)
    sc, s0, a0 = G[0]
    mir = max(
        g for g, s, a in G if abs((a - a0 - 180 + 180) % 360 - 180) <= 40
    )  # opposite drift: same look in one slice, wrong slant
    rat = sc / max(mir, 1e-3)
    d0 = (s0 * np.cos(np.radians(a0)), s0 * np.sin(np.radians(a0)))
    m = HairModel(
        bool(rat >= min_ratio and sc >= min_score),
        d0,
        rat,
        sc,
        info=dict(slant=s0, angle=a0, top=G[:5], mirror=mir),
    )
    if not m.found:
        m.mask = np.zeros(vol01.shape, bool)
        return m
    # local direction: fan around the dominant one, smoothed score so neighbours agree
    fan = [
        (s, a0 + da) for s in np.linspace(max(6.0, s0 * 0.65), s0 * 1.6, 6) for da in np.arange(-24, 25, 6)
    ]
    best = torch.full_like(h, -9.0)
    bs = torch.full_like(h, -9.0)
    idx = torch.zeros_like(h, dtype=torch.int16)
    for i, (s, a) in enumerate(fan):
        n = half_for(s)
        q = torch.cat(
            [
                low(
                    drift_stack(
                        B,
                        s * np.cos(np.radians(a)) / 2,
                        s * np.sin(np.radians(a)) / 2,
                        range(-n, n + 1),
                        z,
                        z + 25,
                    )
                )
                for z in range(0, Z, 25)
            ]
        )
        best = torch.maximum(best, q)
        r = blur(q.clamp(0, 1.5), 24.0)
        u = r > bs
        bs[u] = r[u]
        idx[u] = i
    m.info.update(fan=fan)
    m._idx, m._best = idx, best
    core = best > thr
    # rod body: grow the core to the half-maximum of the wide-blur image, at most ~width/2
    grow = F.max_pool2d(core[:, None].float(), 7, 1, 3)[:, 0] > 0
    body = core | (grow & (B > 0.25))
    m.mask = F.interpolate(body[:, None].float(), size=(Y, X), mode="nearest")[:, 0].bool().cpu().numpy()
    return m


@torch.no_grad()
def suppress(vol01, m: HairModel, sigma=1.5, soft=2.5, device="cuda:0"):
    """Subtract the brightness that persists along the local hair direction, only inside (softened) hair."""
    if not m.found:
        return vol01.copy(), np.zeros_like(vol01)
    v = torch.from_numpy(np.ascontiguousarray(vol01)).float().to(device)
    Z, Y, X = v.shape
    vs = blur(v, sigma)
    H = torch.zeros_like(v)
    up = lambda t: F.interpolate(t[:, None].float(), size=(Y, X), mode="nearest")[:, 0]
    idx = up(m._idx).round().to(torch.int16)
    msk = torch.from_numpy(m.mask).to(device)
    # background: blurred image outside hairs
    o = (~msk).float()
    bg = blur(v * o, 20.0) / blur(o, 20.0).clamp_min(0.02)
    for i in idx[msk].unique().tolist():
        s, a = m.info["fan"][i]
        n = half_for(s, 70.0)
        k = idx == i
        for z in range(0, Z, 12):
            kk = k[z : z + 12]
            if (kk & msk[z : z + 12]).any():
                q = drift_stack(
                    vs, s * np.cos(np.radians(a)), s * np.sin(np.radians(a)), range(-n, n + 1), z, z + 12
                ).median(0)[0]
                H[z : z + 12][kk] = q[kk]
    w = F.max_pool2d(msk[:, None].float(), 5, 1, 2)[:, 0]
    w = blur(w, soft).clamp(0, 1)
    # hairs are brighter near the surface than further along: match the estimate to the local hair brightness
    m_ = msk.float()
    E = (H - bg).clamp_min(0)
    gain = (blur((vs - bg).clamp(0, 1) * m_ * E, 9.0) / blur(E * E * m_, 9.0).clamp_min(1e-5)).clamp(1.0, 2.5)
    fade = torch.exp(-torch.arange(Z, device=v.device) / 5.0)[:, None, None]
    gain = 1 + (gain - 1) * fade  # only near the surface, so bright vessels along hairs survive deeper down
    ex = (w * gain * E).clamp_min(0)
    return (v - ex).clamp(0, 1).cpu().numpy(), ex.cpu().numpy()
