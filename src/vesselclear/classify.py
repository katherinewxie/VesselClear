"""Per-segment evidence and vessel / hair / uncertain calls. Nothing is dropped silently."""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as nd
from .hair import blur
from .network import at, plen


@torch.no_grad()
def context_maps(clean, mask, device="cuda:0", hair=None):
    """Local background and noise outside vessels, and coherence/direction of fine parallel texture (muscle)."""
    v = torch.from_numpy(np.ascontiguousarray(clean)).float().to(device)
    if v.max() > 2:
        v = v / 255
    s = blur(v, 1.0)
    o = (
        1
        - F.max_pool2d(torch.from_numpy(np.ascontiguousarray(mask)).float().to(device)[:, None], 5, 1, 2)[
            :, 0
        ]
    )
    w = blur(o, 14.0).clamp_min(0.03)
    bg = blur(s * o, 14.0) / w
    sd = (blur((s - bg) ** 2 * o, 14.0) / w).clamp_min(0).sqrt().clamp_min(0.012)
    if hair is not None and hair.any():  # inside a hair, the background is the hair itself
        h = torch.from_numpy(np.ascontiguousarray(hair)).float().to(device)
        oh = o * h
        w = blur(oh, 8.0)
        bh = blur(s * oh, 8.0) / w.clamp_min(0.02)
        sh = (blur((s - bh) ** 2 * oh, 8.0) / w.clamp_min(0.02)).clamp_min(0).sqrt().clamp_min(0.012)
        on = (h > 0) & (w > 0.05)
        bg = torch.where(on, bh, bg)
        sd = torch.where(on, sh, sd)
    t = blur(v, 1.5) - blur(v, 5.0)
    t = t.clamp(-0.15, 0.15)
    gx = F.pad(t[:, :, 2:] - t[:, :, :-2], (1, 1))
    gy = F.pad(t[:, 2:] - t[:, :-2], (0, 0, 1, 1))
    A, B, C = blur(gx * gx, 18.0), blur(gy * gy, 18.0), blur(gx * gy, 18.0)
    q = ((A - B) ** 2 + 4 * C * C).sqrt()
    coh = q / (A + B + 1e-6)
    ang = 0.5 * torch.atan2(2 * C, A - B) + np.pi / 2  # texture runs along ang
    f = lambda x: x.cpu().numpy().astype(np.float32)
    return dict(
        smooth=f(s),
        broad=f(blur(v, 6.0)),
        bg=f(bg),
        sd=f(sd),
        coh=f(coh),
        tx=f(torch.cos(ang)),
        ty=f(torch.sin(ang)),
    )


@torch.no_grad()
def round_bodies(clean, device="cuda:0"):
    """Round bright bodies (gland- or bulb-like): areas that hold a disk wider than a capillary but no long line in any direction.
    Returns half-size maps in 0-1: `round` (disk but no line) and `disk` (any wide bright area), relative to local contrast.
    """
    v = torch.from_numpy(np.ascontiguousarray(clean)).float() / (255.0 if clean.dtype == np.uint8 else 1.0)
    R, K = [], []

    def opening(x, off):
        m = x.clone()
        for dy, dx in off:
            m = torch.minimum(m, torch.roll(x, (dy, dx), (1, 2)))
        o = m.clone()
        for dy, dx in off:
            o = torch.maximum(o, torch.roll(m, (-dy, -dx), (1, 2)))
        return o

    disk = [(y, x) for y in range(-3, 4) for x in range(-3, 4) if 0 < y * y + x * x <= 9.5]
    line = [
        sorted({(int(round(t * np.sin(a))), int(round(t * np.cos(a)))) for t in range(-11, 12)} - {(0, 0)})
        for a in np.arange(0, np.pi, np.pi / 12)
    ]
    for z in range(0, len(v), 16):
        x = v[z : z + 16].to(device)
        pool = lambda q: F.avg_pool2d(q[:, None], 2, ceil_mode=True)[:, 0]
        s, bg = pool(blur(x, 1.5)), pool(blur(x, 20.0))
        d = opening(s, disk)
        l = torch.stack([opening(d, o) for o in line]).amax(0)
        c = (s - bg).clamp_min(0.02)
        R.append(((d - l).clamp_min(0) / c).clamp(0, 1).cpu())
        K.append(((d - bg).clamp_min(0) / c).clamp(0, 1).cpu())
    return dict(round=torch.cat(R).numpy(), disk=torch.cat(K).numpy())


def perpendicular_radius(img, p, r0, reach=14, w=2):
    """Half-width at half-maximum of the XY profile across the path; falls back to r0."""
    n = len(p)
    i = np.arange(n)
    t = p[np.minimum(i + 3, n - 1)] - p[np.maximum(i - 3, 0)]
    h = np.hypot(t[:, 1], t[:, 2])
    ok = h > 0.5 * np.abs(t[:, 0]) + 1e-6
    ny, nx_ = np.where(ok, t[:, 2] / np.maximum(h, 1e-6), 1), np.where(ok, -t[:, 1] / np.maximum(h, 1e-6), 0)
    o = np.arange(-reach, reach + 0.1, 0.5)
    q = np.stack(
        [np.repeat(p[:, :1], len(o), 1), p[:, 1:2] + ny[:, None] * o, p[:, 2:] + nx_[:, None] * o], -1
    )
    f = at(img, q.reshape(-1, 3)).reshape(n, -1)
    f = nd.uniform_filter1d(f, min(2 * w + 1, max(1, n)), axis=0, mode="nearest")
    c = len(o) // 2
    base = np.minimum(np.percentile(f[:, :c], 20, axis=1), np.percentile(f[:, c + 1 :], 20, axis=1))
    pk = f[:, c - 2 : c + 3].max(1)
    hm = base + (pk - base) / 2
    L = (f[:, c::-1] < hm[:, None]).argmax(1) / 2
    R = (f[:, c:] < hm[:, None]).argmax(1) / 2
    r = (L + R) / 2
    bad = (L == 0) | (R == 0) | (r < 0.4 * r0) | (r > 1.8 * r0 + 1)
    r = np.where(bad, r0, r)
    return np.clip(nd.median_filter(r, min(7, 2 * ((n - 1) // 2) + 1), mode="nearest"), 0.7, None)


def score_edges(G, M, maps, hair=None):
    """Add evidence to every edge. M: dict with clean/norm/removed (0-1 floats or uint8), prob, edt2."""
    k_ = 255.0 if M["clean"].dtype == np.uint8 else 1.0
    for u, v, k, d in G.edges(keys=True, data=True):
        p = d["path"]
        c = at(maps["broad" if d.get("wide") else "smooth"], p)  # wide vessels can be dark in the middle
        bg, sd = at(maps["bg"], p), at(maps["sd"], p)
        r0 = np.maximum(at(M["edt2"], p), 0.8)
        d["r"] = r0 if d.get("wide") or np.median(r0) > 6 else perpendicular_radius(maps["smooth"], p, r0)
        d["length"] = plen(p)
        d["z"] = float(np.median((c - bg) / sd))
        d["cont"] = float(np.percentile(nd.uniform_filter1d((c - bg) / sd, 3, mode="nearest"), 15))
        d["contrast"] = float(np.median(c - bg))
        d["prob"] = float(at(M["prob"], p).mean()) / 255
        t = p[-1] - p[0]
        h = np.hypot(t[1], t[2])
        d["straight"] = float(np.linalg.norm(t) / max(d["length"], 1e-6))
        j = p[len(p) // 2]
        q = np.rint(j).astype(int)
        q = tuple(np.clip(q, 0, np.array(maps["coh"].shape) - 1))
        d["coh"] = float(np.median(at(maps["coh"], p)))
        d["tex_align"] = float(abs(t[2] * maps["tx"][q] + t[1] * maps["ty"][q]) / max(h, 1e-6))
        d["hair_frac"] = d["hair_align"] = d["removed"] = 0.0
        if "round" in maps:
            h2 = p * [1, 0.5, 0.5]
            d["round"], d["disk"] = float(np.median(at(maps["round"], h2))), float(
                np.median(at(maps["disk"], h2))
            )
        if hair is not None:
            pi = np.clip(np.rint(p).astype(int), 0, np.array(M["hair"].shape) - 1)
            on = M["hair"][tuple(pi.T)]
            d["hair_frac"] = float(on.mean())
            if "hairp" in M:
                d["hair_prob"] = float(at(M["hairp"], p).mean()) / 255
                continue
            hq = M["hair_idx"][
                q[0], min(q[1] // 2, M["hair_idx"].shape[1] - 1), min(q[2] // 2, M["hair_idx"].shape[2] - 1)
            ]
            hd = M["hair_dirs"][hq]
            d["hair_align"] = (
                float(abs(t[2] * hd[0] + t[1] * hd[1]) / max(h, 1e-6) / np.hypot(*hd)) if h > 3 else 0.0
            )
            rem = at(M["removed"], p) / k_
            d["removed"] = float(np.median(rem / np.maximum(rem + np.maximum(c - bg, 0.01), 1e-3)))
    return G


def call_edges(G, c):
    """Set d['call'] per edge from thresholds in config section `calls`."""
    for u, v, k, d in G.edges(keys=True, data=True):
        x = "vessel"
        along = d["hair_align"] >= c["hair_align"] or d["length"] < 12
        faint = d["removed"] >= c["hair_removed"] and d["z"] < c["hair_z"]  # little left after suppression
        if "hair_prob" in d:
            if d["hair_frac"] >= 0.5 and d["prob"] < c["hair_max_prob"] and not d.get("wide"):
                x = "hair"
        elif (
            d["hair_frac"] >= c["hair_frac"]
            and along
            and (faint or d["removed"] >= c["hair_removed_strong"])
            and not d.get("wide")
        ):
            x = "hair"
        if x == "hair":
            pass
        elif d["z"] < c["min_z"]:
            x = "uncertain"
        elif d["cont"] < c["min_continuity"] and not d.get("wide"):
            x = "uncertain"
            d["why"] = "broken signal"
        elif (
            d["coh"] >= c["muscle_coherence"]
            and d["tex_align"] >= c["muscle_align"]
            and d["z"] < c["muscle_z"]
            and not d.get("wide")
        ):
            x = "uncertain"
            d["why"] = "parallel texture"
        elif (
            d.get("round", 0) >= c.get("round_body", 9) and d["disk"] >= c["round_disk"] and not d.get("wide")
        ):
            x = "uncertain"
            d["why"] = "round body"
        if d.get("stub"):
            x = "vessel"
        d["call"] = x
    return G


def demote_fragments(G, min_component):
    """Short isolated networks of accepted segments become 'uncertain' (never deleted)."""
    import networkx as nx

    H = nx.MultiGraph()
    H.add_edges_from((u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if d["call"] == "vessel")
    for c in nx.connected_components(H):
        E = list(H.subgraph(c).edges(keys=True))
        if sum(G.edges[e]["length"] for e in E) < min_component:
            for e in E:
                G.edges[e]["call"] = "uncertain"
                G.edges[e]["why"] = "short isolated"
    return G
