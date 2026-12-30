"""Maps -> network -> calls -> files."""

from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import networkx as nx
import tifffile
from scipy import ndimage as nd
from skimage.morphology import skeletonize
from ._version import __version__
from . import network as N, classify as C, swc as W

# 1-based inclusive slice ranges used in the summary
DEPTH_BINS = [(1, 15), (16, 30), (31, 40), (41, 50), (51, 65), (66, 10**6)]


def compute_maps(raw, cfg, device="cuda:0", v=None):
    """Stage 1-2 (GPU). Returns uint8 maps + hair info."""
    import torch
    from . import segment as S, hair as H

    u8 = lambda x, k=1.0: np.rint(np.clip(x * k, 0, 1) * 255).astype(np.uint8)
    nz = dict(cfg["normalization"])
    v = S.normalize(raw, nz.pop("mode"), **nz) if v is None else v
    m = H.detect(v, device=device)
    r, ex = H.suppress(v, m, device=device)
    d = dict(norm=u8(v), clean=u8(r), hair=m.mask, removed=u8(ex))
    if m.found:
        d["hair_dirs"] = np.array(
            [[s * np.cos(np.radians(q)), s * np.sin(np.radians(q))] for s, q in m.info["fan"]], np.float32
        )
        d["hair_idx"] = m._idx.cpu().numpy().astype(np.uint8)
    info = dict(found=m.found, direction=[float(x) for x in m.direction], ratio=float(m.ratio))
    del m
    torch.cuda.empty_cache()
    net = S.load_vesselfm("ema", device)
    for k, (x, z) in dict(fine=(1, 1), medium=(2, 2), coarse=(4, 2)).items():
        d[k] = u8(S.vesselfm_prob(r, net, x, z, device=device))
    return d, info


def compute_maps_v2(raw, cfg, device="cuda:0", weights=None, v=None):
    """Artifact-aware network at three scales. Returns uint8 maps + hair info. `v` skips normalization."""
    import torch
    from . import segment as S
    from .weights import find

    u8 = lambda x: np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)
    nz = dict(cfg["normalization"])
    v = S.normalize(raw, nz.pop("mode"), **nz) if v is None else v
    w = find(weights or cfg.get("weights"))
    net = S.load_artifact_aware(w, device)
    d = dict(norm=u8(v))
    hp = []
    for k, (x, z) in dict(fine=(1, 1), medium=(2, 2), coarse=(4, 2)).items():
        p = S.vesselfm_prob(v, net, x, z, device=device, pad_end=True)
        d[k] = u8(p[0])
        hp.append(p[1]) if k != "coarse" else None
    d["hairp"] = u8(np.mean(hp, 0))
    d.update({f"hair_{k}": u8(x) for k, x in zip(("fine", "medium"), hp)} if cfg.get("debug") else {})
    del net
    torch.cuda.empty_cache()
    f = float((d["hairp"] > 127).mean())
    return d, dict(found=f > 0.002, volume_fraction=f, weights=w.name)


def drop_small(mask, least):
    """Remove 26-connected objects with fewer than `least` voxels."""
    lb, _ = nd.label(mask, N.FULL)
    big = np.bincount(lb.ravel()) >= least
    big[0] = False
    return big[lb]


def hair_only(M, keep_crossings=False):
    """Voxels treated as hair. With `keep_crossings` a confident vessel output wins where a vessel crosses a hair (both outputs high)."""
    p = np.maximum(M["fine"], M["medium"])
    return (M["hairp"] > 127) & ((p <= 127) if keep_crossings else (M["hairp"] > p))


def trace(M, cfg, device="cuda:0", log=print):
    """Maps -> scored MultiGraph. Falls back to the CPU if a shared GPU runs out of memory."""
    import torch

    try:
        # the small filters used here can stall for minutes in cuDNN on some GPUs (seen on the L40); plain CUDA takes milliseconds
        with torch.backends.cudnn.flags(enabled=False):
            return _trace(M, cfg, device, log)
    except RuntimeError as e:
        if device == "cpu" or "CUDA" not in str(e):
            raise
        log("GPU out of memory, tracing on the CPU")
        torch.cuda.empty_cache()
        return _trace(M, cfg, "cpu", log)


def _trace(M, cfg, device, log):
    t = time.time()
    v2 = "hairp" in M
    if v2:
        M = dict(
            M,
            clean=M["norm"],
            removed=np.zeros((1, 1, 1), np.uint8),
            hair=hair_only(M, cfg.get("keep_crossings", False)),
        )
    q = cfg["mask"]
    prob = np.maximum(M["fine"], M["medium"])
    if v2:
        prob[M["hair"]] = 0
        M["medium"] = np.where(M["hair"], 0, M["medium"]).astype(np.uint8)
        M["coarse"] = np.where(M["hair"] & (M["coarse"] < M["hairp"]), 0, M["coarse"]).astype(np.uint8)
    th = lambda x: int(round(255 * x))
    weak = prob > th(q["weak"])
    lb, n = nd.label(weak, N.FULL)
    ok = np.zeros(n + 1, bool)
    ok[np.unique(lb[prob > th(q["threshold"])])] = True
    ok[0] = False
    mask = drop_small(ok[lb] & (prob > th(q["weak"])), q["min_object_voxels"])
    del lb, weak
    # the coarse scale swells capillaries, so it only counts where the medium scale sees something too
    wide, rej = N.split_wide(
        M["medium"] > th(q["wide_medium_threshold"]),
        (M["coarse"] > th(q["wide_coarse_threshold"]))
        & (
            (M["medium"] > th(q["wide_medium_support"]))
            | N.close_slices(M["medium"] > th(q["wide_medium_threshold"]), q["wall_gap"] / 2)
        ),
        cfg["wide"]["r_wide"],
        cfg["wide"]["r_max"],
        cfg["wide"]["min_elongation"],
    )
    log(f"masks {time.time()-t:.0f}s wide {100*wide.mean():.2f}% rejected {100*rej.mean():.2f}%")
    g = cfg["graph"]
    Wd = N.wide_graph(wide)
    N.prune(Wd, lambda p: 10.0, 20.0, 2.0, 60.0)
    # wide stretches without a real centerline of their own go back to the thin-vessel path
    lb, n = nd.label(wide, N.FULL)
    L = np.zeros(n + 1)
    for a, b, k, d in list(Wd.edges(keys=True, data=True)):
        i = int(N.at(lb, [d["path"][len(d["path"]) // 2]], 0)[0])
        L[i] += N.plen(d["path"])
        d["_c"] = i
    ok = L >= cfg["wide"]["min_length"]
    ok[0] = False
    Wd.remove_edges_from([(a, b, k) for a, b, k, d in Wd.edges(keys=True, data=True) if not ok[d["_c"]]])
    Wd.remove_nodes_from([q for q in list(Wd) if Wd.degree(q) == 0])
    back = (lb > 0) & ~ok[lb]
    wide = ok[lb]
    mask = mask | back
    del lb
    full = mask | wide
    edt2 = N.per_slice(nd.distance_transform_edt, full).astype(np.float32)
    rad = lambda p: float(at_(edt2, p))
    at_ = lambda v, p: N.at(v, [p], 0)[0]
    # thin vessels: fine-scale mask, outside wide vessels; inside rejected (haze/muscle) regions only the fine map counts
    thin = (
        mask
        & ~nd.binary_dilation(wide, np.ones((1, 3, 3), bool), iterations=2)
        & ~(rej & (M["fine"] <= th(q["threshold"])))
    )
    thin = nd.binary_closing(np.pad(thin, 1), np.ones((3, 3, 3), bool))[1:-1, 1:-1, 1:-1] & ~wide
    thin = N.per_slice(lambda s: s | (nd.binary_fill_holes(s) & ~s & (edt_small(s))), thin)
    G = N.skeleton_graph(skeletonize(thin).astype(bool))
    log(f"skeleton {time.time()-t:.0f}s edges {G.number_of_edges()}")
    N.prune(
        N.contract_short(N.merge_chains(G), rad), rad, g["spur_base"], g["spur_radius_factor"], g["loop_len"]
    )
    G = N.attach_thin(G, Wd, wide)
    ridge = ridge_map(
        M["clean"] if not v2 else (M["norm"].astype(np.float32) * (0.15 + 0.85 * prob / 255.0)), device
    )
    N.recenter(G, ridge)
    log(f"graph {time.time()-t:.0f}s edges {G.number_of_edges()}")
    N.smooth_paths(G, g["smooth"])
    maps = C.context_maps(M["clean"], full, device, M["hair"] if v2 else None)
    maps.update(C.round_bodies(M["norm"], device) if "round_body" in cfg["calls"] else {})
    M = dict(M, prob=prob, edt2=edt2)
    hr = M if v2 or "hair_idx" in M else None
    C.score_edges(G, M, maps, hr)
    C.call_edges(G, cfg["calls"])
    # gaps are joined between accepted segments only, and never along a hair
    V = nx.MultiGraph()
    V.add_nodes_from(G.nodes(data=True))
    V.add_edges_from((u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True) if d["call"] == "vessel")
    V.remove_nodes_from([n for n in list(V) if V.degree(n) == 0])
    R = [d for *_, d in G.edges(data=True) if d["call"] != "vessel"]
    a = cfg["gaps"]
    bl = (
        (lambda p: M["hair"][tuple(np.rint(p).astype(int).T)].mean() > 0.6 and N.plen(p) > 8)
        if hr is not None
        else None
    )
    soft = prob
    nj = 0
    for _ in range(2):
        V, j = N.join_gaps(
            V,
            soft / np.float32(255),
            bl,
            a["max_gap"],
            a["max_dz"],
            a["cos_min"],
            a["evidence_mean"],
            a["evidence_min"],
        )
        nj += j
    N.merge_chains(V)
    N.prune(V, rad, g["spur_base"], g["spur_radius_factor"], g["loop_len"])
    N.recenter(V, ridge, 6, max_shift=2.0)
    N.smooth_paths(V, 1.0)
    C.score_edges(V, M, maps, hr)
    for *_, d in V.edges(data=True):
        d["call"] = "vessel"
    C.demote_fragments(V, cfg["min_component_length"])
    log(f"calls+gaps {time.time()-t:.0f}s joined {nj}")
    return V, R, dict(joined_gaps=nj, seconds_trace=time.time() - t), dict(full=full, wide=wide, edt2=edt2)


def ridge_map(clean, device):
    import torch
    from .hair import blur

    with torch.no_grad():
        v = blur(torch.from_numpy(np.ascontiguousarray(clean)).float().to(device), 1.6).cpu().numpy()
    return nd.gaussian_filter1d(v, 0.8, axis=0, mode="nearest") / 255


def edt_small(s):
    f = nd.binary_fill_holes(s) & ~s
    lb, n = nd.label(f)
    a = np.bincount(lb.ravel())
    k = a < 60
    k[0] = False
    return k[lb]


def as_graph(edges):
    G = nx.MultiGraph()
    k = 0
    for d in edges:
        G.add_node(k, p=d["path"][0])
        G.add_node(k + 1, p=d["path"][-1])
        G.add_edge(k, k + 1, **d)
        k += 2
    return G


def hair_edges(M):
    """Centerlines of the suppressed hair rods, for checking only."""
    if "hairp" in M:
        M = dict(M, hair=hair_only(M), removed=M["hairp"])
    elif "hair_idx" not in M:
        return []
    m = nd.binary_opening(M["hair"][:, ::2, ::2], np.ones((1, 3, 3)))
    m &= M["removed"][:, ::2, ::2] > 25
    G = N.skeleton_graph(skeletonize(m).astype(bool))
    N.prune(N.merge_chains(G), lambda p: 4.0)
    out = []
    for *_, d in G.edges(data=True):
        p = d["path"] * [1, 2, 2]
        if N.plen(p) >= 30:
            out.append(dict(path=p, r=np.full(len(p), 9.0), length=N.plen(p), prob=1.0))
    return out


def save(out, V, R, M, info, cfg, raw, voxel=None, units="voxel", qc=False, src=None):
    out = Path(out)
    stem = out.with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    f = lambda s: stem.parent / (stem.name + s)
    vs = np.array(voxel or [1.0, 1.0, 1.0])
    K = nx.MultiGraph()
    K.add_nodes_from(V.nodes(data=True))
    un = []
    for u, v, k, d in V.edges(keys=True, data=True):
        if d["call"] == "vessel":
            K.add_edge(u, v, k, **d)
        else:
            un.append(d)
    K.remove_nodes_from([n for n in list(K) if K.degree(n) == 0])
    hdr = f"VesselClear {__version__}\nvesselFM-based: noncommercial research use only\nunits: {units}"
    rows, loops = W.to_swc(K, cfg["swc_step"])
    un += [d for d in R if d["call"] == "uncertain"]
    ha = [d for d in R if d["call"] == "hair"]
    sc = (
        (lambda r: np.c_[r[:, :2], r[:, 2:5] * vs, r[:, 5] * vs[0], r[:, 6]])
        if units == "um"
        else (lambda r: r)
    )
    W.write(out, sc(rows), hdr)
    W.write_loops(f("_loops.csv"), loops)
    g = nx.MultiGraph()
    g.add_nodes_from((n, dict(zip("zyx", map(float, d["p"])))) for n, d in K.nodes(data=True))
    for u, v, k, d in K.edges(keys=True, data=True):
        g.add_edge(
            u,
            v,
            radius=float(np.median(d["r"])),
            length=float(d["length"]),
            confidence=float(d["prob"]),
            contrast_z=float(d["z"]),
            wide=bool(d.get("wide", False)),
            joined=bool(d.get("joined")),
        )
    with open(f("_segments.csv"), "w") as h:
        q = (
            "length",
            "z",
            "cont",
            "prob",
            "coh",
            "tex_align",
            "straight",
            "hair_frac",
            "removed",
            "hair_align",
            "hair_prob",
            "round",
            "disk",
        )
        h.write("call,x,y,z0,radius,wide," + ",".join("contrast_z" if a == "z" else a for a in q) + "\n")
        for e in [d for *_, d in K.edges(data=True)] + un + ha:
            m = e["path"][len(e["path"]) // 2]
            h.write(
                f"{e['call']},{m[2]:.1f},{m[1]:.1f},{m[0]:.1f},{np.median(e['r']):.2f},{int(bool(e.get('wide')))},"
                + ",".join(f"{e.get(a, 0):.3f}" for a in q)
                + "\n"
            )
    nx.write_graphml(g, f("_graph.graphml"))
    D = [(np.rint(d["path"][:, 0]).astype(int) + 1, d) for *_, d in K.edges(data=True)]
    by = {
        f"{a}-{b if b < 10**6 else 'end'}": round(
            sum(d["length"] * float(((z >= a) & (z <= b)).mean()) for z, d in D), 1
        )
        for a, b in DEPTH_BINS
    }
    s = dict(
        version=__version__,
        config=cfg,
        input=str(src),
        input_sha256=hashlib.sha256(open(src, "rb").read()).hexdigest() if src else None,
        shape=list(raw.shape),
        hair=info,
        nodes=len(rows),
        length_voxels=round(sum(d["length"] for _, d in D), 1),
        length_by_slices=by,
        components=nx.number_connected_components(K) if len(K) else 0,
        loops=len(loops),
        uncertain_length=round(sum(d["length"] for d in un), 1),
        hair_segments_removed=len(ha),
        warnings=[] if voxel else ["voxel size unknown: all measurements are in voxels"],
    )
    if voxel:
        s["length_um"] = round(
            sum(float(np.linalg.norm(np.diff(d["path"], axis=0) * vs[::-1], axis=1).sum()) for _, d in D), 1
        )
        s["voxel_size_xyz_um"] = list(map(float, vs))
    if "hairp" in M:
        tifffile.imwrite(f("_hairmask.tif"), (M["hairp"] > 127).astype(np.uint8) * 255, compression="zlib")
    if qc:
        for nm, e in (("_hair.swc", hair_edges(M) + ha), ("_uncertain.swc", un)):
            W.write(
                f(nm),
                sc(
                    W.to_swc(
                        as_graph(
                            [{k: v for k, v in d.items() if k in ("path", "r", "length", "prob")} for d in e]
                        ),
                        cfg["swc_step"],
                    )[0]
                ),
                hdr,
            )
        ov = np.zeros((len(raw), 4, *raw.shape[1:]), np.uint8)
        ov[:, 0] = raw if raw.dtype == np.uint8 else (255.0 * raw / raw.max()).astype(np.uint8)
        for c, e in ((1, [d for _, d in D]), (2, hair_edges(M) + ha), (3, un)):
            for d in e:
                p = W.resample(d["path"], d["r"], 0.5)[0]
                i = np.clip(np.rint(p).astype(int), 0, np.array(raw.shape) - 1)
                ov[i[:, 0], c, i[:, 1], i[:, 2]] = 255
        tifffile.imwrite(
            f("_overlay.tif"),
            ov,
            imagej=True,
            metadata={
                "axes": "ZCYX",
                "mode": "composite",
                "Info": "C1 image, C2 vessels, C3 hair removed, C4 uncertain",
            },
        )
    json.dump(s, open(f("_summary.json"), "w"), indent=1)
    return s
