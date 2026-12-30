import numpy as np, networkx as nx, pytest, yaml, tifffile
from vesselclear import network as N, swc as W, pipeline as P, hair as H, cli
from vesselclear.study.data import ROOT, load_swc; from vesselclear.io import InputError
import torch
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
CFG = yaml.safe_load(open(ROOT / "src/vesselclear/configs/default.yaml"))

def tube(shape, pts, r):
    """solid tube around a polyline (z, y, x)"""
    m = np.zeros(shape, bool); zz, yy, xx = np.indices(shape)
    for a, b in zip(np.array(pts[:-1], float), np.array(pts[1:], float)):
        d = b - a; L = d @ d; t = np.clip(((zz - a[0]) * d[0] + (yy - a[1]) * d[1] + (xx - a[2]) * d[2]) / L, 0, 1)
        m |= (zz - a[0] - t * d[0]) ** 2 + (yy - a[1] - t * d[1]) ** 2 + (xx - a[2] - t * d[2]) ** 2 <= r * r
    return m

def graph(m): return N.prune(N.contract_short(N.merge_chains(N.skeleton_graph(P.skeletonize(m).astype(bool))), lambda p: 2.), lambda p: 2.)
def fake_maps(m, noise=0., seed=0):
    r = np.random.default_rng(seed); p = (m * 240).astype(np.uint8); im = np.clip(m * 150. + 30 + r.normal(0, 8, m.shape), 0, 255).astype(np.uint8)
    return dict(fine=p, medium=p, coarse=np.zeros_like(p), clean=im, norm=im, removed=np.zeros_like(p), hair=np.zeros(m.shape, bool))
def run(m): return P.trace(fake_maps(m), CFG, DEV, log=lambda *a: None)
S = (24, 120, 140)

@pytest.mark.parametrize("r", [1.5, 3, 5])
@pytest.mark.parametrize("pts", [[(12, 60, 10), (12, 60, 130)], [(4, 20, 10), (20, 100, 130)], [(8, 20, 15), (12, 60, 60), (12, 50, 120)]])
def test_single_tube_is_one_edge_near_truth(r, pts):
    G = graph(tube(S, pts, r)); assert G.number_of_edges() == 1
    p = next(iter(G.edges(data=True)))[2]["path"]; L = sum(np.linalg.norm(np.subtract(a, b)) for a, b in zip(pts[:-1], pts[1:])); assert N.plen(p) > .85 * L - 2 * r

def test_y_branch():
    G = graph(tube(S, [(12, 60, 10), (12, 60, 70), (12, 20, 130)], 2.5) | tube(S, [(12, 60, 70), (12, 100, 130)], 2.5)); assert G.number_of_edges() == 3 and max(dict(G.degree()).values()) == 3

def test_two_parallel_vessels_stay_separate():
    V, *_ = run(tube(S, [(12, 50, 10), (12, 50, 130)], 2) | tube(S, [(12, 59, 10), (12, 59, 130)], 2)); assert nx.number_connected_components(V) == 2 and V.number_of_edges() == 2

def loop_mask():
    a = np.linspace(0, 2 * np.pi, 40); return tube(S, [(12, 60 + 35 * np.sin(t), 60 + 35 * np.cos(t)) for t in a], 2) | tube(S, [(12, 60, 95), (12, 60, 135)], 2)

def test_loop_is_kept_and_listed():
    G = graph(loop_mask()); assert G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G) == 1
    V, *_ = run(loop_mask()); rows, loops = W.to_swc(V); assert len(loops) == 1 and W.validate(rows) == [] and 0 < loops[0][2] < 6

@pytest.mark.parametrize("solid", [True, False])
def test_large_vessel_gives_one_centerline(solid):
    m = tube((40, 120, 160), [(20, 60, 5), (20, 60, 155)], 13)
    if not solid: m &= ~tube((40, 120, 160), [(20, 60, 5), (20, 60, 155)], 9)
    M = fake_maps(m); M['coarse'] = (tube((40, 120, 160), [(20, 60, 5), (20, 60, 155)], 13) * 240).astype(np.uint8)      # the XY/4 scale sees a hollow vessel as solid
    V, *_ = P.trace(M, CFG, DEV, log=lambda *a: None); E = [d for *_, d in V.edges(data=True)]; assert len(E) == 1
    p = E[0]["path"]; assert abs(np.median(p[:, 1]) - 60) < 3 and N.plen(p) > 100
    if solid: assert 10 < np.median(E[0]["r"]) < 16

def test_gap_joined_only_with_evidence():
    m = tube(S, [(12, 60, 10), (12, 60, 60)], 2) | tube(S, [(12, 60, 72), (12, 60, 130)], 2)
    a = graph(m); pr = (m * .9).astype(np.float32); G, n = N.join_gaps(a.copy(), pr); assert n == 0
    pr[tube(S, [(12, 60, 55), (12, 60, 77)], 1.5) & ~m] = .3; G, n = N.join_gaps(a.copy(), pr); N.merge_chains(G); assert n == 1 and nx.number_connected_components(G) == 1

def test_thin_branch_joins_wide_vessel():
    m = tube((40, 160, 160), [(20, 60, 5), (20, 60, 155)], 11) | tube((40, 160, 160), [(20, 60, 80), (20, 150, 80)], 2); V, *_ = run(m); assert nx.number_connected_components(V) == 1

def test_swc_round_trip_and_columns(tmp_path):
    V, *_ = run(tube(S, [(8, 20, 15), (12, 60, 60), (12, 50, 120)], 2)); rows, loops = W.to_swc(V); f = tmp_path / "a.swc"; W.write(f, rows); d = load_swc(f)
    assert np.allclose(d, rows, atol=1e-3) and d[:, 2].max() > 100 and d[:, 4].max() < 24 and (d[:, 6] == -1).sum() == 1 and set(d[:, 1]) == {0}
    s = np.linalg.norm(d[1:, 2:5] - d[d[1:, 6].astype(int) - 1, 2:5], axis=1); assert s.max() < 5
    assert W.validate(np.array([[1, 0, 0, 0, 0, 1, 2], [2, 0, 0, 0, 0, 1, -1]], float)) != []

def hair_scene(hairs=True, vessel="cross", seed=0):
    Sx = (40, 320, 320); r = np.random.default_rng(seed); im = r.normal(.12, .03, Sx); zz, yy, xx = np.indices(Sx); H_ = np.zeros(Sx, bool)
    if hairs:
        for y0 in range(20, 330, 60):
            for x0 in range(-400, 330, 130): H_ |= ((yy - y0 - 2 * zz) ** 2 + ((xx - x0 - 11 * zz) * .35) ** 2 < 81)
        im[H_] += .45
    pts = [(12, 10, 150), (14, 160, 170), (12, 310, 150)] if vessel == "cross" else [(15, 140, 20), (15, 160, 300)]     # second: in-plane, along the hair azimuth
    v = tube(Sx, pts, 3); im[v] = .75 + r.normal(0, .08, v.sum()); return np.clip(im, 0, 1).astype(np.float32), H_ & ~v, v

@pytest.mark.parametrize("vessel", ["cross", "parallel"])
def test_hair_removed_vessel_kept(vessel):
    im, h, v = hair_scene(True, vessel); m = H.detect(im, device=DEV); assert m.found and abs(m.direction[0] - 11) < 4
    c, ex = H.suppress(im, m, device=DEV); mid = slice(8, 30); bg = np.median(im[mid][~(h | v)[mid]])
    assert (c[mid][h[mid]].mean() - bg) < .3 * (im[mid][h[mid]].mean() - bg) and (c[v].mean() - bg) > .6 * (im[v].mean() - bg)

def test_no_hair_stack_unchanged():
    im, *_ = hair_scene(False); m = H.detect(im, device=DEV); c, ex = H.suppress(im, m, device=DEV); assert not m.found and np.array_equal(c, im)

def test_reader_rejects_ambiguous_input(tmp_path):
    f = tmp_path / "a.tif"; tifffile.imwrite(f, np.zeros((64, 64), np.uint8))
    with pytest.raises(InputError): cli.read_stack(f)
    g = tmp_path / "b.tif"; tifffile.imwrite(g, np.zeros((9, 2, 32, 32), np.uint8), imagej=True, metadata={"axes": "ZCYX"})
    with pytest.raises(InputError): cli.read_stack(g)
    assert cli.read_stack(g, 1).shape == (9, 32, 32)

def test_paths_stay_inside_volume():
    V, *_ = run(tube(S, [(0, 2, 0), (1, 118, 139)], 3) | tube(S, [(23, 119, 0), (22, 1, 139)], 3))
    for *_, d in V.edges(data=True): assert (d["path"] >= 0).all() and (d["path"] <= np.array(S) - 1).all()
