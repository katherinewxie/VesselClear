import numpy as np, pytest
from vesselclear.study import labels as L; from vesselclear import validate as W, network as N


def tube(shape, p, r, amp=1.):
    from scipy.spatial import cKDTree
    g = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3); return (amp * (cKDTree(p).query(g)[0] <= r)).reshape(shape).astype(np.float32)


def line(a, b, n=60): return np.linspace(a, b, n)


def test_tube_test_accepts_tubes_and_rejects_noise_sheets_and_empty():
    g = np.random.default_rng(0); sh = (30, 80, 80); p = line((12, 10, 15), (18, 70, 60)); noise = g.normal(0, .15, sh).astype(np.float32); v = tube(sh, p, 2.5) + noise; ps, _ = W.pieces([p], 24.); r = [2.5] * len(ps)
    assert W.passes(W.tube_scores(v, ps, r)).all(); assert not W.passes(W.tube_scores(noise, ps, r)).any()
    s = noise.copy(); s[:, :, 38:] += 1; q, _ = W.pieces([line((15, 10, 40), (15, 70, 40))], 24.); assert not W.passes(W.tube_scores(s, q, [2.5] * len(q))).any()      # the edge of a wide bright area is not a tube


def test_tube_test_rejects_two_dots_joined_by_a_line():
    sh = (30, 80, 80); v = np.random.default_rng(1).normal(0, .1, sh).astype(np.float32)
    for y in (22, 46): v[14:17, y - 1:y + 2, 39:42] += 1.5
    assert not W.passes(W.tube_scores(v, [line((15, 22, 40), (15, 46, 40), 25)], [2.])).any()


def test_shifted_controls_keep_clear_of_vessels():
    from scipy.spatial import cKDTree
    p = line((5, 20, 20), (5, 100, 100)); t = cKDTree(p); q, i = W.shifted([p[20:35]] * 20, t, (10, 128, 128)); assert len(q) and all(t.query(x)[0].min() > 10 for x in q)


def test_hair_layer_lifts_hair_and_skips_vessels():
    sh = (8, 120, 120); v = np.full(sh, 40, np.uint8); hair = np.zeros(sh, bool); hair[:, 50:68, 10:110] = True; v[hair] = 140; ves = np.zeros(sh, np.uint8); ves[:, :, 60:63] = 1; v[ves == 1] = 250
    o = L.hair_layer(v, hair, ves, np.where(hair, 100, 0).astype(np.uint8)); assert 85 < np.median(o[:, 55:63, 20:50]) < 110; assert o[:, :30].max() < 5; assert o[:, 59, 61].max() <= 101


def test_per_slice_matches_loop():
    from scipy import ndimage as nd
    m = np.random.default_rng(0).random((5, 40, 40)) > .3; assert (N.per_slice(nd.distance_transform_edt, m) == np.stack([nd.distance_transform_edt(s) for s in m])).all()


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU")
def test_vessel_label_is_unchanged_by_pasted_artifacts(tmp_path):
    from vesselclear.study.train import Sampler
    sh = (40, 200, 200); g = np.random.default_rng(0); n = g.integers(20, 60, sh).astype(np.uint8); y = np.zeros(sh, np.uint8); y[18:22, 98:102] = 1; z = np.zeros(sh, np.uint8); np.savez(tmp_path / "a.npz", norm=n, vessel=y, hair=z, wide=z); h = z.copy(); h[:, 40:60] = 1; np.savez(tmp_path / "b.npz", norm=n, vessel=z, hair=h, wide=z, paste=h * 150)
    D = Sampler([tmp_path / "a.npz", tmp_path / "b.npz"], "cuda:0"); hair = 0
    for _ in range(25): x, t = D.sample(); assert x.shape == (1, 128, 128, 128) and t.shape == (2, 128, 128, 128); assert set(t.unique().tolist()) <= {0., 1., 2.}; hair += float((t[1] == 1).sum())
    assert hair > 0


def test_loss_punishes_the_two_confusions_and_skips_ignored():
    import torch; from vesselclear.study.train import loss_fn
    t = torch.zeros(1, 2, 8, 32, 32); t[0, 0, :, 4:6] = 1; t[0, 1, :, 16:28] = 1; good = (t * 2 - 1) * 6; a, b, c = good.clone(), good.clone(), good.clone(); a[0, 0, :, 16:18] = 6; b[0, 1, :, 4:6] = 6; c[0, 1, :, 8:10] = 6
    g, a, b, c = (float(loss_fn(x, t)) for x in (good, a, b, c)); assert g < a and c < b, (g, a, b, c)
    u = t.clone(); u[0, 1, :, 8:10] = 2; d = good.clone(); d[0, 1, :, 8:10] = 6; assert abs(float(loss_fn(d, u)) - g) < .01


def test_round_bodies_flag_disks_but_not_vessels():
    import torch; from vesselclear.classify import round_bodies
    v = np.random.default_rng(0).normal(60, 6, (4, 200, 200)); yy, xx = np.mgrid[:200, :200]; v[:, (yy - 60) ** 2 + (xx - 60) ** 2 < 11 ** 2] = 160; v[:, 138:144, 20:180] = 160; v[:, 20:180, 150:168] = 160
    m = round_bodies(np.clip(v, 0, 255).astype(np.uint8), "cpu"); assert m["round"][2, 30, 30] > .5; assert m["round"][2, 70, 40] < .15; assert m["round"][2, 40, 79] < .15 and m["disk"][2, 40, 79] > .5
