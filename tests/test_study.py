import numpy as np, pytest
from vesselclear.study import evaluate as E
from vesselclear.study import data as D

def swc(*rows): return np.array(rows, float)

def test_axis_order_and_zero_based_z():
    v = np.zeros((5, 20, 30)); v[2, 10, 25] = 1
    assert E.lookup(v, np.array([[25., 10., 2.]]))[0] == 1
    assert np.isnan(E.lookup(v, np.array([[10., 25., 2.]]))[0])
    assert E.slice_no(np.array([[0, 0, 0.]]))[0] == 1

def test_sampling_preserves_length_and_calls():
    s = swc([1,0,0,0,0,1,-1],[2,0,10,0,0,1,1],[3,0,10,7.3,0,1,2])
    t = E.sample_trace(s, {3: "likely hair"})
    assert t["w"].sum() == pytest.approx(17.3)
    assert t["w"][t["call"] == 1].sum() == pytest.approx(7.3)

def test_crop_moves_coordinates():
    t = E.sample_trace(swc([1,0,100,50,3,1,-1],[2,0,120,50,3,1,1]))
    c = E.crop_trace(t, 40, 60, 105, 200)
    assert c["P"][:, 0].min() >= 0 and np.allclose(c["P"][:, 1], 10) and np.allclose(c["P"][:, 2], 3)

def vol(): return np.zeros((40, 200, 200), bool)

def test_recall_tolerance_and_depth():
    m = vol(); m[5, 104, 20:180] = True            # 4 voxels from trace A, none near B
    t = E.sample_trace(swc([1,0,20,100,5,1,-1],[2,0,179,100,5,1,1],[3,0,20,100,33,1,-1],[4,0,179,100,33,1,3]))
    r = E.trace_metrics(m, t)
    assert r["recall_3"] == 0 and r["recall_5"] == pytest.approx(.5)
    m[5, 102, 20:180] = True
    r = E.trace_metrics(m, t)
    assert r["recall_2"] == pytest.approx(.5) and r["recall_3_1-15"] == 1 and r["recall_3_31-40"] == 0

def test_hair_excluded_from_recall():
    m = vol(); m[5, 100, 20:180] = True
    t = E.sample_trace(swc([1,0,20,100,5,1,-1],[2,0,179,100,5,1,1],[3,0,20,20,5,1,-1],[4,0,60,20,5,1,3],[5,0,99,20,5,1,4]), {4: "likely hair", 5: "unsure"})
    r = E.trace_metrics(m, t)
    assert r["recall_3"] == 1 and r["hair_pickup_3"] == 0 and r["unsure_pickup_3"] == 0
    m[5, 20, 20:60] = True
    r = E.trace_metrics(m, t)
    assert r["recall_3"] == 1 and r["hair_pickup_3"] == pytest.approx(1) and r["unsure_pickup_3"] < .1

def test_chance_low_for_thin_line_and_one_for_full_mask():
    t = E.sample_trace(swc([1,0,20,100,5,1,-1],[2,0,179,100,5,1,1]))
    m = vol(); m[5, 100, 20:180] = True
    s = E.random_shifts()
    assert len(s) >= 8 and np.all((np.linalg.norm(s, axis=1) >= 25) & (np.linalg.norm(s, axis=1) <= 60))
    assert E.trace_metrics(m, t)["chance_3"] < .3
    assert E.trace_metrics(~vol(), t)["chance_3"] == 1

def test_empty_mask():
    t = E.sample_trace(swc([1,0,20,100,5,1,-1],[2,0,179,100,5,1,1]))
    assert E.trace_metrics(vol(), t)["recall_5"] == 0

def test_path_coverage_respects_depth():
    m = vol(); m[10:12, 95:106, 20:100] = True
    p = [(20, 100), (180, 100)]
    assert E.path_coverage(m, p, (11, 12)) == pytest.approx(.5, abs=.01)
    assert E.path_coverage(m, p, (20, 30)) == 0

def test_hollow_check():
    p = [(20, 100), (180, 100)]
    one, two = vol(), vol()
    one[10, 100, :] = True; two[10, 90, :] = True; two[10, 110, :] = True
    assert E.hollow_check(one, p, (5, 15))["single"] == 1
    assert E.hollow_check(two, p, (5, 15))["multiple"] == 1
    assert E.hollow_check(vol(), p, (5, 15))["missed"] == 1

def test_skeleton_length():
    a = vol(); a[5, 5, 10:21] = True; assert E.skeleton_length(a) == pytest.approx(10)
    b = vol(); b[5, np.arange(10, 21), np.arange(10, 21)] = True
    assert E.skeleton_length(b) == pytest.approx(10 * 2 ** .5)
    c = vol(); c[5, 5, 10:21] = True; c[5, 5:16, 10] = True
    assert E.skeleton_length(c) == pytest.approx(20)

def test_amounts():
    m = vol(); m[0:3, 10:20, 10:20] = True; m[34:36, 50:60, 50:60] = True
    a = E.amounts(m, E.skeletonize(m))
    assert a["components"] == 2 and a["volume_pct"] == pytest.approx(100 * 500 / m.size)
    assert a["components_1-15"] == 1 and a["volume_pct_16-30"] == 0

def test_sweep_helpers():
    rows = [dict(threshold=.1, recall=1., chance=.5), dict(threshold=.5, recall=.5, chance=.1)]
    assert E.at_recall(rows, .75)["chance"] == pytest.approx(.3)
    assert E.at_recall(rows, .3) is None
    assert E.separation_auc(rows) > .5

def test_normalize_does_not_amplify_empty_slices():
    from vesselclear.segment import normalize
    r = np.random.default_rng(0); a = np.zeros((40, 64, 64), np.float32)
    a[:20] = r.integers(0, 200, (20, 64, 64)); a[20:] = r.integers(0, 4, (20, 64, 64))
    n = normalize(a, "slice", smooth_z=1)
    assert n[:15].std() > .2 and n[30:].max() < .15 and n.min() >= 0 and n.max() <= 1

def test_tubeness_prefers_tube():
    import torch
    from vesselclear.segment import tubeness
    v = np.zeros((32, 64, 64), np.float32); zz, yy = np.mgrid[:32, :64]
    v[(zz - 16) ** 2 + (yy - 20) ** 2 <= 9, :] = 1
    zz, yy, xx = np.mgrid[:32, :64, :64]; v[(zz - 16) ** 2 + (yy - 48) ** 2 + (xx - 32) ** 2 <= 9] = 1
    for k in ("sato", "frangi"):
        t = tubeness(v, (2.5,), kind=k, device="cpu"); assert t[16, 20, 32] > t[16, 48, 32]

@pytest.mark.skipif(not D.RAW.exists(), reason="raw data absent")
def test_hair_list_matches_swc():
    import csv
    for n in D.STACKS:
        ids = set(D.load_trace(n)[:, 0].astype(int)); assert set(D.load_hair_nodes(n)) <= ids
    t = E.sample_trace(D.load_trace("rhojko_CD31_1_Position4"), D.load_hair_nodes("rhojko_CD31_1_Position4"))
    with open(D.HAIR_CSV) as f:
        for r in csv.DictReader(f):
            if r["image"] != "rhojko_CD31_1_Position4": continue
            L = t["w"][np.isin(t["node"], [int(i) for i in r["swc_node_ids"].split()])].sum()
            assert L >= .7 * float(r["length_voxels"]) and L < float(r["length_voxels"]) + 45

def test_sweep_equals_distance_definition():
    r = np.random.default_rng(1); p = r.random((20, 90, 90)).astype(np.float32) ** 12
    t = E.sample_trace(swc([1,0,5,40,5,1,-1],[2,0,80,45,15,1,1],[3,0,5,10,5,1,-1],[4,0,60,12,8,1,3]), {4: "likely hair"})
    for row in E.sweep(p, t, [.5, .9]):
        m = E.trace_metrics(p > row["threshold"], t)
        for a, b in (("recall", "recall_3"), ("chance", "chance_3"), ("hair", "hair_pickup_3"), ("hair_chance", "hair_chance_3")):
            assert row[a] == pytest.approx(m[b])
