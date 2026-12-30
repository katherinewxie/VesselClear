"""The installed tool: reading, weights lookup, measuring, comparing, group tables, report page and command line."""
import csv, json, subprocess, sys
import numpy as np, pytest, tifffile
import vesselclear
from vesselclear import cli, weights
from vesselclear.compare import compare
from vesselclear.io import InputError, load_swc
from vesselclear.measure import group_table, measure, points
from vesselclear.report import encode_lines, encode_stack
from vesselclear.swc import write

SHAPE = (30, 128, 128)


def line(y, x0, x1, z, r, first=1):
    """One straight vessel along x."""
    x = np.arange(x0, x1 + 1, 2)
    n = len(x)
    return np.c_[np.arange(first, first + n), np.zeros(n), x, np.full(n, y), np.full(n, z), np.full(n, r), [-1, *range(first, first + n - 1)]].astype(float)


@pytest.fixture
def scene(tmp_path):
    """Flat tissue from slice 0 with a small vessel at slice 5 and a medium one at slice 15."""
    im = np.full(SHAPE, 90, np.uint8)
    im[5, 39:42] = 220
    im[13:18, 78:83] = 220
    a = line(40, 10, 110, 5, 2.0)
    rows = np.r_[a, line(80, 10, 60, 15, 6.0, len(a) + 1)]
    tifffile.imwrite(tmp_path / "s.tif", im)
    write(tmp_path / "s.swc", rows)
    return tmp_path, im, rows


def test_core_does_not_import_study_code():
    code = "import sys, vesselclear, vesselclear.cli, vesselclear.pipeline, vesselclear.report, vesselclear.compare; print([m for m in sys.modules if 'study' in m])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "[]"


def test_measure_puts_length_in_the_right_class_and_layer(scene):
    _, im, rows = scene
    m = measure(rows, im, layers={"0-10": (0, 10), "10-20": (10, 20)})["layers"]
    vol = 10 * 128 * 128 / 1e6
    assert m["0-10"]["small"] == pytest.approx(100 / vol) and m["0-10"]["medium"] == 0
    assert m["10-20"]["medium"] == pytest.approx(50 / vol) and m["10-20"]["small"] == 0


def test_measure_physical_units(scene):
    _, im, rows = scene
    a = measure(rows, im, layers={"0-10": (0, 10)})["layers"]["0-10"]
    b = measure(rows, im, layers={"0-10": (0, 10)}, voxel=(0.5, 0.5, 2.0), small=2.0, wide=4.0)["layers"]["0-10"]
    assert b["small"] == pytest.approx(a["small"] * 0.5 / 0.5)  # length x0.5 along x, volume x0.5
    assert b["radius"] == pytest.approx(1.0)


def test_measure_outside_hair_leaves_out_hair_volume_and_length(scene):
    _, im, rows = scene
    hair = np.zeros(SHAPE, bool)
    hair[:, :, :64] = True
    o = measure(rows, im, hair=hair, layers={"0-10": (0, 10)})["layers"]["0-10"]
    assert o["hair_volume"] == pytest.approx(0.5)
    assert o["small_outside_hair"] == pytest.approx(46.5 / (10 * 128 * 64 / 1e6), rel=0.03)


def test_compare_counts_found_length_and_ignores_dropped_nodes():
    ref = np.r_[line(40, 10, 110, 5, 2.0), line(90, 10, 110, 5, 2.0, 52)]
    r = compare(line(41, 10, 110, 5, 2.0), ref, SHAPE)
    assert r["ref_found_in_new"]["3"] == pytest.approx(0.5) and r["new_found_in_ref"]["3"] == 1
    assert compare(line(41, 10, 110, 5, 2.0), ref, SHAPE, drop=range(52, 103))["ref_found_in_new"]["3"] == 1


def test_groups_average_within_a_sample_first():
    e = lambda n, g, s, v: dict(name=n, group=g, sample=s, measures=dict(layers={"0-20": dict(small=v)}))
    q = group_table([e("a", "WT", "m1", 10.0), e("b", "KO", "m2", 2.0), e("c", "KO", "m2", 4.0), e("d", "KO", "m3", 7.0)], keys=("small",))[0]
    assert q["mean"] == {"WT": 10, "KO": 5} and q["change_pct"] == -50 and q["separated"] and q["samples"] == {"WT": 1, "KO": 2}


def test_lines_survive_encoding():
    rows = line(40, 10, 110, 5, 2.0)
    (q,) = encode_lines(rows)[0]
    p = np.cumsum(np.reshape(q, (-1, 3)), 0)
    assert p[0].tolist() == [10, 40, 5] and p[-1].tolist() == [110, 40, 5]
    assert set(encode_lines(rows, np.array(["a"] * 20 + ["b"] * 31))) == {"a", "b"}


def test_weights_lookup_order_and_checksum(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    f = tmp_path / "mine.pt"
    f.write_bytes(b"x")
    assert weights.find(f) == f
    monkeypatch.setenv("VESSELCLEAR_WEIGHTS", str(f))
    assert weights.find() == f
    monkeypatch.delenv("VESSELCLEAR_WEIGHTS")
    with pytest.raises(FileNotFoundError, match="weights --install"):
        weights.find(name="nothing_here.pt")
    bad = tmp_path / weights.DEFAULT
    bad.write_bytes(b"not the network")
    with pytest.raises(ValueError, match="checksum"):
        weights.install(bad)
    assert weights.install(f) == tmp_path / "cache/vesselclear/mine.pt"


def test_command_line_measure_compare_groups_report(scene, capsys):
    d, _, _ = scene
    im, tr = str(d / "s.tif"), str(d / "s.swc")
    assert cli.main(["measure", im, tr, "--layers", "0-10"]) == 0
    assert json.loads((d / "s_measures.json").read_text())["layers"].keys() == {"0-10"}
    assert cli.main(["compare", im, tr, tr]) == 0
    (d / "t.csv").write_text("image,trace,group,sample,name\ns.tif,s.swc,WT,m1,a\ns.tif,s.swc,KO,m2,b\n")
    assert cli.main(["groups", str(d / "t.csv"), "--output", str(d / "g.csv"), "--layers", "0-10"]) == 0
    g = list(csv.DictReader(open(d / "g.csv")))
    assert g[0]["measurement"] == "small" and float(g[0]["change_pct"]) == 0
    assert "too few" in capsys.readouterr().err
    assert cli.main(["report", im, tr, "--reference", tr]) == 0
    page = (d / "s.html").read_text()
    assert "http" not in page.replace("http-equiv", "") and "vesselViewer" in page  # self-contained


def test_command_line_reports_errors_without_a_traceback(tmp_path, capsys):
    assert cli.main(["measure", str(tmp_path / "no.tif"), "x.swc"]) == 2
    assert cli.main(["trace", "a.tif"]) == 2
    f = tmp_path / "um.swc"
    write(f, line(40, 10, 110, 5, 2.0), "units: um")
    tifffile.imwrite(tmp_path / "a.tif", np.zeros(SHAPE, np.uint8) + 50)
    assert cli.main(["measure", str(tmp_path / "a.tif"), str(f)]) == 2
    assert "micrometers" in capsys.readouterr().err


def test_version_is_single_sourced():
    from vesselclear import pipeline

    assert vesselclear.__version__ == pipeline.__version__


def test_drop_small_keeps_objects_of_the_limit_size():
    from vesselclear.pipeline import drop_small

    m = np.zeros((5, 20, 20), bool)
    m[1, 1, 1:5] = True  # 4 voxels
    m[3, 10, 1:6] = True  # 5 voxels, joined by a corner to one more
    m[4, 11, 6] = True
    assert drop_small(m, 5).sum() == 6 and drop_small(m, 4).sum() == 10


def test_missing_hair_mask_is_unknown_not_zero(scene):
    _, im, rows = scene
    o = measure(rows, im, layers={"0-10": (0, 10)})["layers"]["0-10"]
    assert np.isnan(o["hair_volume"]) and np.isnan(o["small_outside_hair"]) and o["small"] > 0


def _slices(e):
    import base64, io
    from PIL import Image

    return np.stack([np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert("L")) for s in e["slices"]])


def test_encoded_stack_keeps_every_slice_position_and_brightness():
    im = np.full((4, 100, 200), 20, np.uint8)
    im[2, 40:60, 120:160] = 200
    e = encode_stack(im, size=100)
    a = _slices(e)
    assert a.shape == (4, 50, 100) and (e["width"], e["height"]) == (100, 50)
    assert abs(int(a[2, 25, 70]) - 200) < 8 and abs(int(a[2, 5, 5]) - 20) < 8 and a[1].max() < 40


def test_encoded_16_bit_stack_uses_one_scale_for_all_slices():
    im = np.zeros((2, 64, 64), np.uint16)
    im[0], im[1] = 4000, 1000
    a = _slices(encode_stack(im)).astype(float)
    assert a[0].mean() > 245 and a[1].mean() == pytest.approx(64, abs=5)
