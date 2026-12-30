"""WT against KO: size classes, layers, and how much the result depends on choices made along the way.
usage: scripts/analysis/ko_vs_wt.py SWCDIR CACHEDIR OUTDIR   -> per-stack measures (VesselClear and manually corrected neuTube) and robust.json"""
import sys, json; sys.path[:0] = ["src"]
import numpy as np
from multiprocessing import Pool
from vesselclear.study.data import ROOT, STACKS, load_hair_nodes, load_stack, load_swc, load_trace
from vesselclear.measure import group_table, load_graph, measure

SW, CA, OUT = (ROOT / a for a in sys.argv[1:4])
GROUP = {n: ("WT", "WT4") if n.startswith("WT") else ("KO", "rhojko2" if "ko2" in n else "rhojko") for n in STACKS}
LAYERS = {"0-10": (0, 10), "10-20": (10, 20), "0-20": (0, 20), "20-40": (20, 40)}
MAIN = {"0-20": (0, 20)}
VARIANTS = {  # name: arguments of `measure`
    "small up to 3, wide over 7": dict(small=3.0, wide=7.0),
    "small up to 5, wide over 9": dict(small=5.0, wide=9.0),
    "surface 3 slices higher": dict(shift=-3.0),
    "surface 3 slices lower": dict(shift=3.0),
}


def one(job):
    n, src = job
    a, hair, out = load_stack(n), np.load(CA / f"{n}_hairp.npy") > 127, {}
    if src == "new":
        rows, g, drop = load_swc(SW / f"{n}.swc"), load_graph(SW / f"{n}_graph.graphml"), ()
    else:
        rows, g, drop = load_trace(n), None, [i for i, c in load_hair_nodes(n).items() if c == "likely hair"]
    out["main"] = measure(rows, a, g, hair, drop, LAYERS)
    if src == "new":
        out |= {v: measure(rows, a, None, hair, drop, MAIN, distance=False, **k) for v, k in VARIANTS.items()}
    json.dump(out["main"], open(OUT / f"{n}_{src}.json", "w"))
    return n, src, out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    R = {}
    with Pool(6) as p:
        for n, s, o in p.imap_unordered(one, [(n, s) for s in ("new", "manual") for n in STACKS]):
            R |= {(n, s, v): m for v, m in o.items()}
            print("done", n, s, flush=True)
    keys = ("small", "medium", "wide", "total", "small_outside_hair", "medium_outside_hair", "wide_outside_hair", "total_outside_hair", "branch", "distance", "radius", "hair_volume")
    T = {}
    for s, v in dict.fromkeys((s, v) for _, s, v in sorted(R, key=lambda k: (k[1] != "new", k[2] != "main"))):
        E = [dict(name=n, group=GROUP[n][0], sample=GROUP[n][1], measures=R[n, s, v]) for n in STACKS]
        for l in LAYERS if v == "main" else MAIN:
            T[f"{s}|{v}|{l}"] = group_table(E, l, keys)
    json.dump(T, open(OUT / "robust.json", "w"), indent=1)
    for k, t in T.items():
        print(k.ljust(42), " ".join(f"{q['measurement']} {q['change_pct']:+.0f}{'*' if q['separated'] else ''}" for q in t if q["change_pct"] == q["change_pct"]))
