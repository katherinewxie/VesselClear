"""How much apparent vessel loss do hairs alone cause? Two WT stacks are measured as they are and with real KO hairs pasted in.
The vessels are the same, so any difference comes from the hairs and the method. The surface is taken from the clean image.
usage: scripts/analysis/hair_control.py CLEAN_SWCDIR PASTEDIR OUT.json"""
import sys, json; sys.path[:0] = ["src"]
import numpy as np
from multiprocessing import Pool
from vesselclear.study.data import ROOT, load_stack, load_swc
from vesselclear.measure import load_graph, measure

CLEAN, PASTE = ROOT / sys.argv[1], ROOT / sys.argv[2]
KEYS = ("small", "medium", "wide", "total", "small_outside_hair", "medium_outside_hair", "wide_outside_hair", "branch", "distance", "hair_volume")


def one(job):
    n, which = job
    a = load_stack(n)
    d, h = (CLEAN, np.zeros(a.shape, bool)) if which == "clean" else (PASTE / "v2/swc", np.load(PASTE / f"v2/{n}_hairp.npy") > 127)
    m = measure(load_swc(d / f"{n}.swc"), a, load_graph(d / f"{n}_graph.graphml"), h, layers={"0-20": (0, 20), "20-40": (20, 40)})
    return n, which, {l: {k: o[k] for k in KEYS} for l, o in m["layers"].items()}


if __name__ == "__main__":
    R = {}
    with Pool(4) as p:
        for n, w, m in p.imap_unordered(one, [(n, w) for n in ("WT4_cd31_red_3", "WT4_cd31_red_4") for w in ("clean", "hairs")]):
            R.setdefault(n, {})[w] = m
    json.dump(R, open(ROOT / sys.argv[3], "w"), indent=1)
    for l in ("0-20", "20-40"):
        for k in KEYS:
            print(l, k.ljust(20), " | ".join(f"{r['clean'][l][k]:8.1f} -> {r['hairs'][l][k]:8.1f} ({100 * (r['hairs'][l][k] / max(r['clean'][l][k], 1e-9) - 1):+.0f}%)" for r in R.values()))
