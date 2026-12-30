"""Automatic training labels from cached maps + the first-version trace. usage: scripts/training/make_labels.py STACK"""
import sys, json, yaml; sys.path[:0] = ["src"]
import numpy as np; from vesselclear.study.data import *; from vesselclear.study import labels as L, evaluate as E; from vesselclear import pipeline as P
n = sys.argv[1]; C = ROOT / "outputs/first_version/cache"; O = ROOT / "outputs/training/labels"; O.mkdir(parents=True, exist_ok=True); cfg = yaml.safe_load(open(ROOT / "scripts/training/first_version.yaml"))
M = {k: np.load(C / f"{n}_{k}.npy") for k in ("norm", "clean", "hair", "removed", "fine", "medium", "coarse", "hair_idx", "hair_dirs") if (C / f"{n}_{k}.npy").exists()}
V, R, _, info = P.trace(M, cfg, log=lambda s: print(n, s, flush=True)); tr = E.sample_trace(load_trace(n), load_hair_nodes(n)); P3 = tr["P"][:, ::-1]
lab = L.make_labels(M, V, info, P3[tr["call"] == 0], P3[tr["call"] == 1] if (tr["call"] == 1).any() else None)
if M["hair"].any(): lab["paste"] = L.hair_layer(M["norm"], M["hair"], lab["vessel"], M["removed"])
np.savez_compressed(O / f"{n}.npz", norm=M["norm"], **lab); print(n, {k: [round(100 * float((lab[k] == j).mean()), 2) for j in range(3)] for k in ("vessel", "hair", "wide")})
