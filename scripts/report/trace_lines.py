"""Vector-only data for the comparison page (no image pixels). usage: scripts/report/trace_lines.py STACK [SWCDIR]
Per stack: polylines as flat integer lists [x,y,z,dx,dy,dz,...] by class:
both = VesselClear within TOL of a neuTube line, new = VesselClear only, missed = neuTube only (hairs listed in KO_hair_traces excluded),
oldhair = neuTube nodes listed as likely hair, hair / unsure = removed / uncertain VesselClear segments."""
import sys, json; sys.path.insert(0, "src")
import numpy as np; from scipy.spatial import cKDTree
from vesselclear.study.data import *; from vesselclear.study import evaluate as E
D = ROOT / (sys.argv[2:] or ["outputs/final/swc"])[0]; W = ROOT / "outputs/report"; W.mkdir(parents=True, exist_ok=True); TOL = 3.
def rd(p):
    try: d = load_swc(p); return d if d.size else np.zeros((0, 7))
    except Exception: return np.zeros((0, 7))
def lines(d, cls):
    """chains of SWC links with constant class (class of a link = class of its child node)"""
    ix = {int(r[0]): i for i, r in enumerate(d)}; par = np.array([ix.get(int(r[6]), -1) for r in d]); out = {}; end = {}
    for i, p in enumerate(par):
        if p < 0: continue
        c = cls[i]; k = (p, c)
        if k in end: L = end.pop(k); L.append(i)
        else: L = [p, i]; out.setdefault(c, []).append(L)
        end[(i, c)] = L
    return out
def enc(d, L):
    q = np.rint(d[L][:, 2:5]).astype(int); q = q[np.r_[True, (np.diff(q, axis=0) != 0).any(1)]]
    return np.vstack([q[:1], np.diff(q, axis=0)]).ravel().tolist() if len(q) > 1 else None
def main(st):
    new, ha, un, old = rd(D / f"{st}.swc"), rd(D / f"{st}_hair.swc"), rd(D / f"{st}_uncertain.swc"), load_trace(st); hn = load_hair_nodes(st); P, Q = E.sample_trace(old)["P"], E.sample_trace(new)["P"]
    near = lambda a, b: cKDTree(b).query(a[:, 2:5], distance_upper_bound=TOL)[0] <= TOL; n1 = near(new, P); n2 = near(old, Q); out = {}
    for d, c in ((new, np.where(n1, "both", "new")), (old, np.array(["oldhair" if hn.get(int(r[0]), "") == "likely hair" else ("both_old" if k else "missed") for r, k in zip(old, n2)])), (ha, np.full(len(ha), "hair")), (un, np.full(len(un), "unsure"))):
        for k, v in lines(d, c).items():
            if k != "both_old": out[k] = [e for e in (enc(d, L) for L in v) if e]
    keep = np.array([hn.get(int(r[0]), "") != "likely hair" for r in old]); out["old"] = [e for e in (enc(old, L) for L in lines(old, np.where(keep, "k", "h")).get("k", [])) if e]
    a = load_stack(st).shape; json.dump(dict(shape=a, lines=out), open(W / f"{st}.json", "w"), separators=(",", ":")); print(st, a, {k: len(v) for k, v in out.items()}, round((W / f"{st}.json").stat().st_size / 1e6, 2), "MB")
if __name__ == "__main__": main(sys.argv[1])
