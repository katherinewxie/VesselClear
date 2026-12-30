"""Stage 1-2: normalize, detect + suppress hair, vesselFM at three scales. Caches uint8 maps. usage: scripts/training/first_maps.py STACK"""
import sys, json, time; sys.path.insert(0, "src")
import numpy as np, torch; from vesselclear.study.data import *; from vesselclear import segment as S, hair as H
n = sys.argv[1]; O = ROOT / "outputs/first_version/cache"; O.mkdir(parents=True, exist_ok=True); u8 = lambda x, k=1.: np.rint(np.clip(x * k, 0, 1) * 255).astype(np.uint8); t = time.time()
v = S.normalize(load_stack(n), "slice"); m = H.detect(v); r, ex = H.suppress(v, m); d = dict(norm=u8(v), clean=u8(r), hair=m.mask, removed=u8(ex))
if m.found:
    a = np.array([[s * np.cos(np.radians(q)), s * np.sin(np.radians(q))] for s, q in m.info["fan"]], np.float32); d["hair_idx"] = m._idx.cpu().numpy().astype(np.uint8); d["hair_dirs"] = a; d["rod"] = u8(m._best.cpu().numpy(), 1 / 2.)
info = dict(found=m.found, direction=[float(x) for x in m.direction], ratio=float(m.ratio), score=float(m.score), mirror=float(m.info["mirror"])); del m; torch.cuda.empty_cache()
net = S.load_vesselfm("ema")
for k, (x, z) in dict(fine=(1, 1), medium=(2, 2), coarse=(4, 2)).items(): d[k] = u8(S.vesselfm_prob(r, net, x, z))
for k, a in d.items(): np.save(O / f"{n}_{k}.npy", a)
info["seconds"] = time.time() - t; info["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9; json.dump(info, open(O / f"{n}.json", "w"), indent=1); print(n, info)
