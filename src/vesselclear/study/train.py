"""Artifact-aware fine-tuning of vesselFM: one network, two outputs (vessel, hair).

Every step mixes real patches with patches whose answer is known by construction: real hairs lifted from hair-bearing stacks
are pasted onto hair-free ones, and random bright dots are added. The vessel label never changes when an artifact is added, so
the network learns to trace through hairs and to ignore dots.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from ..segment import build_net, load_vesselfm

SCALES = {"fine": (1, 1), "medium": (2, 2), "coarse": (4, 2)}


def two_output_net(device):
    """vesselFM with a second output channel, started from the first one."""
    old = load_vesselfm("ema", "cpu").state_dict()
    net = build_net(2)
    new = net.state_dict()
    for k, v in old.items():
        if new[k].shape == v.shape:
            new[k] = v
        else:
            new[k] = torch.cat([v, v if k.endswith("weight") else v - 3], 0)
    net.load_state_dict(new)
    return net.to(device)


def dots(shape, dev, g):
    """Random bright dots, clustered, as a [z, y, x] layer in 0-1."""
    n = float(torch.rand(1, generator=g)) ** 2 * 6e-4
    c = (
        F.interpolate(
            torch.rand(1, 1, *(max(2, s // 24) for s in shape), generator=g).to(dev),
            size=shape,
            mode="trilinear",
        )[0, 0]
        ** 3
    )
    on = (torch.rand(shape, device=dev) < n * c * 4).float()
    amp = on * (0.4 + 0.9 * torch.rand(shape, device=dev))
    s = 0.8 + float(torch.rand(1, generator=g)) * 0.9
    r = 5
    x = torch.arange(-r, r + 1, device=dev).float()
    k = torch.exp(-(x**2) / (2 * s * s))
    kz = torch.exp(-torch.arange(-2, 3, device=dev).float() ** 2 / (2 * 0.7**2))
    a = amp[None, None]
    a = F.conv3d(a, k.view(1, 1, 1, 1, -1), padding=(0, 0, r))
    a = F.conv3d(a, k.view(1, 1, 1, -1, 1), padding=(0, r, 0))
    return F.conv3d(a, kz.view(1, 1, -1, 1, 1), padding=(2, 0, 0))[0, 0]


class Sampler:
    def __init__(self, files, device, seed=0):
        self.S = []
        self.dev = device
        self.rng = np.random.default_rng(seed)
        self.g = torch.Generator().manual_seed(seed)
        for f in files:
            d = np.load(f)
            s = {k: torch.from_numpy(d[k]) for k in d.files}
            s["pos"] = np.argwhere(d["vessel"][:, ::4, ::4] == 1).astype(np.int32) * [1, 4, 4]
            s["wpos"] = np.argwhere(d["wide"][:, ::4, ::4] == 1).astype(np.int32) * [1, 4, 4]
            s["hairy"] = "paste" in d.files
            self.S.append(s)
        self.clean = [s for s in self.S if not s["hairy"]]
        self.hairy = [s for s in self.S if s["hairy"]]

    def crop(self, s, c, zyx, size):
        Z = s["norm"].shape[0]
        o = []
        for k, fill in c:
            a = s[k]
            z0, y0, x0 = zyx
            z1 = min(Z, z0 + size[0])
            b = a[max(z0, 0) : z1, y0 : y0 + size[1], x0 : x0 + size[2]].to(self.dev).float()
            o.append(
                F.pad(
                    b, (0, size[2] - b.shape[2], 0, size[1] - b.shape[1], 0, size[0] - b.shape[0]), value=fill
                )
            )
        return o

    def corner(self, s, size, pos=None):
        sh = s["norm"].shape
        q = pos[self.rng.integers(len(pos))] if pos is not None and len(pos) else self.rng.integers(0, sh)
        r = [int(q[i] - self.rng.integers(size[i] // 4, 3 * size[i] // 4)) for i in range(3)]
        return [int(np.clip(r[i], 0, max(0, sh[i] - size[i]))) for i in range(3)]

    def sample(self):
        R = self.rng
        sc = R.choice(list(SCALES), p=[0.45, 0.35, 0.2])
        xy, zu = SCALES[sc]
        size = (128 // zu, 128 * xy, 128 * xy)
        s = self.clean if (R.random() < 0.6 or not self.hairy) and self.clean else self.hairy
        s = s[R.integers(len(s))]
        z = self.corner(
            s,
            size,
            None if R.random() < 0.3 else s["wpos"] if sc == "coarse" and R.random() < 0.7 else s["pos"],
        )
        v, y, h, w = self.crop(s, (("norm", 0), ("vessel", 2), ("hair", 2), ("wide", 0)), z, size)
        v = v / 255
        if not s["hairy"] and self.hairy and R.random() < 0.75:  # paste real hairs at about the same depth
            t = self.hairy[R.integers(len(self.hairy))]
            zoom = float(R.uniform(0.7, 1.4)) if xy < 4 else 1.0
            src = (size[0], *(min(int(a / zoom), t["norm"].shape[i + 1]) for i, a in enumerate(size[1:])))
            q = self.corner(t, src)
            q[0] = int(np.clip(z[0] + R.integers(-4, 5), 0, max(0, t["norm"].shape[0] - size[0])))
            p, m = self.crop(t, (("paste", 0), ("hair", 0)), q, src)
            p = p / 255
            if src != size:
                p, m = (
                    F.interpolate(p[:, None], size=size[1:], mode="bilinear", align_corners=False)[:, 0],
                    F.interpolate(m[:, None], size=size[1:], mode="nearest")[:, 0],
                )  # thinner and wider hairs
            k = int(R.integers(4))
            p, m = (torch.rot90(a, k, (1, 2)) for a in (p, m))
            if R.random() < 0.5:
                p, m = p.flip(2), m.flip(2)
            real = h != 2
            v = (v + p * float(R.uniform(0.6, 1.5))).clamp(0, 1)
            on = (m == 1) & (p > 0.04)
            h = torch.where(real & (m > 0), torch.where(on, 1.0, 2.0), h)
            h[(y == 1) & (h == 1)] = 2
        if R.random() < 0.5:
            v = (v + dots(v.shape, self.dev, self.g)).clamp(0, 1)
        k = int(R.integers(4))
        T = torch.stack([v, y, h, w])
        T = torch.rot90(T, k, (2, 3))
        T = T.flip(3) if R.random() < 0.5 else T
        v, y, h, w = T
        v = (v * float(R.uniform(0.75, 1.3)) + float(R.uniform(-0.06, 0.06))).clamp(0, 1) ** float(
            R.uniform(0.8, 1.25)
        )
        v = v + torch.randn_like(v) * float(R.uniform(0, 0.06))
        v = v.clamp(0, 1)
        if sc == "coarse":
            y = torch.where(w > 0, 1.0, torch.where(y == 1, 2.0, y))  # thin vessels are not a coarse target
        if xy > 1:
            v = F.avg_pool2d(v[:, None], xy)[:, 0]
            mx = lambda a: F.max_pool2d(a[:, None].float(), xy)[:, 0]
            av = lambda a: F.avg_pool2d((a == 1).float()[:, None], xy)[:, 0]
            y, h = (
                torch.where(av(a) >= 0.5, 1.0, torch.where(mx(a > 0) > 0, 2.0, 0.0)) for a in (y, h)
            )  # partly covered pixels are ignored
        if zu > 1:
            v = F.interpolate(v[None, None], scale_factor=(zu, 1, 1), mode="trilinear")[0, 0]
            y, h = (a.repeat_interleave(zu, 0) for a in (y, h))
        return v[None], torch.stack([y, h])


def loss_fn(o, t):
    """Masked cross-entropy + Dice per output. The two confusions that matter are weighted up: vessel called on a hair (x4) and
    hair called on a vessel (x15; vessels are so thin that they would otherwise not count)."""
    ok = (t < 2).float()
    y = (t == 1).float()
    b = F.binary_cross_entropy_with_logits(o, y, reduction="none")
    cross = 1 + torch.tensor([3.0, 14.0], device=o.device).view(1, 2, 1, 1, 1) * (y.flip(1) * (1 - y))
    w = ok * (1 + 2 * y) * cross
    bce = (b * w).sum((0, 2, 3, 4)) / w.sum((0, 2, 3, 4)).clamp_min(1)
    p = o.sigmoid() * ok
    inter = (p * y).sum((0, 2, 3, 4))
    dice = 1 - (2 * inter + 100) / (p.sum((0, 2, 3, 4)) + (y * ok).sum((0, 2, 3, 4)) + 100)
    return (bce + dice) @ torch.tensor([1.0, 0.5], device=o.device)


def train(files, out, steps=3000, batch=2, lr=2e-4, device="cuda:0", seed=0, log_every=50):
    """files: label .npz of the training stacks. Saves averaged weights + a JSON log."""
    torch.manual_seed(seed)
    D = Sampler(files, device, seed)
    net = two_output_net(device).train()
    avg = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / 100) * 0.5 * (1 + np.cos(np.pi * i / steps))
    )
    amp = torch.float16 if not torch.cuda.is_bf16_supported(including_emulation=False) else torch.bfloat16
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
    hist, run, t0 = [], [], time.time()
    for i in range(steps):
        x, y = zip(*(D.sample() for _ in range(batch)))
        x, y = torch.stack(x), torch.stack(y)
        with torch.autocast("cuda", amp):
            o = net(x)
        l = loss_fn(o.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(l).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run.append(l.detach())
        with torch.no_grad():
            a = min(0.995, (i + 1) / (i + 10))
            for k, v in net.state_dict().items():
                avg[k].lerp_(v, 1 - a) if v.is_floating_point() else avg[k].copy_(v)
        if (i + 1) % log_every == 0:
            hist.append((i + 1, float(torch.stack(run).mean())))
            run = []
            print(
                f"step {i+1} loss {hist[-1][1]:.4f} {time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                flush=True,
            )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in avg.items()}, out)
    json.dump(
        dict(
            train=[Path(f).stem for f in files],
            steps=steps,
            batch=batch,
            lr=lr,
            seed=seed,
            seconds=time.time() - t0,
            loss=hist,
        ),
        open(out.with_suffix(".json"), "w"),
        indent=1,
    )
