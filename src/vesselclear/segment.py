"""Normalization, vesselFM inference and the tubeness baseline. Arrays are [z, y, x]."""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as nd
from .weights import find

VESSELFM = {"ema": "vesselFM_all_ema.pt", "std": "vesselFM_all.pt"}


def normalize(a, mode="slice", lo=1, hi=99, smooth_z=3.0, min_contrast=0.25):
    """Scale to 0-1. 'volume': one percentile pair. 'slice': per-slice percentiles, smoothed
    along z, with contrast >= min_contrast x the median slice contrast of the top half of the
    stack so empty deep slices are not stretched into noise."""
    a = a.astype(np.float32)
    if mode == "volume":
        p, q = np.percentile(a, [lo, hi])
        return np.clip((a - p) / max(q - p, 1e-6), 0, 1)
    if mode != "slice":
        raise ValueError(mode)
    pq = np.array([np.percentile(s, [lo, hi]) for s in a])
    p, q = (nd.gaussian_filter1d(pq[:, i], smooth_z, mode="nearest") for i in (0, 1))
    c = q - p
    c = np.maximum(c, max(1e-6, min_contrast * np.median(c[: max(1, len(c) // 2)])))
    return np.clip((a - p[:, None, None]) / c[:, None, None], 0, 1)


def build_net(out_channels=1):
    from monai.networks.nets import DynUNet

    k, s = [[3] * 3] * 6, [[1] * 3] + [[2] * 3] * 5
    return DynUNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=out_channels,
        kernel_size=k,
        strides=s,
        upsample_kernel_size=[[2] * 3] * 5,
        filters=[32, 64, 128, 256, 320, 320],
        res_block=True,
    )


def load_artifact_aware(path, device="cuda:0"):
    """Fine-tuned network with two outputs: vessel, hair (see study/train.py)."""
    m = build_net(2)
    m.load_state_dict(
        {
            k: v.float() if v.is_floating_point() else v
            for k, v in torch.load(path, map_location="cpu", weights_only=True).items()
        }
    )
    return m.to(device).eval()


def load_vesselfm(weights="ema", device="cuda:0"):
    m = build_net()
    m.load_state_dict(torch.load(find(name=VESSELFM[weights]), map_location="cpu", weights_only=True))
    return m.to(device).eval()


@torch.no_grad()
def vesselfm_prob(
    vol01,
    model,
    xy_down=1,
    z_up=1,
    overlap=0.5,
    blend="gaussian",
    batch=2,
    amp=True,
    device="cuda:0",
    pad_end=False,
):
    """Vessel probability on the input grid ([z, y, x], or [output, z, y, x] for a two-output network). XY is area-averaged
    by xy_down, z interpolated by z_up."""
    from monai.inferers import sliding_window_inference

    x = torch.from_numpy(np.ascontiguousarray(vol01))[None, None].float()
    shape = x.shape[2:]
    if xy_down > 1:
        x = F.avg_pool3d(x, (1, xy_down, xy_down), ceil_mode=True)
    if z_up > 1:
        x = F.interpolate(x, size=(shape[0] * z_up, *x.shape[3:]), mode="trilinear", align_corners=False)
    n = x.shape[2]  # pad_end: blank slices go below the stack, as in training, not on both sides
    if pad_end and n < 128:
        x = F.pad(x, (0, 0, 0, 0, 0, 128 - n))
    with torch.autocast("cuda", enabled=amp and device.startswith("cuda")):
        y = sliding_window_inference(
            x,
            (128,) * 3,
            batch,
            model,
            overlap=overlap,
            mode=blend,
            sw_device=device,
            device="cpu",
            padding_mode="constant",
        )
    y = y[:, :, :n].float()
    if y.shape[2:] != shape:
        y = F.interpolate(y, size=shape, mode="trilinear", align_corners=False)
    y = torch.sigmoid(y)[0].numpy()
    return y[0] if len(y) == 1 else y


def _eig_sym3(a, b, c, d, e, f):
    """Eigenvalues (descending) of [[a,d,e],[d,b,f],[e,f,c]]."""
    q = (a + b + c) / 3
    p = torch.sqrt(((a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2 + 2 * (d * d + e * e + f * f)) / 6).clamp_min(
        1e-12
    )
    A, B, C, D, E_, G = (a - q) / p, (b - q) / p, (c - q) / p, d / p, e / p, f / p
    r = ((A * (B * C - G * G) - D * (D * C - G * E_) + E_ * (D * G - B * E_)) / 2).clamp(-1, 1)
    phi = torch.acos(r) / 3
    l1 = q + 2 * p * torch.cos(phi)
    l3 = q + 2 * p * torch.cos(phi + 2 * np.pi / 3)
    return l1, 3 * q - l1 - l3, l3


@torch.no_grad()
def tubeness(vol01, sigmas=(1.5, 2.5, 4, 7, 11), z_ratio=1.0, kind="sato", device="cuda:0"):
    """Multi-scale bright-tube filter, scale-normalized. z_ratio = z step / xy pixel."""
    best = None
    for s in sigmas:
        sg = (s / z_ratio, s, s)
        H = []
        for o in ((2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)):
            h = nd.gaussian_filter(vol01, sg, order=o, mode="reflect", output=np.float32)
            H.append(torch.from_numpy(h * s * s / z_ratio ** o[0]))
        out = []
        for z in range(0, len(vol01), 16):
            l1, l2, l3 = _eig_sym3(*(h[z : z + 16].to(device) for h in H))
            if kind == "sato":
                v = torch.sqrt((l2.clamp(max=0) * l3.clamp(max=0)))
            else:  # frangi, bright tubes; |l1| smallest
                L = torch.stack([l1, l2, l3])
                L = torch.gather(L, 0, L.abs().argsort(0))
                Ra, Rb = L[1].abs() / L[2].abs().clamp_min(1e-9), L[0].abs() / (
                    L[1] * L[2]
                ).abs().sqrt().clamp_min(1e-9)
                S2 = (L**2).sum(0)
                v = (1 - torch.exp(-2 * Ra**2)) * torch.exp(-2 * Rb**2) * (1 - torch.exp(-S2 / (2 * 0.15**2)))
                v[(L[1] > 0) | (L[2] > 0)] = 0
            out.append(v.cpu())
        out = torch.cat(out).numpy()
        best = out if best is None else np.maximum(best, out)
    return best
