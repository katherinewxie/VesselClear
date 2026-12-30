"""Reading image stacks and SWC files. Arrays are [z, y, x]; SWC points are (x, y, z), 0-based voxels."""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np


class InputError(ValueError):
    """The input file cannot be used as given."""


def read_stack(path, channel=None):
    """Read one 3D, single-channel, 8- or 16-bit stack (TIFF, or GIF with a warning)."""
    p = Path(path)
    if not p.exists():
        raise InputError(f"{p}: file not found")
    if p.suffix.lower() == ".gif":
        from PIL import Image, ImageSequence

        print("warning: GIF is limited to 8 bits; use the original TIFF if you can", file=sys.stderr)
        a = np.stack([np.asarray(f.convert("L")) for f in ImageSequence.Iterator(Image.open(p))])
    else:
        import tifffile

        with tifffile.TiffFile(p) as t:
            s = t.series[0]
            a, axes = s.asarray(), s.axes
        if "C" in axes or "S" in axes:
            i = axes.index("C" if "C" in axes else "S")
            if channel is None:
                raise InputError(f"{p.name} has {a.shape[i]} channels; choose one with --channel")
            a = np.take(a, channel, i)
    a = np.squeeze(a)
    if a.ndim != 3 or min(a.shape) < 5:
        raise InputError(f"{p.name}: need one 3D stack with at least 5 slices, got shape {a.shape}")
    if a.dtype not in (np.uint8, np.uint16):
        raise InputError(f"{p.name}: need 8- or 16-bit data, got {a.dtype}")
    return a


def load_swc(path) -> np.ndarray:
    """Return an [N, 7] float array: id, type, x, y, z, radius, parent."""
    d = np.loadtxt(path, comments="#", ndmin=2)
    if d.size == 0:
        return np.zeros((0, 7))
    if d.shape[1] != 7:
        raise InputError(f"{path}: expected 7 columns, got {d.shape[1]}")
    return d


def sibling(swc, suffix) -> Path:
    """Companion file written next to a trace, e.g. sibling('a.swc', '_graph.graphml')."""
    p = Path(swc)
    return p.with_name(p.stem + suffix)
