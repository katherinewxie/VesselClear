"""Trace a stack from Python.

from vesselclear import trace_stack
result = trace_stack("skin.tif")
result.save("skin.swc")
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

CONFIG = Path(__file__).parent / "configs" / "default.yaml"


def load_config(path=None) -> dict:
    import yaml

    with open(path or CONFIG) as f:
        return yaml.safe_load(f)


def usable_gpus() -> list:
    """GPUs that this PyTorch build can really run on, most free memory first."""
    import torch

    out = []
    for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
        try:
            torch.ones(
                2, device=f"cuda:{i}"
            ).sum().item()  # fails on cards newer or older than the build supports
            out.append((torch.cuda.mem_get_info(i)[0], i))
        except RuntimeError:
            pass
    return [f"cuda:{i}" for _, i in sorted(out, reverse=True)]


def pick_device(name="auto") -> str:
    """'auto' takes the usable GPU with the most free memory, or the CPU when there is none."""
    if name == "auto":
        return (usable_gpus() or ["cpu"])[0]
    return "cuda:0" if name == "cuda" else name


@dataclass
class Result:
    """A finished trace. `rows` are SWC rows in voxels; `save` writes all files."""

    raw: np.ndarray
    network: object
    rejected: list
    maps: dict = field(repr=False)
    info: dict
    config: dict = field(repr=False)
    source: str | None = None

    @property
    def rows(self) -> np.ndarray:
        import networkx as nx
        from .swc import to_swc

        G = nx.MultiGraph()
        G.add_nodes_from(self.network.nodes(data=True))
        G.add_edges_from(
            (u, v, k, dict(d))
            for u, v, k, d in self.network.edges(keys=True, data=True)
            if d["call"] == "vessel"
        )
        G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
        return to_swc(G, self.config["swc_step"])[0]

    def save(self, output, voxel_size=None, units="voxel", qc=True) -> dict:
        from .pipeline import save

        if units == "um" and not voxel_size:
            raise ValueError("micrometer coordinates need a voxel size")
        return save(
            output,
            self.network,
            self.rejected,
            self.maps,
            self.info,
            self.config,
            self.raw,
            voxel_size,
            units,
            qc,
            self.source,
        )


def trace_stack(stack, config=None, weights=None, device="auto", channel=None, log=lambda *a: None) -> Result:
    """Trace the vessels in a stack: a file path or a [z, y, x] array of 8- or 16-bit integers."""
    from . import pipeline as P
    from .io import InputError, read_stack

    source = None
    if isinstance(stack, (str, Path)):
        source, stack = str(stack), read_stack(stack, channel)
    elif stack.ndim != 3 or stack.dtype not in (np.uint8, np.uint16):
        raise InputError(f"need a 3D array of 8- or 16-bit integers, got {stack.dtype} {stack.shape}")
    cfg = config if isinstance(config, dict) else load_config(config)
    dev = pick_device(device)
    try:
        M, info = P.compute_maps_v2(stack, cfg, dev, weights)
    except RuntimeError as e:
        if (
            dev.startswith("cuda")
            and "OOM" in f"{e} {e.__cause__}"
            or "out of memory" in f"{e} {e.__cause__}"
        ):
            raise RuntimeError(
                f"{dev} ran out of memory; free it, choose another GPU, or use device='cpu'"
            ) from e
        raise
    V, R, t, _ = P.trace(M, cfg, dev, log)
    info.update(t, device=dev)
    return Result(stack, V, R, M, info, cfg, source)
