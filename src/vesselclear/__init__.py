"""VesselClear: automatic tracing of blood vessels in 3D microscopy stacks, with hairs and other artifacts kept out."""

import os

# On a server with fragmented memory, asking for huge pages can make every large array many times slower.
# It affects speed only, and must be set before NumPy is first imported. A value set by the user wins.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

from ._version import __version__  # noqa: E402

from .api import Result, load_config, trace_stack  # noqa: E402
from .io import load_swc, read_stack  # noqa: E402

__all__ = ["Result", "load_config", "load_swc", "read_stack", "trace_stack", "__version__"]
