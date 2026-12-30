"""Finding the network file. It is not shipped with the package: it derives from vesselFM and is for noncommercial research only."""

from __future__ import annotations
import hashlib
import os
import shutil
from pathlib import Path

DEFAULT = "vesselclear_all.pt"
# release network of version 0.2 and 0.3
KNOWN_SHA256 = {"vesselclear_all.pt": "2c2870193c3adcb4f5b143fe05bc0c8a41323006130058c453a015e35c444cfd"}


def cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vesselclear"


def candidates(name=DEFAULT):
    """Places searched, in order."""
    env = os.environ.get("VESSELCLEAR_WEIGHTS")
    if env:
        yield Path(env) if Path(env).suffix == ".pt" else Path(env) / name
    yield cache_dir() / name
    root = Path(__file__).resolve().parents[2]  # running from a source checkout
    yield root / "models" / name
    yield root / "third_party" / "weights" / name


def find(path=None, name=DEFAULT) -> Path:
    """Resolve a network file: an explicit path wins, then $VESSELCLEAR_WEIGHTS, the cache, and ./models of a checkout."""
    if path is not None and (Path(path).is_absolute() or Path(path).exists() or len(Path(path).parts) > 1):
        if Path(path).exists():
            return Path(path)
        raise FileNotFoundError(f"network file not found: {path}")
    name = str(path or name)
    tried = list(candidates(name))
    for p in tried:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"network file {name} not found. Looked in:\n  "
        + "\n  ".join(map(str, tried))
        + "\nInstall it with: vesselclear weights --install /path/to/"
        + name
    )


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def install(src) -> Path:
    """Copy a network file into the cache. A known file name must have the known checksum."""
    src = Path(src)
    want = KNOWN_SHA256.get(src.name)
    if want and sha256(src) != want:
        raise ValueError(
            f"{src.name}: checksum differs from the released file; it may be damaged or another version"
        )
    dst = cache_dir() / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst
