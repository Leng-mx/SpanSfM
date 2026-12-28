"""Load only shared libraries compiled from this checkout."""

import ctypes
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def load(name):
    path = Path(__file__).resolve().parents[1] / "build" / f"lib{name}.so"
    if not path.is_file():
        raise ImportError(
            f"Missing {path.name}. Run bash build.sh in the repository root."
        )
    return ctypes.CDLL(str(path))
