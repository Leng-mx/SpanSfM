"""Scene-local GPU matching. Only allocation capacity is reused between runs."""

import ctypes as ct
from threading import local

import numpy as np

from ._native import load

_P = ct.c_void_p
_I = ct.c_int
_F = ct.c_float
_lib = load("match")
_lib.open_matcher.argtypes = [ct.POINTER(_P), _I, _P]
_lib.close_matcher.argtypes = [_P]
_lib.close_matcher.restype = None
_lib.matcher_bytes.argtypes = [_P]
_lib.matcher_bytes.restype = ct.c_size_t
_lib.set_descriptors.argtypes = [_P, _P, _P, _I, _I]
_lib.match_pairs.argtypes = [_P, _P, _I, _I, _F, _P, _P]
for func in (_lib.open_matcher, _lib.set_descriptors, _lib.match_pairs):
    func.restype = ct.c_char_p


def _check(msg):
    if msg:
        raise RuntimeError(msg.decode())


class Matcher:
    """Use on a single host thread. Start each scene with upload()."""

    def __init__(self, device=0):
        self._ptr = _P()
        name = ct.create_string_buffer(256)
        _check(_lib.open_matcher(ct.byref(self._ptr), device, name))
        self.device = name.value.decode()
        self.n = self.cap = 0

    def close(self):
        if self._ptr:
            _lib.close_matcher(self._ptr)
            self._ptr = _P()
        self.n = self.cap = 0

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def reserved_mib(self):
        return _lib.matcher_bytes(self._ptr) / (1024 * 1024) if self._ptr else 0

    def upload(self, f, sizes):
        """All descriptor components in valid rows must be in [0, 127] for signed MMA."""
        self.n = self.cap = 0
        n, cap, d = f.shape
        sizes = np.ascontiguousarray(sizes, dtype=np.int32)
        if not self._ptr or not (
            1 <= cap <= 1024
            and 2 <= n <= 4096
            and d == 128
            and f.dtype == np.uint8
            and f.flags.c_contiguous
            and sizes.shape == (n,)
            and np.all((sizes >= 0) & (sizes <= cap))
        ):
            raise ValueError(
                "Expected N x K x 128 contiguous RootSIFT bytes and per-image sizes (K ≤ 1024)"
            )
        _check(
            _lib.set_descriptors(self._ptr, f.ctypes.data, sizes.ctypes.data, n, cap)
        )
        self.n, self.cap = n, cap

    def shortlist(self, sample):
        if not self.n or sample <= 0:
            raise ValueError("Expected a positive descriptor sample size")
        pairs = np.column_stack(np.triu_indices(self.n, 1)).astype(np.int32)
        result = np.empty((self.n, self.n), np.int32)
        _check(
            _lib.match_pairs(
                self._ptr,
                pairs.ctypes.data,
                len(pairs),
                sample,
                0.86,
                result.ctypes.data,
                None,
            )
        )
        return result

    def match(self, pairs, ratio):
        links = np.ascontiguousarray(pairs, dtype=np.int32)
        if (
            not self.n
            or links.shape != (len(links), 2)
            or np.any((links < 0) | (links >= self.n))
            or not 0 < ratio <= 1
        ):
            raise ValueError("Invalid candidate image pairs or matching ratio")
        counts = np.empty(len(links), np.int32)
        edges = np.empty((len(links), self.cap, 3), np.float32)
        # Bound the largest host transfer and device output allocation.
        for start in range(0, len(links), 4096):
            part = links[start : start + 4096]
            _check(
                _lib.match_pairs(
                    self._ptr,
                    part.ctypes.data,
                    len(part),
                    0,
                    ratio,
                    counts[start:].ctypes.data,
                    edges[start:].ctypes.data,
                )
            )
        return edges, counts


_local = local()


def matcher_for_thread():
    if not hasattr(_local, "matcher"):
        _local.matcher = Matcher()
    return _local.matcher
