"""Linear algebra over F2 using bit-packed rows (64 columns per machine word)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp




def to_dense(M) -> np.ndarray:
    """Return M as a 2-D uint8 array with entries reduced mod 2."""
    if sp.issparse(M):
        M = M.toarray()
    A = np.asarray(M)


    if A.ndim == 1:
        A = A[None, :]

    return (A % 2).astype(np.uint8)

def pack(A: np.ndarray) -> np.ndarray:
    """Pack a 0/1 matrix into rows of uint64 words (little-endian bit order)."""
    A = to_dense(A)
    rows, cols = A.shape
    words = max(1, (cols + 63) // 64)
    P8 = np.packbits(A, axis=1, bitorder="little")

    if P8.shape[1] < words * 8:
        P8 = np.pad(P8, ((0, 0), (0, words * 8 - P8.shape[1])))

    return np.ascontiguousarray(P8).view(np.uint64)



def unpack(P: np.ndarray, cols: int) -> np.ndarray:
    """Inverse of :func:`pack`."""
    P8 = np.ascontiguousarray(P).view(np.uint8)
    return np.unpackbits(P8, axis=1, bitorder="little", count=cols)



def _rref_packed(P: np.ndarray, cols: int):
    P = P.copy()
    rows = P.shape[0]
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        w, b = divmod(c, 64)
        bit = np.uint64(1) << np.uint64(b)
        nz = np.flatnonzero(P[r:, w] & bit)


        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            P[[r, p]] = P[[p, r]]
        mask = (P[:, w] & bit) != 0
        mask[r] = False
        if mask.any():
            P[mask] ^= P[r]
        pivots.append(c)
        r += 1

    return P[:r], pivots


def rref(M):
    """Reduced row echelon form over F2. Returns (R, pivot_columns) with R dense uint8."""
    A = to_dense(M)
    R, piv = _rref_packed(pack(A), A.shape[1])
    return unpack(R, A.shape[1]), piv


def rank(M) -> int:
    A = to_dense(M)
    return len(_rref_packed(pack(A), A.shape[1])[1])



def nullspace(M) -> np.ndarray:
    """Basis of {x : M x = 0} over F2, one basis vector per row."""
    A = to_dense(M)
    n = A.shape[1]
    R, piv = rref(A)
    free = np.setdiff1d(np.arange(n), piv)
    N = np.zeros((free.size, n), dtype=np.uint8)
    N[np.arange(free.size), free] = 1

    if piv:
        N[:, piv] = R[:, free].T

    return N




class RowSpace:
    """Row space of a matrix, with fast membership tests for repeated queries."""




    def __init__(self, M):
        A = to_dense(M)
        self.cols = A.shape[1]
        self._R, self.pivots = _rref_packed(pack(A), self.cols)
        self._words = [divmod(c, 64) for c in self.pivots]


    @property
    def rank(self) -> int:
        return len(self.pivots)


    def contains(self, v) -> bool:
        x = pack(to_dense(v))[0].copy()

        for i, (w, b) in enumerate(self._words):
            if (x[w] >> np.uint64(b)) & np.uint64(1):
                x ^= self._R[i]
        return not x.any()
