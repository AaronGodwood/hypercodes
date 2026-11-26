"""Cellular chain complex C2 -> C1 -> C0 of a map over F2, as sparse matrices."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .maps import Map




def _incidence(ends: np.ndarray, num_rows: int, num_edges: int) -> sp.csr_matrix:
    rows = ends.ravel()
    cols = np.repeat(np.arange(num_edges), 2)
    M = sp.coo_matrix((np.ones(rows.size, dtype=np.int64), (rows, cols)),
                      shape=(num_rows, num_edges)).tocsr()
    M.sum_duplicates()
    M.data %= 2
    M.eliminate_zeros()
    return M.astype(np.uint8)

def boundary_1(m: Map) -> sp.csr_matrix:
    """d1 : C1 -> C0, shape (V, E). A loop edge has zero boundary."""

    return _incidence(m.edge_vertices, m.num_vertices, m.num_edges)

def boundary_2(m: Map) -> sp.csr_matrix:
    """d2 : C2 -> C1, shape (E, F)."""
    return _incidence(m.edge_faces, m.num_faces, m.num_edges).T.tocsr()
