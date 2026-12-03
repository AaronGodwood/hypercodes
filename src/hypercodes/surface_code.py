"""Homological (Kitaev) surface code of a map: qubits on edges, X checks on vertices,
Z checks on faces; H_X = d1 and H_Z = d2^T."""

from __future__ import annotations

import numpy as np

from . import f2
from .chain import boundary_1, boundary_2
from .distance import (csr_adjacency, exact_signatures, shortest_nontrivial_cycle,
                       shortest_nontrivial_cycle_exhaustive, verify_logical)
from .logicals import tree_cotree
from .maps import Map


class SurfaceCode:
    def __init__(self, m: Map):
        self.map = m
        self.hx = boundary_1(m)
        self.hz = boundary_2(m).T.tocsr()
        self.lx, self.lz, self.logical_edges = tree_cotree(m)
        self._dist: dict[str, tuple] = {}


    @property
    def n(self) -> int:
        return self.map.num_edges



    @property
    def k(self) -> int:
        return int(self.lx.shape[0])



    # --- checks -------------------------------------------------------------
    @property
    def stabiliser_ranks(self) -> tuple[int, int]:
        """(rank H_X, rank H_Z) over F2, computed once."""

        if "ranks" not in self._dist:
            self._dist["ranks"] = (f2.rank(self.hx), f2.rank(self.hz))

        return self._dist["ranks"]

    def checks(self, ranks: bool = True) -> dict[str, bool]:
        """Consistency checks by name; each value is True when the check passes.

        Checks H_X H_Z^T = 0, that the logicals commute with the opposite-type checks,
        that L_X L_Z^T = I, and that k = 2g. With ``ranks=True`` it also checks
        k = n - rank H_X - rank H_Z and that the logicals are independent of the stabilisers.
        """
        from scipy.sparse import csr_matrix, identity

        # Everything stays sparse: dense products are several GB at n ~ 1e5, while
        # tree-cotree logicals are short cycles.
        def odd(M) -> bool:
            return bool((M.tocsr().data % 2).any())

        hx, hz = csr_matrix(self.hx, dtype=np.int64), csr_matrix(self.hz, dtype=np.int64)
        lx, lz = csr_matrix(self.lx, dtype=np.int64), csr_matrix(self.lz, dtype=np.int64)
        pairing = (lx @ lz.T).tocsr()
        pairing.data %= 2
        pairing.eliminate_zeros()
        out = {
            "H_X H_Z^T != 0": not odd(hx @ hz.T),
            "Z-logicals do not commute with X checks": not odd(hx @ lz.T),
            "X-logicals do not commute with Z checks": not odd(hz @ lx.T),
            "L_X L_Z^T != I": (pairing != identity(self.k, dtype=np.int64, format="csr")).nnz == 0,
            "k != 2g": self.k == 2 * self.map.genus,
        }


        if ranks:
            rx, rz = self.stabiliser_ranks
            from scipy.sparse import vstack
            out["k != n - rank H_X - rank H_Z"] = self.n - rx - rz == self.k
            out["Z-logicals not independent"] = f2.rank(vstack([self.hz, self.lz])) == rz + self.k
            out["X-logicals not independent"] = f2.rank(vstack([self.hx, self.lx])) == rx + self.k

        return {name: bool(ok) for name, ok in out.items()}




    def verify(self, ranks: bool = True) -> None:
        """Raise AssertionError naming the first failed entry of :meth:`checks`."""

        for name, ok in self.checks(ranks).items():
            assert ok, name
    # --- distances ------------------------------------------------------------
    def _distance(self, which: str, roots, return_logical: bool):
        m = self.map
        if which == "z":
            ends, nodes, sig_l, checks, transitive = m.edge_vertices, m.num_vertices, self.lx, self.hx, m.vertex_transitive
        else:
            ends, nodes, sig_l, checks, transitive = m.edge_faces, m.num_faces, self.lz, self.hz, m.face_transitive
        if roots is None and transitive:
            roots = [0]
        d, edges = shortest_nontrivial_cycle(ends, nodes, exact_signatures(sig_l), roots,
                                             csr_adjacency(ends, nodes))
        if edges is not None:
            verify_logical(edges, checks, sig_l)
        return (d, edges) if return_logical else d

    def distance_z(self, roots=None, return_logical: bool = False):
        """Minimum weight of a non-trivial Z-logical: shortest non-trivial cycle in the graph.

        The returned cycle is re-verified with exact arithmetic.
        """
        return self._distance("z", roots, return_logical)

    def distance_x(self, roots=None, return_logical: bool = False):
        """Minimum weight of a non-trivial X-logical: shortest non-trivial cycle in the dual graph."""
        return self._distance("x", roots, return_logical)

    def distance(self) -> int:
        return min(self.distance_x(), self.distance_z())



    def distance_z_exhaustive(self, max_length: int):
        """Independent check: enumerate graph cycles and test them against rowspace(H_Z)."""
        stab = f2.RowSpace(self.hz)
        n = self.n




        def nontrivial(edges):
            v = np.zeros(n, dtype=np.uint8)
            v[edges] = 1
            return not stab.contains(v)

        return shortest_nontrivial_cycle_exhaustive(self.map.edge_vertices, self.map.num_vertices,
                                                    nontrivial, max_length)[0]


    def distance_x_exhaustive(self, max_length: int):
        """Independent check: enumerate dual-graph cycles and test them against rowspace(H_X)."""
        stab = f2.RowSpace(self.hx)
        n = self.n



        def nontrivial(edges):
            v = np.zeros(n, dtype=np.uint8)
            v[edges] = 1
            return not stab.contains(v)
        return shortest_nontrivial_cycle_exhaustive(self.map.edge_faces, self.map.num_faces,
                                                    nontrivial, max_length)[0]



    def parameters(self) -> dict:
        dx, dz = self.distance_x(), self.distance_z()
        t = self.map.type
        return {"name": self.map.name, "type": t, "genus": self.map.genus, "n": self.n,
                "k": self.k, "dX": dx, "dZ": dz, "d": min(dx, dz), "rate": self.k / self.n}

    def dual(self) -> "SurfaceCode":
        """Code of the dual map: identical up to exchanging X and Z."""
        return SurfaceCode(self.map.dual())



    def __repr__(self) -> str:
        return f"SurfaceCode([[{self.n}, {self.k}]], {self.map!r})"
