"""Oriented combinatorial maps given by two permutations on darts.

Conventions
-----------
A map on N darts is a pair of permutations (rho, sigma):

* the cycles of ``rho`` are the faces,
* the cycles of ``sigma`` are the vertices,
* ``tau = sigma o rho`` (``tau[d] = sigma[rho[d]]``) must be a fixed-point-free
  involution; its 2-cycles are the edges.

For a group G = <a, b> acting on itself by right multiplication with
rho(g) = g a and sigma(g) = g b, faces, vertices and edges are the cosets
g<a>, g<b> and g<ab>. This is the triangle-group quotient construction:
a has order r, b has order s and ab has order 2.
"""

from __future__ import annotations

from collections import deque

import numpy as np

def as_permutation(p, name: str = "permutation") -> np.ndarray:
    p = np.asarray(p, dtype=np.int64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")

    if not np.array_equal(np.sort(p), np.arange(p.size)):
        raise ValueError(f"{name} is not a permutation of 0..{p.size - 1}")
    return p




def inverse(p: np.ndarray) -> np.ndarray:
    inv = np.empty_like(p)
    inv[p] = np.arange(p.size)
    return inv



def orbits(p: np.ndarray):
    """Cycle decomposition of p. Returns (label per point, cycle lengths)."""
    pl = p.tolist()
    n = len(pl)
    labels = [-1] * n
    lengths: list[int] = []


    for start in range(n):
        if labels[start] >= 0:
            continue
        c = len(lengths)
        x, length = start, 0

        while labels[x] < 0:
            labels[x] = c
            x = pl[x]
            length += 1
        lengths.append(length)

    return np.array(labels, dtype=np.int64), np.array(lengths, dtype=np.int64)




def _is_transitive(rho: np.ndarray, sigma: np.ndarray) -> bool:
    r, s = rho.tolist(), sigma.tolist()
    seen = [False] * len(r)
    seen[0] = True
    queue = deque([0])
    count = 1
    while queue:
        d = queue.popleft()


        for x in (r[d], s[d]):
            if not seen[x]:
                seen[x] = True
                count += 1
                queue.append(x)
    return count == len(r)



def isomorphic(m1: "Map", m2: "Map", regular: bool = False) -> bool:
    """True if some dart bijection carries (rho1, sigma1) to (rho2, sigma2), preserving orientation.

    Maps are connected, so an isomorphism is fixed by the image of dart 0; try each candidate.
    With ``regular=True`` (m2 orientably regular) any isomorphism can be composed with an
    automorphism of m2 to fix dart 0, so only that one candidate is tried: O(n) instead of O(n^2).
    """


    if m1.num_darts != m2.num_darts or m1.type != m2.type:
        return False
    r1, s1, r2, s2 = m1.rho.tolist(), m1.sigma.tolist(), m2.rho.tolist(), m2.sigma.tolist()
    n = len(r1)
    for start in ([0] if regular else range(n)):
        phi = [-1] * n
        phi[0] = start
        stack = [0]
        ok = True


        while stack and ok:
            d = stack.pop()


            for a, b in ((r1, r2), (s1, s2)):
                x, y = a[d], b[phi[d]]
                if phi[x] < 0:
                    phi[x] = y
                    stack.append(x)
                elif phi[x] != y:
                    ok = False
                    break

        if ok and len(set(phi)) == n:
            return True
    return False


class Map:
    """A connected oriented map (cellulation of a closed orientable surface)."""



    def __init__(self, rho, sigma, *, name: str = "", vertex_transitive: bool = False,
                 face_transitive: bool = False, meta: dict | None = None):
        rho = as_permutation(rho, "rho")
        sigma = as_permutation(sigma, "sigma")

        if rho.size != sigma.size:
            raise ValueError("rho and sigma act on different numbers of darts")
        n = rho.size
        ident = np.arange(n)
        tau = sigma[rho]
        if np.any(tau == ident):
            raise ValueError("sigma o rho has fixed points, so some edge is a half-edge")


        if not np.array_equal(tau[tau], ident):
            raise ValueError("sigma o rho is not an involution")
        if not _is_transitive(rho, sigma):
            raise ValueError("<rho, sigma> is not transitive, so the surface is disconnected")

        self.rho, self.sigma, self.tau = rho, sigma, tau
        self.name = name
        self.vertex_transitive = vertex_transitive
        self.face_transitive = face_transitive
        self.meta = dict(meta or {})

        self.face_of, self.face_degrees = orbits(rho)
        self.vertex_of, self.vertex_degrees = orbits(sigma)
        first = np.flatnonzero(ident < tau)
        self.edge_darts = np.stack([first, tau[first]], axis=1)
        self.edge_of = np.empty(n, dtype=np.int64)
        self.edge_of[first] = np.arange(first.size)
        self.edge_of[tau[first]] = np.arange(first.size)
        self.edge_vertices = self.vertex_of[self.edge_darts]
        self.edge_faces = self.face_of[self.edge_darts]


    # --- counts -----------------------------------------------------------
    @property
    def num_darts(self) -> int:
        return int(self.rho.size)




    @property
    def num_vertices(self) -> int:
        return int(self.vertex_degrees.size)


    @property
    def num_edges(self) -> int:
        return int(self.edge_darts.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.face_degrees.size)


    @property
    def euler_characteristic(self) -> int:
        return self.num_vertices - self.num_edges + self.num_faces

    @property
    def genus(self) -> int:
        chi = self.euler_characteristic


        if chi % 2:
            raise RuntimeError("odd Euler characteristic for an oriented map")

        return (2 - chi) // 2




    @property
    def type(self):
        """Schlafli type (r, s) if all faces are r-gons and all vertices have degree s, else None."""
        fr, vs = set(self.face_degrees.tolist()), set(self.vertex_degrees.tolist())


        if len(fr) == 1 and len(vs) == 1:
            return (fr.pop(), vs.pop())
        return None

    def dual(self) -> "Map":
        """Dual map on the same darts and the same edge labels (faces and vertices exchanged)."""

        return Map(inverse(self.sigma), inverse(self.rho), name=f"dual of {self.name}".strip(),
                   vertex_transitive=self.face_transitive,
                   face_transitive=self.vertex_transitive, meta=self.meta)



    def __repr__(self) -> str:
        t = self.type
        ts = f"{{{t[0]},{t[1]}}}" if t else "irregular"
        return (f"Map({self.name!r}, type={ts}, V={self.num_vertices}, E={self.num_edges}, "
                f"F={self.num_faces}, genus={self.genus})")
