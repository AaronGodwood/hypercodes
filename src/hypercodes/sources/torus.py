"""Square {4,4} tilings of the torus Z^2 / Lambda (Euclidean baselines)."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..maps import Map, inverse

_STEPS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # anticlockwise



def torus_map(v1, v2, name: str = "") -> Map:
    """{4,4} map on Z^2 / <v1, v2>. Vertices are lattice points; darts are (point, direction).

    Translations act transitively on vertices and on faces, so the map is marked
    vertex- and face-transitive.
    """
    (a, c), (b, d) = v1, v2
    det = a * d - b * c

    if det == 0:
        raise ValueError("v1 and v2 are linearly dependent")


    if det < 0:
        (a, c), (b, d), det = (b, d), (a, c), -det
    M = np.array([[a, b], [c, d]], dtype=np.int64)
    adj = np.array([[d, -b], [-c, a]], dtype=np.int64)




    def reduce(pt):
        t = (adj @ np.asarray(pt, dtype=np.int64)) // det
        r = np.asarray(pt, dtype=np.int64) - M @ t

        return (int(r[0]), int(r[1]))

    pts = {reduce((0, 0)): 0}
    order = [reduce((0, 0))]
    queue = deque(order)
    while queue:
        q = queue.popleft()

        for dx, dy in _STEPS:
            w = reduce((q[0] + dx, q[1] + dy))

            if w not in pts:
                pts[w] = len(order)
                order.append(w)
                queue.append(w)


    if len(order) != det:
        raise RuntimeError("lattice point enumeration failed")

    n = 4 * det
    sigma = np.array([4 * (dart // 4) + (dart % 4 + 1) % 4 for dart in range(n)])
    tau = np.empty(n, dtype=np.int64)

    for i, q in enumerate(order):
        for k, (dx, dy) in enumerate(_STEPS):
            j = pts[reduce((q[0] + dx, q[1] + dy))]
            tau[4 * i + k] = 4 * j + (k + 2) % 4
    rho = inverse(sigma)[tau]
    label = name or f"torus Z^2/<{tuple(v1)},{tuple(v2)}>"

    return Map(rho, sigma, name=label, vertex_transitive=True, face_transitive=True,
               meta={"lattice": (tuple(v1), tuple(v2))})
