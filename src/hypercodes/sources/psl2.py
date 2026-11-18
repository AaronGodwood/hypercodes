"""Regular maps with automorphism group PSL(2, p), for p a prime with p >= 5.

Elements are 2x2 matrices over F_p of determinant 1, stored as tuples (a, b, c, d)
in a canonical representative of {M, -M}.
"""

from __future__ import annotations

import numpy as np

from ..maps import Map
from .groups import regular_map




def _is_prime(p: int) -> bool:
    return p >= 2 and all(p % q for q in range(2, int(p ** 0.5) + 1))




class PSL2:
    def __init__(self, p: int):
        if not _is_prime(p) or p < 5:
            raise ValueError("p must be a prime >= 5")
        self.p = p
        self.order = p * (p * p - 1) // 2
        self.identity = self.canon((1, 0, 0, 1))




    def canon(self, m):
        p = self.p
        m = tuple(int(x) % p for x in m)
        neg = tuple((-x) % p for x in m)
        return min(m, neg)




    def mul(self, x, y):
        a, b, c, d = x
        e, f, g, h = y

        return self.canon((a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h))


    def inv(self, x):
        a, b, c, d = x
        return self.canon((d, -b, -c, a))




    def element_order(self, x) -> int:
        y, k = x, 1


        while y != self.identity:
            y = self.mul(y, x)
            k += 1

            if k > self.p + 1:
                raise RuntimeError("element order exceeds p + 1")
        return k

    def random(self, rng):
        p = self.p

        while True:
            a, b, c = (int(v) for v in rng.integers(0, p, size=3))


            if a:
                d = (1 + b * c) * pow(a, -1, p) % p
                return self.canon((a, b, c, d))

def find_triangle_generators(p: int, r: int, s: int, seed: int = 0, tries: int = 20000,
                             full_group: bool = True):
    """Random search for (a, b) in PSL(2, p) with ord a = r, ord b = s and ord ab = 2.

    With ``full_group=True`` only pairs generating all of PSL(2, p) are accepted.
    Returns (a, b), or None if the search fails.
    """
    G = PSL2(p)
    rng = np.random.default_rng(seed)


    for _ in range(tries):
        a = G.random(rng)
        if G.element_order(a) != r:
            continue
        x = G.random(rng)
        if G.element_order(x) != 2:
            continue
        b = G.mul(G.inv(a), x)  # then a b = x has order 2

        if G.element_order(b) != s:
            continue

        if full_group:
            m = regular_map(a, b, G.mul)


            if m.meta["group_order"] != G.order:
                continue
        return a, b

    return None


def psl2_map(p: int, r: int, s: int, seed: int = 0, tries: int = 20000,
             full_group: bool = True) -> Map:
    """A regular {r, s} map with rotation group PSL(2, p) (or a subgroup if full_group=False)."""
    gens = find_triangle_generators(p, r, s, seed=seed, tries=tries, full_group=full_group)

    if gens is None:
        raise ValueError(f"no generators of orders ({r}, {s}, 2) found in PSL(2, {p})")
    G = PSL2(p)
    a, b = gens
    return regular_map(a, b, G.mul, name=f"PSL(2,{p}) {{{r},{s}}}",
                       meta={"group": f"PSL(2,{p})", "generators": (a, b), "seed": seed})

def klein_quartic() -> Map:
    """The {7,3} Klein quartic map from PSL(2,7), with x = [[0,1],[-1,0]], y = [[0,1],[-1,1]],
    a = xy and b = y^-1."""
    G = PSL2(7)
    x = G.canon((0, 1, -1, 0))
    y = G.canon((0, 1, -1, 1))
    a, b = G.mul(x, y), G.inv(y)
    return regular_map(a, b, G.mul, name="Klein quartic {7,3}",
                       meta={"group": "PSL(2,7)", "generators": (a, b)})
