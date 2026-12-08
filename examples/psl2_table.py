"""Print [[n, k, dX, dZ]] for a few regular maps with rotation group PSL(2, p)."""

import time

from hypercodes import SurfaceCode, psl2_map

CASES = [(7, 7, 3), (13, 7, 3), (29, 7, 3), (17, 8, 3), (11, 5, 5), (31, 5, 4), (31, 4, 5)]


if __name__ == "__main__":
    print(f"{'source':<22}{'g':>5}{'n':>7}{'k':>5}{'dX':>5}{'dZ':>5}{'k/n':>8}{'time/s':>8}")


    for p, r, s in CASES:
        t0 = time.perf_counter()
        code = SurfaceCode(psl2_map(p, r, s))
        par = code.parameters()
        dt = time.perf_counter() - t0
        print(f"{par['name']:<22}{par['genus']:>5}{par['n']:>7}{par['k']:>5}"
              f"{par['dX']:>5}{par['dZ']:>5}{par['rate']:>8.4f}{dt:>8.2f}")
