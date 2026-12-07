"""Per-code evidence for the acceptance criteria R1-R3.

R1: F, V, E match |G|/r, |G|/s, |G|/2 (uniform type with V q = F p = 2E) and H_X H_Z^T = 0.
R2: k by F2 rank, k = 2g, L_X L_Z^T = I, logicals independent of the stabilisers.
R3: distances cross-checked as strongly as the size allows. ``distance_method`` is one of
exhaustive, all_roots, single_root_exact or single_root_projected (see SurfaceCode.distance_x).
"""

from __future__ import annotations

from .surface_code import SurfaceCode

R1_CHECKS = ("H_X H_Z^T != 0",)




def check_code(code: SurfaceCode, *, exhaustive_max_n: int = 200,
               all_roots_max_n: int = 2000, dense_rank_max_n: int = 10_000) -> dict:
    m = code.map
    V, E, F = m.num_vertices, m.num_edges, m.num_faces
    if code.n <= dense_rank_max_n:
        checks = code.checks(ranks=True)
        rank_hx, rank_hz = code.stabiliser_ranks
        rank_method = "dense"
    else:
        # Map guarantees a connected surface, so the graph and its dual are connected and
        # their incidence matrices have rank V - 1 and F - 1 over F2. Independence of the
        # logicals from the stabilisers then follows from L_X L_Z^T = I plus commutation.
        checks = code.checks(ranks=False)
        rank_hx, rank_hz = V - 1, F - 1
        checks["k != n - rank H_X - rank H_Z"] = code.n - rank_hx - rank_hz == code.k
        rank_method = "connected"

    t = m.type
    uniform = t is not None and V * t[1] == 2 * E and F * t[0] == 2 * E
    r1_ok = uniform and all(checks[c] for c in R1_CHECKS)
    r2_ok = all(ok for name, ok in checks.items() if name not in R1_CHECKS)
    if code.n <= all_roots_max_n:
        dx = code.distance_x(roots=range(F))
        dz = code.distance_z(roots=range(V))
        r3 = "all_roots"
    else:
        dx, dz = code.distance_x(), code.distance_z()
        r3 = f"single_root_{code.resolve_method('auto')}"
    if code.n <= exhaustive_max_n:
        ex, ez = code.distance_x_exhaustive(max_length=dx), code.distance_z_exhaustive(max_length=dz)


        if (ex, ez) != (dx, dz):
            raise ValueError(f"exhaustive distances {(ex, ez)} disagree with BFS {(dx, dz)}")
        r3 = "exhaustive"
    return {"V": V, "E": E, "F": F, "rank_hx": rank_hx, "rank_hz": rank_hz, "rank_method": rank_method,
            "r1_ok": int(r1_ok), "r2_ok": int(r2_ok), "dX": dx, "dZ": dz, "distance_method": r3}
