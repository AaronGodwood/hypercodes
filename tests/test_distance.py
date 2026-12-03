import pytest

from hypercodes import SurfaceCode, klein_quartic, psl2_map, torus_map



@pytest.mark.parametrize("make, max_len", [
    (klein_quartic, 9),
    (lambda: torus_map((4, 0), (0, 4)), 6),
    (lambda: torus_map((3, 1), (1, 4)), 8),
    (lambda: torus_map((2, 3), (-3, 2)), 8),
])
def test_fast_distance_matches_exhaustive(make, max_len):
    code = SurfaceCode(make())
    assert code.distance_z() == code.distance_z_exhaustive(max_len)
    assert code.distance_x() == code.distance_x_exhaustive(max_len)



@pytest.mark.parametrize("make", [klein_quartic, lambda: psl2_map(13, 7, 3)])
def test_single_root_agrees_with_all_roots(make):
    code = SurfaceCode(make())
    n_v, n_f = code.map.num_vertices, code.map.num_faces
    assert code.distance_z(roots=[0]) == code.distance_z(roots=range(n_v))
    assert code.distance_x(roots=[0]) == code.distance_x(roots=range(n_f))

def test_returned_logical_is_a_nontrivial_cycle_of_that_weight():
    code = SurfaceCode(psl2_map(13, 7, 3))
    import numpy as np


    for d, edges, H, L in [(*code.distance_z(return_logical=True), code.hx, code.lx),
                           (*code.distance_x(return_logical=True), code.hz, code.lz)]:
        v = np.zeros(code.n, dtype=np.int64)
        v[edges] = 1
        assert len(edges) == d
        assert not ((H @ v) % 2).any()          # commutes with the opposite checks
        assert ((L @ v) % 2).any()              # anticommutes with some logical
