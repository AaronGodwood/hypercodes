import pytest

from hypercodes import SurfaceCode, klein_quartic, psl2_map, torus_map




@pytest.mark.parametrize("make", [
    klein_quartic,
    lambda: torus_map((4, 0), (0, 4)),
    lambda: torus_map((2, 2), (2, -2)),
    lambda: torus_map((3, 1), (1, 4)),
    lambda: psl2_map(13, 7, 3),
    lambda: psl2_map(11, 5, 5),
])
def test_code_is_consistent(make):
    code = SurfaceCode(make())
    code.verify(ranks=True)
    assert code.k == 2 * code.map.genus


def test_klein_quartic_parameters():
    code = SurfaceCode(klein_quartic())
    assert (code.n, code.k) == (84, 6)
    assert (code.distance_x(), code.distance_z()) == (4, 8)




def test_dual_code_swaps_distances():
    code = SurfaceCode(klein_quartic())
    dual = code.dual()
    assert (dual.distance_x(), dual.distance_z()) == (code.distance_z(), code.distance_x())


def test_euclidean_baselines():
    assert SurfaceCode(torus_map((4, 0), (0, 4))).parameters()["d"] == 4
    p = SurfaceCode(torus_map((2, 2), (2, -2))).parameters()
    assert (p["n"], p["k"], p["d"]) == (16, 2, 4)
