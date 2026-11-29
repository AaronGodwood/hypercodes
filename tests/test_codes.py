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
