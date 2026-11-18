import pytest

from hypercodes import Map, klein_quartic


def test_klein_quartic_cells():
    m = klein_quartic()
    assert (m.num_vertices, m.num_edges, m.num_faces) == (56, 84, 24)
    assert m.genus == 3
    assert m.type == (7, 3)
    assert m.meta["group_order"] == 168



def test_invalid_maps_are_rejected():
    with pytest.raises(ValueError):
        Map([0, 0], [0, 1])               # not a permutation

    with pytest.raises(ValueError):
        Map([0, 1], [0, 1])               # tau = identity: half-edges


    with pytest.raises(ValueError):
        Map([1, 0, 3, 2], [0, 1, 2, 3])   # tau involution but rho, sigma intransitive
