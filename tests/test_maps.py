import numpy as np
import pytest

from hypercodes import Map, klein_quartic, torus_map



def test_klein_quartic_cells():
    m = klein_quartic()
    assert (m.num_vertices, m.num_edges, m.num_faces) == (56, 84, 24)
    assert m.genus == 3
    assert m.type == (7, 3)
    assert m.meta["group_order"] == 168


def test_dual_swaps_cells_and_keeps_edge_labels():
    m = klein_quartic()
    d = m.dual()
    assert d.type == (3, 7)
    assert (d.num_vertices, d.num_faces) == (m.num_faces, m.num_vertices)
    assert np.array_equal(d.tau, m.tau)
    assert np.array_equal(d.edge_darts, m.edge_darts)



def test_torus_is_genus_one():
    m = torus_map((4, 0), (0, 4))
    assert (m.num_vertices, m.num_edges, m.num_faces, m.genus) == (16, 32, 16, 1)
    assert m.type == (4, 4)



def test_invalid_maps_are_rejected():
    with pytest.raises(ValueError):
        Map([0, 0], [0, 1])               # not a permutation

    with pytest.raises(ValueError):
        Map([0, 1], [0, 1])               # tau = identity: half-edges


    with pytest.raises(ValueError):
        Map([1, 0, 3, 2], [0, 1, 2, 3])   # tau involution but rho, sigma intransitive
