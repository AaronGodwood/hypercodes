import pytest

from hypercodes import Map


def test_invalid_maps_are_rejected():
    with pytest.raises(ValueError):
        Map([0, 0], [0, 1])               # not a permutation

    with pytest.raises(ValueError):
        Map([0, 1], [0, 1])               # tau = identity: half-edges


    with pytest.raises(ValueError):
        Map([1, 0, 3, 2], [0, 1, 2, 3])   # tau involution but rho, sigma intransitive
