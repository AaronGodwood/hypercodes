"""Surface codes from combinatorial maps, built via finite quotients of triangle groups."""

from . import f2
from .maps import Map
from .sources.groups import regular_map, regular_map_from_permutations
from .sources.psl2 import psl2_map, klein_quartic
from .sources.torus import torus_map

__all__ = [
    "f2",
    "Map",
    "regular_map",
    "regular_map_from_permutations",
    "psl2_map",
    "klein_quartic",
    "torus_map",
]
