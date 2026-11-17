"""Surface codes from combinatorial maps, built via finite quotients of triangle groups."""

from . import f2
from .maps import Map
from .sources.groups import regular_map, regular_map_from_permutations

__all__ = [
    "f2",
    "Map",
    "regular_map",
    "regular_map_from_permutations",
]
