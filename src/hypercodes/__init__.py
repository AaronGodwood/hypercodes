"""Surface codes from combinatorial maps, built via finite quotients of triangle groups."""

from . import f2
from .maps import Map
from .surface_code import SurfaceCode
from .sources.groups import regular_map, regular_map_from_permutations
from .sources.psl2 import psl2_map, klein_quartic
from .sources.torus import torus_map

__all__ = [
    "f2",
    "Map",
    "SurfaceCode",
    "regular_map",
    "regular_map_from_permutations",
    "psl2_map",
    "klein_quartic",
    "torus_map",
]
