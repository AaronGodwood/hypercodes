"""Regular maps from Conder's census, read from cached permutation files.

A perm file ``<id>.txt`` has two lines: the 0-based images of the darts under R (face rotation)
and under S (vertex rotation). These match the hypercodes convention directly: rho is right
multiplication by R and sigma is right multiplication by S.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

from ..census.conder import CensusEntry
from ..maps import Map


def perm_path(perm_dir: str | Path, entry_id: str) -> Path:
    return Path(perm_dir) / f"{entry_id}.txt"


def write_perms(path: str | Path, rho: Sequence[int], sigma: Sequence[int]) -> None:
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(" ".join(map(str, rho)) + "\n" + " ".join(map(str, sigma)) + "\n")
    os.replace(tmp, path)


def read_perms(path: str | Path):
    """(rho, sigma) from a two-line text file or a (2, N) uint32 ``.npy`` array."""
    path = Path(path)
    if path.suffix == ".npy":
        a = np.load(path)
        if a.ndim != 2 or a.shape[0] != 2:
            raise ValueError(f"{path}: expected shape (2, N), got {a.shape}")
        return a[0].astype(np.int64), a[1].astype(np.int64)
    lines = path.read_text().split("\n")
    return [int(x) for x in lines[0].split()], [int(x) for x in lines[1].split()]


def census_map(entry: CensusEntry, perm_dir: str | Path) -> Map:
    rho, sigma = read_perms(perm_path(perm_dir, entry.id))
    m = Map(rho, sigma, name=entry.id, vertex_transitive=True, face_transitive=True,
            meta=entry.header())
    checks = [("type", m.type, (entry.p, entry.q)),
              ("num_edges", m.num_edges, entry.num_edges),
              ("genus", m.genus, entry.genus)]
    for what, got, want in checks:
        if got != want:
            raise ValueError(f"{entry.id}: {what} is {got}, census says {want}")
    return m
