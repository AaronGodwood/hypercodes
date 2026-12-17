"""Parser for Marston Conder's census of regular orientable and chiral maps (genus 2 to 301).

Each entry gives a presentation of the map's automorphism group on generators R (face rotation),
S (vertex rotation) and, for reflexible maps, T (a reflection). Relators are kept exactly as listed:
some lists omit "obvious" relators, but each list is a complete presentation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

Word = list[tuple[str, int]]

HEADER = re.compile(
    r"^([RC])(\d+)\.(\d+)\s*:\s*Type \{(\d+),(\d+)\}_(\d+)\s+Order (\d+)\s+"
    r"mV = (\d+)\s+mF = (\d+)\s*(Self-dual)?"
)
_SYLLABLE = re.compile(r"\s*([RST])\s*(?:\^\s*(-?\d+))?\s*$")
_GROUP = re.compile(r"\(([^()]*)\)\s*(?:\^\s*(-?\d+))?\s*$")


@dataclass(frozen=True)
class CensusEntry:
    kind: str
    genus: int
    index: int
    p: int
    q: int
    petrie: int
    order: int
    mV: int
    mF: int
    self_dual: bool
    relators: list[Word] = field(repr=False)

    @property
    def id(self) -> str:
        return f"{self.kind}{self.genus}.{self.index}"

    @property
    def generators(self) -> tuple[str, ...]:
        return ("R", "S", "T") if self.kind == "R" else ("R", "S")

    @property
    def num_edges(self) -> int:
        # Order counts the full group (with T) for reflexible maps, the rotation group for chiral ones.
        return self.order // 4 if self.kind == "R" else self.order // 2

    @property
    def num_darts(self) -> int:
        return 2 * self.num_edges

    @property
    def num_vertices(self) -> int:
        return 2 * self.num_edges // self.q

    @property
    def num_faces(self) -> int:
        return 2 * self.num_edges // self.p

    def header(self) -> dict:
        return {"id": self.id, "kind": self.kind, "genus": self.genus, "index": self.index,
                "p": self.p, "q": self.q, "petrie": self.petrie, "order": self.order,
                "mV": self.mV, "mF": self.mF, "self_dual": self.self_dual}


def invert(w: Word) -> Word:
    return [(g, -e) for g, e in reversed(w)]


def power(w: Word, n: int) -> Word:
    return (w if n >= 0 else invert(w)) * abs(n)


def reduce_word(w: Word) -> Word:
    """Merge adjacent syllables in the same generator and drop zero exponents."""
    out: Word = []
    for g, e in w:
        if out and out[-1][0] == g:
            e += out.pop()[1]
        if e:
            out.append((g, e))
    return out


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def _parse_product(s: str) -> Word:
    w: Word = []
    for factor in _split_top_level(s, "*"):
        if m := _SYLLABLE.match(factor):
            w.append((m.group(1), int(m.group(2) or 1)))
            continue
        m = _GROUP.match(factor.strip())
        if not m:
            raise ValueError(f"cannot parse factor {factor!r}")
        inner = _split_top_level(m.group(1), ",")
        if len(inner) == 1:
            base = _parse_product(inner[0])
        elif len(inner) == 2:
            # Magma's commutator convention.
            u, v = _parse_product(inner[0]), _parse_product(inner[1])
            base = invert(u) + invert(v) + u + v
        else:
            raise ValueError(f"unexpected tuple {factor!r}")
        w.extend(power(base, int(m.group(2) or 1)))
    return reduce_word(w)


def parse_relators(text: str) -> list[Word]:
    """Parse a bracketed relator list such as ``[ T^2, (R * S)^2, (R, S) ]``."""
    body = text.strip()
    if not (body.startswith("[") and body.endswith("]")):
        raise ValueError("relator list must be enclosed in [ ]")
    return [_parse_product(r) for r in _split_top_level(body[1:-1]) if r.strip()]


def parse_census_text(text: str) -> list[CensusEntry]:
    lines = text.splitlines()
    entries: list[CensusEntry] = []
    i = 0
    while i < len(lines):
        m = HEADER.match(lines[i])
        i += 1
        if not m:
            continue
        while "[" not in lines[i]:
            i += 1
        chunk = [lines[i]]
        while "]" not in chunk[-1]:
            i += 1
            chunk.append(lines[i])
        i += 1
        rel_text = " ".join(chunk)
        rel_text = rel_text[rel_text.index("["): rel_text.rindex("]") + 1]
        kind, g, idx, p, q, pet, order, mv, mf, sd = m.groups()
        entries.append(CensusEntry(kind=kind, genus=int(g), index=int(idx), p=int(p), q=int(q),
                                   petrie=int(pet), order=int(order), mV=int(mv), mF=int(mf),
                                   self_dual=sd is not None, relators=parse_relators(rel_text)))
    return entries


def parse_census(path: str | Path) -> list[CensusEntry]:
    return parse_census_text(Path(path).read_text())
