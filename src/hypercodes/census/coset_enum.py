"""Todd-Coxeter coset enumeration (HLT strategy with coincidence processing), in pure Python.

Used to turn a census presentation into permutations. The result is
checked independently by :func:`check_action`, so a bug here cannot silently produce a wrong map.
"""

from __future__ import annotations

from typing import Sequence

Word = Sequence[tuple[str, int]]


class CosetLimitError(RuntimeError):
    pass


def _letters(w: Word, col: dict[str, int]) -> list[int]:
    # Column 2i is generator i, column 2i + 1 is its inverse.
    out: list[int] = []
    for g, e in w:
        c = col[g] if e > 0 else col[g] ^ 1
        out.extend([c] * abs(e))
    return out


def enumerate_cosets(gens: Sequence[str], relators: Sequence[Word], subgroup: Sequence[Word] = (),
                     max_cosets: int = 4_000_000) -> dict[str, list[int]]:
    """Right action of each generator on the right cosets of <subgroup> in <gens | relators>.

    Returns {generator: images}, with coset 0 the subgroup itself; images are 0-based.
    """
    col = {g: 2 * i for i, g in enumerate(gens)}
    ncol = 2 * len(gens)
    rels = sorted((_letters(r, col) for r in relators), key=len)
    rels = [r for r in rels if r]
    subs = [s for s in (_letters(w, col) for w in subgroup) if s]

    table: list[list[int]] = [[-1] * ncol]
    parent: list[int] = [0]

    def rep(c: int) -> int:
        root = c
        while parent[root] != root:
            root = parent[root]
        while parent[c] != root:
            parent[c], c = root, parent[c]
        return root

    def define(c: int, x: int) -> None:
        n = len(table)
        if n >= max_cosets:
            raise CosetLimitError(f"more than {max_cosets} cosets defined")
        row = [-1] * ncol
        row[x ^ 1] = c
        table.append(row)
        parent.append(n)
        table[c][x] = n

    def coincidence(a: int, b: int) -> None:
        queue: list[int] = []

        def merge(k: int, l: int) -> None:
            k, l = rep(k), rep(l)
            if k != l:
                k, l = min(k, l), max(k, l)
                parent[l] = k
                queue.append(l)

        merge(a, b)
        i = 0
        while i < len(queue):
            e = queue[i]
            i += 1
            row_e = table[e]
            for x in range(ncol):
                f = row_e[x]
                if f < 0:
                    continue
                if table[f][x ^ 1] == e:
                    table[f][x ^ 1] = -1
                e1, f1 = rep(e), rep(f)
                if table[e1][x] >= 0:
                    merge(f1, table[e1][x])
                elif table[f1][x ^ 1] >= 0:
                    merge(e1, table[f1][x ^ 1])
                else:
                    table[e1][x] = f1
                    table[f1][x ^ 1] = e1

    def scan_and_fill(c: int, w: list[int]) -> None:
        f, b = c, c
        i, j = 0, len(w) - 1
        while True:
            while i <= j and table[f][w[i]] >= 0:
                f = table[f][w[i]]
                i += 1
            if i > j:
                if f != b:
                    coincidence(f, b)
                return
            while j >= i and table[b][w[j] ^ 1] >= 0:
                b = table[b][w[j] ^ 1]
                j -= 1
            if j < i:
                coincidence(f, b)
                return
            if i == j:
                table[f][w[i]] = b
                table[b][w[i] ^ 1] = f
                return
            define(f, w[i])

    for s in subs:
        scan_and_fill(0, s)
    c = 0
    while c < len(table):
        for r in rels:
            if parent[c] != c:
                break
            scan_and_fill(c, r)
        if parent[c] == c:
            row = table[c]
            for x in range(ncol):
                if row[x] < 0:
                    define(c, x)
        c += 1

    live = [k for k in range(len(table)) if parent[k] == k]
    new = {k: i for i, k in enumerate(live)}
    return {g: [new[rep(table[k][col[g]])] for k in live] for g in gens}


def apply_word(images: dict[str, list[int]], w: Word, start: int) -> int:
    inverses: dict[str, list[int]] = {}
    x = start
    for g, e in w:
        if e < 0 and g not in inverses:
            p = images[g]
            inv = [0] * len(p)
            for i, y in enumerate(p):
                inv[y] = i
            inverses[g] = inv
        perm = images[g] if e > 0 else inverses[g]
        for _ in range(abs(e)):
            x = perm[x]
    return x


def check_action(images: dict[str, list[int]], relators: Sequence[Word],
                 subgroup: Sequence[Word] = ()) -> None:
    """Raise unless every relator acts trivially and the subgroup fixes point 0."""
    n = len(next(iter(images.values())))
    for g, p in images.items():
        if sorted(p) != list(range(n)):
            raise ValueError(f"image of {g} is not a permutation")
    for r in relators:
        for x in range(n):
            if apply_word(images, r, x) != x:
                raise ValueError(f"relator {r} does not act trivially on point {x}")
    for s in subgroup:
        if apply_word(images, s, 0) != 0:
            raise ValueError(f"subgroup generator {s} does not fix point 0")
