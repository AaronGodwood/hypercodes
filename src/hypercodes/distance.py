"""Distances of surface codes: shortest homologically non-trivial cycles.

``shortest_nontrivial_cycle`` is the fast method. For each root v it grows a BFS
tree level by level and examines every non-tree edge (a, b) leaving the frontier,
whose candidate cycle is P(v, a) + ab + P(b, v). Z2-homological non-triviality
satisfies Thomassen's 3-path condition, so a shortest non-trivial cycle through v
appears among these candidates. Each BFS is truncated once no shorter candidate can
appear (level L with 2L + 1 >= best), so using every vertex as a root stays cheap.

Each edge carries a signature, a row of uint64 words. A candidate is non-trivial iff
the XOR of the signatures along it is non-zero:

* exact signatures (``exact_signatures``): bit i is L[i, e], in ceil(k/64) words;
* projected signatures (``projected_signatures``): one random 64-bit word per logical,
  see that function for why this is safe.

``shortest_nontrivial_cycle_exhaustive`` enumerates every simple cycle up to a
given length. It is intended as an independent check on small codes.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import scipy.sparse as sp

# Bound on uint64 words held by one block of candidate signatures (about 32 MB).
_BLOCK_WORDS = 1 << 22

def _xor_rows(L, words: np.ndarray) -> np.ndarray:
    """Signature of edge e: XOR of words[i] over the logicals i that contain e."""
    C = sp.coo_matrix(L)
    odd = (C.data % 2).astype(bool)
    sig = np.zeros((L.shape[1], words.shape[1]), dtype=np.uint64)
    np.bitwise_xor.at(sig, C.col[odd], words[C.row[odd]])

    return sig




def exact_signatures(L) -> np.ndarray:
    """(n, ceil(k/64)) uint64 array whose bit i (in word i // 64) is L[i, e]."""
    k = L.shape[0]
    words = np.zeros((k, max(1, -(-k // 64))), dtype=np.uint64)
    i = np.arange(k)
    words[i, i // 64] = np.left_shift(np.uint64(1), (i % 64).astype(np.uint64))

    return _xor_rows(L, words)


def projected_signatures(L, bits: int = 64, seed: int = 0) -> np.ndarray:
    """(n, bits/64) uint64 signatures from a random projection of the k logicals.

    Draw one random ``bits``-bit word w_i per logical i; the signature of edge e is the XOR
    of w_i over the logicals containing e. For a cycle c this is P (L c), with P the random
    bits x k matrix whose columns are the w_i.

    Correctness: if P (L c) != 0 then L c != 0, so every cycle the search accepts is a
    genuine non-trivial logical, and the reported distance is an exact upper bound attained
    by an explicit operator (which the caller re-verifies with exact arithmetic). The only
    failure is P killing a shorter non-trivial cycle (L c != 0 but P (L c) = 0), which has
    probability 2^-bits per candidate, so at most (number of candidate cycles examined)
    x 2^-bits per run.

    When k <= bits the exact signature is returned instead (bit i = L[i, e]): no projection.
    """
    k = L.shape[0]


    if k <= bits:
        sig = exact_signatures(L)

        return np.pad(sig, ((0, 0), (0, bits // 64 - sig.shape[1])))
    rng = np.random.default_rng(seed)
    words = rng.integers(0, np.iinfo(np.uint64).max, size=(k, bits // 64), dtype=np.uint64,
                         endpoint=True)
    return _xor_rows(L, words)




def csr_adjacency(ends: np.ndarray, num_nodes: int):
    """(indptr, neighbour, edge) arrays: half-edges grouped by source node. Loops appear once."""
    E = ends.shape[0]
    a, b = ends[:, 0].astype(np.int64), ends[:, 1].astype(np.int64)
    proper = a != b
    src = np.concatenate([a, b[proper]])
    dst = np.concatenate([b, a[proper]])
    eid = np.concatenate([np.arange(E), np.arange(E)[proper]])
    order = np.argsort(src, kind="stable")
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=num_nodes), out=indptr[1:])

    return indptr, dst[order], eid[order]

def _tree_cycle(u: int, w: int, e: int, parent: np.ndarray, pedge: np.ndarray) -> set[int]:
    cyc = {e}

    for x in (u, w):
        while pedge[x] != -1:
            cyc ^= {int(pedge[x])}
            x = int(parent[x])

    return cyc

def shortest_nontrivial_cycle(ends: np.ndarray, num_nodes: int, sig: np.ndarray,
                              roots: Iterable[int] | None = None, adjacency=None):
    """Return (length, edge_indices) of a shortest cycle with non-zero signature.

    ``sig`` is an (E, W) uint64 array. ``roots`` must contain at least one vertex lying on
    some shortest non-trivial cycle; for a vertex-transitive graph any single root works,
    and ``None`` uses all. Returns (None, None) if every cycle is trivial (k = 0).
    """
    sig = np.ascontiguousarray(sig, dtype=np.uint64)

    if sig.ndim == 1:
        sig = sig[:, None]
    W = sig.shape[1]
    indptr, nbr, eid = adjacency if adjacency is not None else csr_adjacency(ends, num_nodes)
    dist = np.full(num_nodes, -1, dtype=np.int64)
    parent = np.full(num_nodes, -1, dtype=np.int64)
    pedge = np.full(num_nodes, -1, dtype=np.int64)
    h = np.zeros((num_nodes, W), dtype=np.uint64)
    block = max(1, _BLOCK_WORDS // W)
    best = float("inf")
    best_edges = None
    for root in (range(num_nodes) if roots is None else roots):
        root = int(root)
        dist[root], parent[root], pedge[root] = 0, -1, -1
        h[root] = 0
        visited = [np.array([root])]
        frontier = visited[0]
        level = 0

        while frontier.size and 2 * level + 1 < best:
            starts = indptr[frontier]
            counts = indptr[frontier + 1] - starts
            idx = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
            U = np.repeat(frontier, counts)
            Wn, Ed = nbr[idx], eid[idx]
            keep = Ed != pedge[U]
            U, Wn, Ed = U[keep], Wn[keep], Ed[keep]

            new = np.flatnonzero(dist[Wn] < 0)
            child, first = np.unique(Wn[new], return_index=True)
            tree = new[first]
            dist[child] = level + 1
            parent[child] = U[tree]
            pedge[child] = Ed[tree]
            h[child] = h[U[tree]] ^ sig[Ed[tree]]
            visited.append(child)

            cand = np.ones(U.size, dtype=bool)
            cand[tree] = False
            cu, cw, ce = U[cand], Wn[cand], Ed[cand]

            for lo in range(0, cu.size, block):
                bu, bw, be = cu[lo:lo + block], cw[lo:lo + block], ce[lo:lo + block]
                nz = np.flatnonzero((h[bu] ^ h[bw] ^ sig[be]).any(axis=1))

                if nz.size == 0:
                    continue
                lengths = dist[bu[nz]] + dist[bw[nz]] + 1
                for j in np.argsort(lengths, kind="stable"):
                    if lengths[j] >= best:
                        break
                    t = nz[j]
                    cyc = _tree_cycle(int(bu[t]), int(bw[t]), int(be[t]), parent, pedge)
                    if len(cyc) < best:
                        best, best_edges = len(cyc), np.array(sorted(cyc))
            frontier = child
            level += 1
        dist[np.concatenate(visited)] = -1
    if best_edges is None:
        return None, None
    return int(best), best_edges




def verify_logical(edges, checks, logicals) -> None:
    """Raise unless the edge set commutes with ``checks`` and anticommutes with some logical.

    For a Z-logical pass (H_X, L_X); for an X-logical pass (H_Z, L_Z). Exact sparse arithmetic.
    """
    v = np.zeros(checks.shape[1], dtype=np.int64)
    v[np.asarray(edges, dtype=np.int64)] = 1

    if ((sp.csr_matrix(checks, dtype=np.int64) @ v) % 2).any():
        raise ValueError("returned edge set is not a cycle: it fails the opposite-type checks")
    if not ((sp.csr_matrix(logicals, dtype=np.int64) @ v) % 2).any():
        raise ValueError("returned cycle is homologically trivial")

def _adjacency(ends: np.ndarray, num_nodes: int):
    adj: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]

    for e in range(ends.shape[0]):
        a, b = int(ends[e, 0]), int(ends[e, 1])
        adj[a].append((b, e))

        if a != b:
            adj[b].append((a, e))

    return adj



def shortest_nontrivial_cycle_exhaustive(ends: np.ndarray, num_nodes: int,
                                         is_nontrivial: Callable[[list[int]], bool],
                                         max_length: int):
    """Shortest non-trivial simple cycle of length <= max_length, by enumerating them all.

    Returns (length, edge_indices) or (None, None) if no non-trivial cycle that short exists.
    """
    adj = _adjacency(ends, num_nodes)

    for e in range(ends.shape[0]):
        if ends[e, 0] == ends[e, 1] and is_nontrivial([e]):
            return 1, np.array([e])



    class _Found(Exception):
        pass
    for L in range(2, max_length + 1):
        for s in range(num_nodes):
            path: list[int] = []
            on_path = {s}



            def dfs(u: int):
                depth = len(path)


                for w, e in adj[u]:
                    if e in path:
                        continue

                    if w == s:
                        if depth + 1 == L and is_nontrivial(path + [e]):
                            raise _Found(path + [e])
                    elif w > s and w not in on_path and depth + 1 < L:
                        path.append(e)
                        on_path.add(w)
                        dfs(w)
                        path.pop()
                        on_path.discard(w)


            try:
                dfs(s)
            except _Found as f:
                return L, np.array(sorted(f.args[0]))

    return None, None
