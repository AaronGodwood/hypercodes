"""Logical operators from a tree-cotree decomposition.

Take a spanning tree T of the graph and a spanning tree T* of the dual graph using
only edges outside T. The 2g edges in neither tree index the logical qubits:
edge e_i gives the Z-logical "fundamental cycle of e_i in T" and the X-logical
"fundamental cycle of e_i in T*". Since T and T* share no edges, the two
families intersect exactly in {e_i}, so L_X L_Z^T = I.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import scipy.sparse as sp

from .maps import Map




def spanning_tree(num_nodes: int, ends: np.ndarray, allowed: np.ndarray):
    """BFS spanning tree from node 0 using edges where ``allowed`` is True.

    Returns (parent, parent_edge, in_tree, depth); parent_edge is -1 at the root.
    """
    adj: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]

    for e in np.flatnonzero(allowed).tolist():
        a, b = int(ends[e, 0]), int(ends[e, 1])
        adj[a].append((b, e))


        if a != b:
            adj[b].append((a, e))
    parent = [-1] * num_nodes
    parent_edge = [-1] * num_nodes
    depth = [0] * num_nodes
    seen = [False] * num_nodes
    seen[0] = True
    in_tree = np.zeros(ends.shape[0], dtype=bool)
    queue = deque([0])

    while queue:
        u = queue.popleft()

        for w, e in adj[u]:
            if not seen[w]:
                seen[w] = True
                parent[w], parent_edge[w] = u, e
                depth[w] = depth[u] + 1
                in_tree[e] = True
                queue.append(w)


    if not all(seen):
        raise RuntimeError("graph restricted to allowed edges is disconnected")

    return parent, parent_edge, in_tree, depth

def fundamental_cycle(e: int, ends: np.ndarray, parent, parent_edge, num_edges: int) -> np.ndarray:
    """Dense reference version: XOR of e and both endpoints' tree paths to the root."""
    v = np.zeros(num_edges, dtype=np.uint8)
    v[e] ^= 1

    for x in (int(ends[e, 0]), int(ends[e, 1])):
        while parent_edge[x] != -1:
            v[parent_edge[x]] ^= 1
            x = parent[x]

    return v




def cycle_matrix(edges: np.ndarray, ends: np.ndarray, parent, parent_edge, depth,
                 num_edges: int) -> sp.csr_matrix:
    """Sparse uint8 matrix whose row i is the fundamental cycle of edges[i] in the tree.

    Walking both endpoints up to their lowest common ancestor gives the same edge set as
    XOR-ing the two root paths, in time proportional to the cycle length.
    """
    indptr = [0]
    indices: list[int] = []
    for e in edges.tolist():
        a, b = int(ends[e, 0]), int(ends[e, 1])
        indices.append(e)
        while a != b:
            if depth[a] >= depth[b]:
                indices.append(parent_edge[a])
                a = parent[a]
            else:
                indices.append(parent_edge[b])
                b = parent[b]
        indptr.append(len(indices))
    M = sp.csr_matrix((np.ones(len(indices), dtype=np.uint8), np.array(indices, dtype=np.int64),
                       np.array(indptr, dtype=np.int64)), shape=(len(edges), num_edges))
    M.sort_indices()

    return M

def tree_cotree(m: Map):
    """Return (lx, lz, logical_edges) with lx, lz sparse uint8 CSR matrices of shape (2g, E).

    Each row is one fundamental cycle of a BFS tree, so the matrices hold O(k log n) entries.
    """
    E = m.num_edges
    pv, pev, T, dv = spanning_tree(m.num_vertices, m.edge_vertices, np.ones(E, dtype=bool))
    pf, pef, Tstar, df = spanning_tree(m.num_faces, m.edge_faces, ~T)
    left = np.flatnonzero(~T & ~Tstar)

    if left.size != 2 * m.genus:
        raise RuntimeError(f"tree-cotree left {left.size} edges, expected 2g = {2 * m.genus}")
    lz = cycle_matrix(left, m.edge_vertices, pv, pev, dv, E)
    lx = cycle_matrix(left, m.edge_faces, pf, pef, df, E)

    return lx, lz, left
