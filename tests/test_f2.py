import itertools

import numpy as np

from hypercodes import f2


def _rank_reference(A):
    A = A.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = [i for i in range(r, A.shape[0]) if A[i, c]]


        if not piv:
            continue
        A[[r, piv[0]]] = A[[piv[0], r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r



def test_rank_matches_reference_across_word_boundaries():
    rng = np.random.default_rng(1)

    for rows, cols in [(5, 7), (40, 63), (40, 64), (70, 65), (130, 200)]:
        A = (rng.random((rows, cols)) < 0.3).astype(np.uint8)
        assert f2.rank(A) == _rank_reference(A)



def test_nullspace_is_kernel_of_full_dimension():
    rng = np.random.default_rng(2)
    A = (rng.random((30, 90)) < 0.2).astype(np.uint8)
    N = f2.nullspace(A)
    assert not ((A.astype(int) @ N.T.astype(int)) % 2).any()
    assert N.shape[0] == 90 - f2.rank(A)
    assert f2.rank(N) == N.shape[0]


def test_rowspace_membership():
    A = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=np.uint8)
    rs = f2.RowSpace(A)
    members = {tuple((np.array(c) @ A) % 2) for c in itertools.product([0, 1], repeat=2)}

    for v in itertools.product([0, 1], repeat=4):
        assert rs.contains(np.array(v)) == (v in members)
