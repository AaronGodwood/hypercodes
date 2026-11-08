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
