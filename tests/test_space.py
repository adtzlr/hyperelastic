import numpy as np
import pytest

import hyperelastic as hel
from hyperelastic.math import astensor


@pytest.mark.parametrize("symmetric", [True, False])
def test_distortional_projection(symmetric):
    """The elasticity tensor of the distortional space vs. the explicit projection of a
    given fourth-order tensor, with and without major symmetry."""

    np.random.seed(7341)
    F = np.eye(3).reshape(3, 3, 1, 1) + np.random.rand(3, 3, 2, 3) / 5
    dWdC = np.random.rand(6, 2, 3)
    d2WdCdC = np.random.rand(6, 6, 2, 3)

    if symmetric:
        d2WdCdC += np.swapaxes(d2WdCdC, 0, 1)

    class Material:
        x = [np.eye(3), np.zeros(0)]

        def gradient(self, C, statevars):
            return dWdC, statevars

        def hessian(self, C, statevars):
            return d2WdCdC

    umat = hel.DistortionalSpace(Material(), finalize=False)
    C4 = astensor(umat.hessian([F, None])[0], mode=4)

    # evaluate the equations in full tensor storage
    def einsum(subscripts, *operands):
        terms, out = subscripts.split("->")
        terms = ",".join(f"{term}..." for term in terms.split(","))
        return np.einsum(f"{terms}->{out}...", *operands)

    def odot(A, B):
        return (einsum("ik,jl->ijkl", A, B) + einsum("il,kj->ijkl", A, B)) / 2

    C = einsum("kI,kJ->IJ", F, F)
    J = np.linalg.det(F.T).T
    invC = np.linalg.inv(C.T).T
    I = np.eye(3).reshape(3, 3, 1, 1)

    Sb = 2 * J ** (-2 / 3) * astensor(dWdC)
    C4b = 4 * J ** (-4 / 3) * astensor(d2WdCdC, mode=4)
    SbC = einsum("ij,ij->", Sb, C)

    P4 = odot(I, I) - einsum("ij,kl->ijkl", invC, C) / 3
    expected = einsum("ijmn,mnpq,klpq->ijkl", P4, C4b, P4) + 2 / 3 * (
        SbC * odot(invC, invC)
        - einsum("ij,kl->ijkl", Sb, invC)
        - einsum("ij,kl->ijkl", invC, Sb)
        + SbC / 3 * einsum("ij,kl->ijkl", invC, invC)
    )

    assert np.allclose(C4, expected, rtol=1e-12, atol=1e-12)
