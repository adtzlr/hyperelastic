import felupe as fem
import numpy as np
import pytest

import hyperelastic as hel
from hyperelastic.math import astensor


def fea(umat):
    mesh = fem.Cube(n=3)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    boundaries = fem.dof.uniaxial(field, clamped=True, return_loadcase=False)
    solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000)
    move = fem.math.linsteps([0, 2], num=3)
    step = fem.Step(
        items=[solid], ramp={boundaries["move"]: move}, boundaries=boundaries
    )
    job = fem.Job(steps=[step])

    return job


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


def test_distortional_stretches():
    model = hel.models.stretches.Ogden(mu=[1], alpha=[0.436])
    umat = hel.DistortionalSpace(hel.StretchesFramework(model))
    fea(umat).evaluate(verbose=2)


def test_distortional_invariants():
    model = hel.models.invariants.ThirdOrderDeformation(
        C10=0.4, C01=0.1, C11=0.02, C20=-0.05, C30=0.01
    )
    umat = hel.DistortionalSpace(hel.InvariantsFramework(model))
    fea(umat).evaluate(verbose=2)


def test_distortional_generalized_strain_invariants():
    tod = hel.models.invariants.ThirdOrderDeformation(
        C10=0.4, C01=0.1, C20=0.1, strain=True
    )
    fun = hel.models.generalized.strain
    framework = hel.GeneralizedInvariantsFramework(tod, fun=fun, exponent=1.4)
    umat = hel.DistortionalSpace(framework)
    fea(umat).evaluate(verbose=2)


def test_distortional_generalized_deformation_invariants():
    tod = hel.models.invariants.ThirdOrderDeformation(
        C10=0.4, C01=0.1, C20=0.1, strain=False
    )
    fun = hel.models.generalized.deformation
    framework = hel.GeneralizedInvariantsFramework(tod, fun=fun, exponent=1.4)
    umat = hel.DistortionalSpace(framework)
    fea(umat).evaluate(verbose=2)


def test_dilatational_invariants():
    model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    umat = hel.DilatationalSpace(hel.InvariantsFramework(model))
    fea(umat).evaluate(verbose=2)


def test_deformation_invariants():
    model = hel.models.invariants.ThirdOrderDeformation(
        C10=0.4, C01=0.1, C11=0.02, C20=-0.05, C30=0.01
    )
    umat = hel.DeformationSpace(hel.InvariantsFramework(model))
    fea(umat).evaluate(verbose=2)


def test_deformation_invariants_broadcast():
    model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    umat = hel.DeformationSpace(hel.InvariantsFramework(model))
    fea(umat).evaluate(verbose=2)


if __name__ == "__main__":
    test_distortional_stretches()
    test_distortional_invariants()
    test_dilatational_invariants()
    test_deformation_invariants()
    test_deformation_invariants_broadcast()
    test_distortional_generalized_strain_invariants()
    test_distortional_generalized_deformation_invariants()
