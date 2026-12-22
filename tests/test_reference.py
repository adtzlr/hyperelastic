"""Comparison with an independent implementation.

The strain energy functions are given in terms of the right Cauchy-Green deformation
tensor. The stress and elasticity tensors of the reference are obtained by the automatic
differentiation of tensortrax. Hence, this also checks that the stress is the derivative
of a strain energy function."""

import felupe as fem
import mpmath
import numpy as np
import pytest
import tensortrax.math as tm
from felupe.constitution.tensortrax import Hyperelastic

import hyperelastic as hel

TOD = dict(C10=0.5, C01=0.1, C11=0.05, C20=-0.05, C30=0.02)
OGDEN = dict(mu=[1.0, 0.1], alpha=[1.5, -2.0])


def third_order_deformation(I1, I2, C10=0, C01=0, C11=0, C20=0, C30=0):
    "The strain energy for invariants without their values at the undeformed state."
    return C10 * I1 + C01 * I2 + C11 * I1 * I2 + C20 * I1**2 + C30 * I1**3


def invariants(C, **kwargs):
    I1 = tm.trace(C)
    I2 = (I1**2 - tm.trace(C @ C)) / 2
    return third_order_deformation(I1 - 3, I2 - 3, **kwargs)


def ogden(C, mu, alpha):
    λ2 = tm.linalg.eigvalsh(C)
    return sum([2 * m / a**2 * (tm.sum(λ2 ** (a / 2)) - 3) for m, a in zip(mu, alpha)])


def strain(C, exponent, **kwargs):
    E = (tm.linalg.eigvalsh(C) ** (exponent / 2) - 1) / exponent
    I1 = 2 / exponent * (E[0] + E[1] + E[2])
    I2 = E[0] * E[1] + E[1] * E[2] + E[2] * E[0]
    return third_order_deformation(I1, I2, **kwargs)


def deformation(C, exponent, **kwargs):
    D = tm.linalg.eigvalsh(C) ** (exponent / 2)
    I1 = 4 / exponent**2 * (D[0] + D[1] + D[2] - 3)
    I2 = 4 / exponent**2 * (D[0] * D[1] + D[1] * D[2] + D[2] * D[0] - 3)
    return third_order_deformation(I1, I2, **kwargs)


def generalized(fun, exponent, **kwargs):
    model = hel.models.invariants.ThirdOrderDeformation(
        **kwargs, strain=fun == "strain"
    )
    return hel.GeneralizedInvariantsFramework(
        model, fun=getattr(hel.models.generalized, fun), exponent=exponent
    )


# framework, strain energy function of the reference and its parameters
formulations = {
    "neo-hooke": (
        lambda **kwargs: hel.InvariantsFramework(
            hel.models.invariants.ThirdOrderDeformation(**kwargs)
        ),
        invariants,
        dict(C10=0.5),
    ),
    "third-order-deformation": (
        lambda **kwargs: hel.InvariantsFramework(
            hel.models.invariants.ThirdOrderDeformation(**kwargs)
        ),
        invariants,
        TOD,
    ),
    "ogden": (
        lambda **kwargs: hel.StretchesFramework(hel.models.stretches.Ogden(**kwargs)),
        ogden,
        OGDEN,
    ),
    "generalized-strain": (
        lambda **kwargs: generalized("strain", **kwargs),
        strain,
        dict(exponent=1.4, **TOD),
    ),
    "generalized-deformation": (
        lambda **kwargs: generalized("deformation", **kwargs),
        deformation,
        dict(exponent=-0.7, **TOD),
    ),
}

# space and the deformation on which the strain energy function is applied
spaces = {
    "deformation": (hel.DeformationSpace, lambda C: C),
    "distortional": (
        hel.DistortionalSpace,
        lambda C: tm.linalg.det(C) ** (-1 / 3) * C,
    ),
    "dilatational": (
        hel.DilatationalSpace,
        lambda C: tm.linalg.det(C) ** (1 / 3) * tm.base.eye(C),
    ),
}


def create(formulation, space):
    "Return the material and its reference."

    framework, energy, kwargs = formulations[formulation]
    Space, project = spaces[space]

    def psi(C, **kwargs):
        return energy(project(C), **kwargs)

    return Space(framework(**kwargs)), Hyperelastic(psi, **kwargs)


@pytest.mark.parametrize("space", spaces.keys())
@pytest.mark.parametrize("formulation", formulations.keys())
def test_stress_elasticity(formulation, space):
    np.random.seed(5923)
    F = np.eye(3).reshape(3, 3, 1, 1) + (np.random.rand(3, 3, 8, 50) - 0.3) / 2
    x = [F, None]

    umat, reference = create(formulation, space)

    # the eigenvalues of tensortrax are less accurate, see also the next test
    tol = 1e-12 if formulations[formulation][1] is invariants else 1e-6

    for value, expected in [
        (umat.gradient(x)[0], reference.gradient(x)[0]),
        (umat.hessian(x)[0], reference.hessian(x)[0]),
    ]:
        assert np.allclose(value, expected, rtol=0, atol=tol * np.abs(expected).max())


@pytest.mark.parametrize("fun", ["ogden", "deformation"])
def test_high_precision(fun):
    """Selected components of the elasticity tensor of the stretch-based frameworks vs.
    finite differences of the strain energy function with a high precision."""

    F = np.eye(3) + np.array([[0.1, 0.2, 0], [0, -0.1, 0.05], [0.03, 0, 0.2]])

    def energy(F):
        λ = [mpmath.sqrt(λ2) for λ2 in mpmath.eigsy(F.T * F, eigvals_only=True)]

        if fun == "ogden":
            return sum(
                2 * mpmath.mpf(m) / mpmath.mpf(a) ** 2 * (sum(x**a for x in λ) - 3)
                for m, a in zip(OGDEN["mu"], OGDEN["alpha"])
            )

        k = mpmath.mpf(1.5)
        D = [x**k for x in λ]
        I1 = 4 / k**2 * (sum(D) - 3)
        I2 = 4 / k**2 * (D[0] * D[1] + D[1] * D[2] + D[2] * D[0] - 3)
        return third_order_deformation(I1, I2, **TOD)

    if fun == "ogden":
        umat = create("ogden", "deformation")[0]
    else:
        umat = hel.DeformationSpace(generalized("deformation", exponent=1.5, **TOD))

    A = umat.hessian([F, None])[0]

    with mpmath.workdps(60):
        h = mpmath.mpf(10) ** -15

        def shifted(i, J, dij, k, L, dkl):
            Fh = mpmath.matrix(F.tolist())
            Fh[i, J] += dij * h
            Fh[k, L] += dkl * h
            return energy(Fh)

        for i, J, k, L in [(0, 0, 0, 0), (0, 0, 1, 1), (0, 1, 2, 0), (1, 2, 1, 2)]:
            expected = sum(
                a * b * shifted(i, J, a, k, L, b) for a in (1, -1) for b in (1, -1)
            ) / (4 * h**2)

            assert np.isclose(A[i, J, k, L], float(expected), rtol=1e-12, atol=1e-13)


def test_neo_hooke():
    "The analytic Neo-Hookean material of FElupe."

    np.random.seed(5923)
    F = np.eye(3).reshape(3, 3, 1, 1) + (np.random.rand(3, 3, 8, 50) - 0.3) / 2
    x = [F, None]

    umat = create("neo-hooke", "distortional")[0]
    reference = fem.NeoHooke(mu=1.0)

    assert np.allclose(umat.gradient(x)[0], reference.gradient(x)[0], rtol=1e-12)
    assert np.allclose(umat.hessian(x)[0], reference.hessian(x)[0], rtol=1e-12)


@pytest.mark.parametrize(
    "formulation, space",
    [
        *[(name, "deformation") for name in formulations],
        *[(name, "distortional") for name in formulations],
        ("neo-hooke", "dilatational"),
    ],
)
def test_finite_element(formulation, space):
    "The displacements of a block under uniaxial tension with clamped end faces."

    region = fem.RegionHexahedron(fem.Cube(n=3))

    def displacements(umat):
        field = fem.FieldContainer([fem.Field(region, dim=3)])
        boundaries = fem.dof.uniaxial(field, clamped=True, return_loadcase=False)
        solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000)
        step = fem.Step(
            items=[solid],
            ramp={boundaries["move"]: fem.math.linsteps([0, 1], num=3)},
            boundaries=boundaries,
        )
        fem.Job(steps=[step]).evaluate(verbose=0, tol=1e-9)
        return field[0].values

    umat, reference = create(formulation, space)
    assert np.allclose(displacements(umat), displacements(reference), atol=1e-6)
